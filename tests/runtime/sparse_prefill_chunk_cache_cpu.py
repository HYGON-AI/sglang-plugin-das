"""The capacity check and the native hand-off of _build_sparse_prefill_chunk_cache, on the CPU only.

The builder is a method of hcu_sglang/models/deepseek/current_v4/hcu_backend/backend.py. It is lifted from that source
by name into a namespace of stand-ins for its collaborators, as test_single_p_sparse.py does, so the whole method runs
without the backend module, a model or a device. What is locked here is the change recorded in
examples/deepseek_v41_w4a8/PREFILL_SPARSE_QUERY_SYNC_P19.md:

- on the HCU CP path the rank-local row count comes from the CPU lengths and the CP topology, so the method reads no
  scalar back from a tensor (that read-back waited for the stream at every call);
- a num_qo_tokens below that count is rejected before the native producer is called, and the exact count is accepted;
- the producer gets the arguments the method passes, and its three results reach SparsePrefillChunkCache.build unchanged;
- the other paths keep their shape: CP on another platform, and CP off.

This file replaces sparse_prefill_query_capacity.py, a differential of that change whose two inputs (before.py and
candidate.py) were never committed, so it could not run.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

BACKEND = Path(__file__).resolve().parents[2] / "hcu_sglang/models/deepseek/current_v4/hcu_backend"
METHODS = ("_build_sparse_prefill_chunk_cache", "_as_int_list", "_device_lengths", "_pad_tensor_to_size")
CONSTANTS = ("SWA_WINDOW",)
SHAPES = ([1], [0, 1, 0, 5], [7, 0, 3], [128, 129, 17], [32768])


def product_code():
    """Code objects of the builder, its helpers, one constant and interleave_rows_per_request, compiled from the product source."""
    code = {}
    for path, functions in ((BACKEND / "backend.py", METHODS), (BACKEND / "interleave.py", ("interleave_rows_per_request",))):
        tree = ast.parse(path.read_bytes())
        body = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in functions]
        assert sorted(n.name for n in body) == sorted(functions), [n.name for n in body]
        if functions is METHODS:
            body += [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in CONSTANTS for t in n.targets)]
            assert sorted(t.id for n in body if isinstance(n, ast.Assign) for t in n.targets) == sorted(CONSTANTS)
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)  # the annotations name types that are not imported here
        for node in body:
            code[node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id] = compile(
                ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(path), "exec")
    return code


CODE = product_code()
HELPER = {}
for _name in ("interleave_rows_per_request", "SWA_WINDOW"):
    exec(CODE[_name], HELPER)
interleave = HELPER["interleave_rows_per_request"]
SWA_WINDOW = HELPER["SWA_WINDOW"]


class ScalarReads(TorchDispatchMode):
    """Counts the scalar read-backs of the block (aten._local_scalar_dense); on a device each one waits for the stream."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class Builder:
    """The lifted builder bound to stand-ins for what it calls; records the producer and the cache build."""

    def __init__(self, is_hcu=True, cp_size=1, cp_rank=0):
        self.parallel = SimpleNamespace(attn_cp_size=cp_size, attn_cp_rank=cp_rank)
        self.producer_calls = []
        self.producer_results = None
        self.build_calls = []
        namespace = dict(torch=torch, _is_hcu=is_hcu, get_parallel=lambda: self.parallel,
                         dsa_use_prefill_cp=lambda batch: batch.cp, is_cp_active=lambda batch: batch.cp,
                         build_cp_sparse_query_metadata=self.producer, SparsePrefillChunkCache=SimpleNamespace(build=self.cache))
        for name in CODE:
            exec(CODE[name], namespace)
        self.build = namespace["_build_sparse_prefill_chunk_cache"]

    def producer(self, **kwargs):
        self.producer_calls.append(kwargs)
        requests = kwargs["extend_seq_lens"].shape[0]
        rows = kwargs["query_positions"].shape[0]
        self.producer_results = (torch.full((requests,), 7, dtype=torch.int32), torch.full((requests,), 5, dtype=torch.int32),
                                 torch.full((rows,), -3, dtype=torch.int32))
        return self.producer_results

    def cache(self, **kwargs):
        self.build_calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    def run(self, owner, batch, core, num_qo_tokens):
        with ScalarReads() as reads:
            result = self.build(owner, batch, core, num_qo_tokens=num_qo_tokens)
        return result, reads.count


def owner():
    """The backend object as the method sees it: no late-layer tail, the default compact path."""
    return SimpleNamespace(forward_metadata=SimpleNamespace(late_layer_tail=None), req_to_token=object(),
                           token_to_kv_pool=SimpleNamespace(full_to_swa_index_mapping=object(), get_swa_key_page_size=lambda: 256),
                           is_dsv41=False)


def fixture(lengths, cp_size, cp_rank, rows):
    """A prefill batch of `lengths` extend rows per request whose tokens are interleaved over the CP ranks.

    The tokens of the batch are numbered over all requests; a rank holds the ones whose number is congruent to cp_rank
    modulo cp_size. `rows` query rows are allocated; fewer than the rank's own rows only for the rejection cases.
    Returns the batch, the core attention metadata, the position of every allocated query row (0 for padding) and the
    sequence lengths.
    """
    prefixes = [11 + i for i in range(len(lengths))]                      # KV in front of every request
    seq_lens = [prefix + n for prefix, n in zip(prefixes, lengths)]
    positions, start = [], 0
    for prefix, n in zip(prefixes, lengths):
        positions += [prefix + j for j in range(n) if (start + j) % cp_size == cp_rank]
        start += n
    assert len(positions) == sum(interleave(lengths, cp_rank, cp_size))
    positions += [0] * (max(rows, len(positions)) - len(positions))
    extend = torch.tensor(lengths, dtype=torch.int32)
    batch = SimpleNamespace(cp=True, seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32), extend_seq_lens=extend,
                            extend_seq_lens_cpu=list(lengths), extend_start_loc=torch.cumsum(extend, 0, dtype=torch.int32) - extend,
                            seq_lens=torch.tensor(seq_lens, dtype=torch.int32), req_pool_indices=torch.arange(len(lengths), dtype=torch.int32))
    core = SimpleNamespace(request_window_layout=None, seq_lens_casual=torch.tensor(positions, dtype=torch.int32) + 1)
    return batch, core, positions, seq_lens


class SparsePrefillChunkCacheTests(unittest.TestCase):

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())                     # the whole file is meant to run without a device

    def test_hcu_cp_path_reads_no_scalar_back_and_hands_over_as_documented(self):
        for cp_size in (2, 4, 8):
            for cp_rank in range(cp_size):
                for lengths in SHAPES:
                    widest = max(sum(interleave(lengths, r, cp_size)) for r in range(cp_size))
                    for padding in (0, 3):
                        rows = widest + padding
                        with self.subTest(cp_size=cp_size, cp_rank=cp_rank, lengths=lengths, padding=padding):
                            backend = owner()
                            builder = Builder(cp_size=cp_size, cp_rank=cp_rank)
                            batch, core, positions, seq_lens = fixture(lengths, cp_size, cp_rank, rows)
                            result, reads = builder.run(backend, batch, core, rows)
                            self.assertEqual(reads, 0)
                            self.assertEqual(len(builder.producer_calls), 1)
                            call = builder.producer_calls[0]
                            self.assertEqual((call["cp_size"], call["cp_rank"]), (cp_size, cp_rank))
                            for name, expected in (("extend_seq_lens", batch.extend_seq_lens), ("extend_start_loc", batch.extend_start_loc),
                                                   ("query_positions", torch.tensor(positions, dtype=torch.int32))):
                                self.assertEqual(call[name].dtype, torch.int32)
                                self.assertTrue(torch.equal(call[name], expected), name)
                            query_lens, real_query_lens, query_pos = builder.producer_results
                            built, = builder.build_calls
                            self.assertIs(built["query_lens"], query_lens)
                            self.assertIs(built["real_query_seq_lens"], real_query_lens)
                            self.assertIs(built["query_pos"], query_pos)
                            self.assertIs(result.query_pos, query_pos)
                            self.assertEqual(built["num_qo_tokens"], rows)
                            self.assertEqual(built["max_seq_len"], max(seq_lens))
                            self.assertEqual(built["seq_lens_cpu"], seq_lens)
                            self.assertEqual(built["total_swa"], sum(min(s, n + SWA_WINDOW - 1) for s, n in zip(seq_lens, lengths)))
                            self.assertEqual(built["swa_window_size"], SWA_WINDOW)
                            self.assertEqual(built["swa_page_size"], 256)
                            self.assertIs(built["req_to_token"], backend.req_to_token)
                            self.assertIs(built["full_to_swa"], backend.token_to_kv_pool.full_to_swa_index_mapping)
                            for name, expected in (("seq_lens", batch.seq_lens), ("extend_seq_lens", batch.extend_seq_lens),
                                                   ("req_pool_indices", batch.req_pool_indices)):
                                self.assertEqual(built[name].dtype, torch.int32)
                                self.assertTrue(torch.equal(built[name], expected), name)
                            self.assertIsNone(built["request_window_layout"])
                            self.assertIsNone(built["compact_seq_lens_cpu"])

    def test_row_count_boundary_is_checked_before_the_producer(self):
        for cp_size in (2, 4, 8):
            for cp_rank in range(cp_size):
                for lengths in SHAPES:
                    own = sum(interleave(lengths, cp_rank, cp_size))
                    for rows, accepted in ((own, True), (own - 1, False)):
                        with self.subTest(cp_size=cp_size, cp_rank=cp_rank, lengths=lengths, rows=rows):
                            builder = Builder(cp_size=cp_size, cp_rank=cp_rank)
                            batch, core, _, _ = fixture(lengths, cp_size, cp_rank, max(rows, 0))
                            if accepted:
                                _, reads = builder.run(owner(), batch, core, rows)
                                self.assertEqual((reads, len(builder.producer_calls)), (0, 1))
                            else:
                                with self.assertRaisesRegex(AssertionError, "rank-local query rows"):
                                    builder.build(owner(), batch, core, num_qo_tokens=rows)
                                self.assertEqual((builder.producer_calls, builder.build_calls), ([], []))

    def test_cp_on_another_platform_and_cp_off_keep_their_shape(self):
        for cp_size, cp_rank in ((2, 0), (4, 3)):
            with self.subTest(cp_size=cp_size, cp_rank=cp_rank):
                lengths = [7, 5]
                own = sum(interleave(lengths, cp_rank, cp_size))
                builder = Builder(is_hcu=False, cp_size=cp_size, cp_rank=cp_rank)
                batch, core, _, _ = fixture(lengths, cp_size, cp_rank, own)
                _, _ = builder.run(owner(), batch, core, own)
                self.assertEqual(builder.producer_calls, [])                  # the native producer is HCU only
                built, = builder.build_calls
                self.assertIsNone(built["real_query_seq_lens"])
                self.assertEqual(built["query_lens"].dtype, torch.int32)
                self.assertEqual(built["query_lens"].tolist(), interleave(lengths, cp_rank, cp_size))
                with self.assertRaisesRegex(AssertionError, "rank-local query rows"):
                    builder.build(owner(), batch, core, num_qo_tokens=own - 1)
        for is_hcu in (True, False):
            with self.subTest(cp=False, is_hcu=is_hcu):
                lengths = [7, 5]
                builder = Builder(is_hcu=is_hcu)
                batch, core, _, _ = fixture(lengths, 1, 0, sum(lengths))
                batch.cp = False
                _, _ = builder.run(owner(), batch, core, sum(lengths))
                self.assertEqual(builder.producer_calls, [])
                built, = builder.build_calls
                self.assertIsNone(built["real_query_seq_lens"])
                self.assertTrue(torch.equal(built["query_lens"], batch.extend_seq_lens))
                with self.assertRaisesRegex(AssertionError, "global query rows"):
                    builder.build(owner(), batch, core, num_qo_tokens=sum(lengths) - 1)
                self.assertEqual(len(builder.build_calls), 1)


if __name__ == "__main__":
    unittest.main()
