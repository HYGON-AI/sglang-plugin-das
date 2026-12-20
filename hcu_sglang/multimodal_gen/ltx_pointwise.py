from collections import Counter
from contextvars import ContextVar
import json
import logging
import time

import torch

logger = logging.getLogger(__name__)
_POINTWISE_CURRENT = ContextVar("ltx_pointwise_runtime", default=None)


def current_runtime():
    return _POINTWISE_CURRENT.get()


def _modulate(x, scale, shift):
    return x * (1 + scale) + shift


def _residual(x, update, gate):
    return x + update * gate


def _masked_residual(x, update, gate, mask):
    return x + (update * mask) * gate


def _norm_epilogue(x, inv_rms, weight):
    return (x.float() * inv_rms).to(x.dtype) * weight.to(x.dtype)


def _attention_scale_gate(x, sigmoid_gate):
    return x * (2.0 * sigmoid_gate.unsqueeze(-1))


def _ada9(timestep, table):
    batch, tokens, _ = timestep.shape
    width = table.shape[1]
    values = timestep.reshape(batch, tokens, 9, width) + table.to(timestep.dtype)[None, None]
    return tuple(values.permute(2, 0, 1, 3).contiguous().unbind(0))


def _signature(args):
    return tuple((str(x.device), str(x.dtype), tuple(x.shape), tuple(x.stride())) for x in args)


def _bf16_inputs(*args):
    return (
        not torch.is_grad_enabled()
        and all(x.is_cuda and x.dtype == torch.bfloat16 for x in args)
        and all(x.device == args[0].device for x in args)
    )


class PointwiseRuntime:
    """No tensors or weights are retained between calls; code caches belong to Torch."""

    def __init__(self):
        self.functions = {}
        self.validated = set()
        self.disabled = {}
        self.calls = Counter()
        self.fallbacks = Counter()
        self.unsupported = Counter()
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    def _run(self, kind, eager, args, ada=False):
        key = (kind, _signature(args))
        if key in self.disabled:
            self.fallbacks[kind] += 1
            return eager(*args)
        try:
            if kind not in self.functions:
                self.functions[kind] = torch.compile(
                    eager, backend="inductor", fullgraph=True, dynamic=False,
                    options={"emulate_precision_casts": True, "triton.cudagraphs": False},
                )
            started = time.monotonic()
            result = self.functions[kind](*args)
            if key not in self.validated:
                if ada:
                    # Compare one parameter at a time instead of allocating a
                    # second complete [9,B,S,D] output next to the live model.
                    timestep, table = args
                    batch, tokens, _ = timestep.shape
                    width = table.shape[1]
                    source = timestep.reshape(batch, tokens, 9, width)
                    for index, output in enumerate(result):
                        reference = source[:, :, index, :] + table[index].to(timestep.dtype)[None, None]
                        equal = torch.equal(output, reference)
                        del reference
                        if not equal:
                            raise ValueError(f"first-shape validation mismatch: {kind}, parameter={index}")
                else:
                    reference = eager(*args)
                    equal = torch.equal(result, reference)
                    del reference
                    if not equal:
                        raise ValueError(f"first-shape validation mismatch: {kind}")
                self.validated.add(key)
                logger.info(
                    "POINTWISE_COMPILE_READY rank=%s kind=%s elapsed_s=%.3f signature=%s",
                    self.rank, kind, time.monotonic() - started, json.dumps(key[1]),
                )
            self.calls[kind] += 1
            return result
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            self.disabled[key] = repr(exc)
            self.fallbacks[kind] += 1
            logger.exception("POINTWISE_COMPILE_FALLBACK rank=%s kind=%s", self.rank, kind)
            return eager(*args)

    def modulate(self, x, scale, shift):
        if _bf16_inputs(x, scale, shift) and x.ndim == 3:
            return self._run("modulate", _modulate, (x, scale, shift))
        self.unsupported["modulate"] += 1
        return None

    def residual(self, x, update, gate):
        if _bf16_inputs(x, update, gate) and x.shape == update.shape:
            return self._run("residual", _residual, (x, update, gate))
        self.unsupported["residual"] += 1
        return None

    def masked_residual(self, x, update, gate, mask):
        if (
            _bf16_inputs(x, update, gate)
            and x.shape == update.shape
            and mask.device == x.device
            and mask.dtype in (torch.bool, torch.bfloat16)
        ):
            return self._run("masked_residual", _masked_residual, (x, update, gate, mask))
        self.unsupported["masked_residual"] += 1
        return None

    def norm_epilogue(self, x, inv_rms, weight):
        if (
            _bf16_inputs(x)
            and inv_rms.device == weight.device == x.device
            and inv_rms.dtype == torch.float32
            and weight.dtype in (torch.float32, torch.bfloat16)
        ):
            return self._run("norm_epilogue", _norm_epilogue, (x, inv_rms, weight))
        self.unsupported["norm_epilogue"] += 1
        return None

    def attention_scale_gate(self, x, sigmoid_gate):
        if _bf16_inputs(x, sigmoid_gate) and x.ndim == 4 and sigmoid_gate.ndim == 3:
            return self._run("attention_scale_gate", _attention_scale_gate, (x, sigmoid_gate))
        self.unsupported["attention_scale_gate"] += 1
        return None

    def ada9(self, table, batch_size, timestep):
        if (
            _bf16_inputs(timestep)
            and timestep.ndim == 3
            and timestep.shape[0] == batch_size
            and timestep.is_contiguous()
            and table.device == timestep.device
            and table.dtype in (torch.bfloat16, torch.float32)
            and table.ndim == 2 and table.shape[0] == 9
            and timestep.shape[-1] == 9 * table.shape[1]
        ):
            return self._run("ada9", _ada9, (timestep, table), ada=True)
        self.unsupported["ada9"] += 1
        return None

    def stats(self):
        valid = Counter(key[0] for key in self.validated)
        return {
            "rank": self.rank, "compiled_calls": dict(self.calls),
            "validated_signatures": dict(valid), "fallback_calls": dict(self.fallbacks),
            "unsupported_calls": dict(self.unsupported),
            "disabled": [{"kind": key[0], "signature": key[1], "reason": reason} for key, reason in self.disabled.items()],
        }
