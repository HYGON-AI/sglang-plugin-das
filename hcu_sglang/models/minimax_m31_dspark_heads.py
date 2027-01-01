import logging
import os
from weakref import ref

logger = logging.getLogger(__name__)


class _PackedProjection:
    def __init__(self, rows, width, schedule, extra_rows=()):
        self.shapes = frozenset((n, width) for n in (rows, *extra_rows))
        self.pending = set(self.shapes)
        self.width = width
        self.schedule = schedule
        self.packed = None
        self.source = None
        self.ready = None
        self.stream = None
        self.key = None
        self.disabled = False

    def supports(self, x):
        return not self.disabled and x.shape in self.shapes

    def __call__(self, x, weight):
        import torch

        if (
            not self.supports(x)
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or weight is None
            or weight.shape != (200064, self.width)
            or weight.dtype != x.dtype
            or x.device != weight.device
            or not weight.is_contiguous()
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None

        from humming.ops.hip_w16a16 import hip_w16a16_gemm

        version = None if weight.is_inference() else weight._version
        key = (weight.device, weight.data_ptr(), version)
        stream = torch.cuda.current_stream(x.device)
        if self.key != key or self.source() is not weight:
            if not self._pack(weight, key, stream):
                return None
        if stream != self.stream:
            stream.wait_event(self.ready)
            self.packed.record_stream(stream)
        result = hip_w16a16_gemm(
            x, self.packed, gemm_type="dense", logical_n=200064,
            weight_dtype=torch.bfloat16, output_dtype=torch.bfloat16,
            schedule_id=self.schedule,
        )
        if self.pending and x.shape in self.pending:
            self.pending.remove(x.shape)
            logger.info(
                "MiniMax DSpark W16A16 dispatched M=%d N=200064 K=%d schedule=%d",
                x.shape[0], self.width, self.schedule,
            )
        return result

    def _pack(self, weight, key, stream):
        import torch
        from humming.ops.hip_w16a16 import can_pack_w16a16_n32, pack_w16a16_n32

        props = torch.cuda.get_device_properties(weight.device)
        if (
            getattr(props, "gcnArchName", "").split(":")[0] != "gfx938"
            or props.multi_processor_count != 64
            or not can_pack_w16a16_n32(weight)
        ):
            self.disabled = True
            return False
        self.packed = None
        self.key = None
        if torch.cuda.mem_get_info(weight.device)[0] < weight.nbytes + (1 << 30):
            logger.warning("DSpark W16A16 K=%d disabled for insufficient free memory", self.width)
            self.disabled = True
            return False
        try:
            self.packed = pack_w16a16_n32(weight)
        except torch.cuda.OutOfMemoryError:
            logger.warning("DSpark W16A16 K=%d disabled after pack allocation failure", self.width)
            self.disabled = True
            return False
        self.stream = stream
        self.ready = torch.cuda.Event()
        self.ready.record(stream)
        self.source = ref(weight)
        self.key = key
        logger.info(
            "MiniMax DSpark W16A16 packed N=200064 K=%d schedule=%d bytes=%d",
            self.width, self.schedule, self.packed.nbytes,
        )
        return True


def bind_heads(model):
    if getattr(model, "gamma", None) != 7:
        return
    head = getattr(model, "lm_head", None)
    markov = getattr(model, "markov_head", None)
    if (
        getattr(head, "tp_size", None) != 1
        or getattr(head, "org_vocab_size", None) != 200064
        or getattr(markov, "vocab_shard", None) is not None
        or getattr(markov, "_w2_rows", None) is not None
    ):
        return
    expand = os.getenv("SGLANG_M31_BF16_DSPARK_EXPAND") == "1"
    if getattr(markov, "markov_rank", None) == 256:
        markov._m31_w16_bias = _PackedProjection(9, 256, 7, (6, 7, 8) if expand else ())
    head._m31_w16_draft = _PackedProjection(63, 6144, 12, (35, 42, 49, 56) if expand else ())


def project_bias(original, self, latent_states):
    projection = getattr(self, "_m31_w16_bias", None)
    if projection is not None and projection.supports(latent_states):
        import torch

        linear = self.markov_w2
        if type(linear) is torch.nn.Linear and linear.bias is None and self._w2_rows is None:
            out = projection(latent_states, linear.weight)
            if out is not None:
                return out
    return original(self, latent_states)


def project_lm_head(original, hidden, lm_head):
    projection = getattr(lm_head, "_m31_w16_draft", None)
    if projection is not None and projection.supports(hidden):
        from sglang.srt.models import dspark

        if (
            not dspark._DSPARK_FP8_LM_HEAD
            and not dspark.should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
        ):
            out = projection(hidden, lm_head.weight)
            if out is not None:
                return out
    return original(hidden, lm_head)
