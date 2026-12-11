from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field

_ADALN_CURRENT = ContextVar("ltx_compact_adaln_scope", default=None)


@dataclass
class Scope:
    mode: str
    case: str
    verify: bool = False
    counts: Counter = field(default_factory=Counter)
    shapes: Counter = field(default_factory=Counter)
    verified_projections: set = field(default_factory=set)
    projection_checks: list = field(default_factory=list)


def eligible(ctx, batch, sp_size):
    """An upstream semantic proof; no GPU equality test in the serving path."""
    return (
        sp_size == 1
        and getattr(ctx, "is_ltx23_variant", False)
        and not getattr(ctx, "use_ltx23_legacy_one_stage", True)
        and getattr(ctx, "denoise_mask", None) is None
        and getattr(ctx, "clean_latent", None) is None
        and getattr(batch, "image_path", None) is None
        and getattr(batch, "image_latent", None) is None
    )


def compact_projected(model, name, temb, embedded, *, eligible_uniform,
                      video_memory_prefix_len):
    scope = _ADALN_CURRENT.get()
    if (scope is None or scope.mode != "post_projection" or not eligible_uniform
            or video_memory_prefix_len):
        return temb, embedded
    import torch

    if torch.is_grad_enabled():
        return temb, embedded
    # clone is intentional: a slice/view would retain the full projection storage.
    selected = tuple(x[:, :1, :].clone() for x in (temb, embedded))
    if scope.verify:
        checks = []
        for original, small in zip((temb, embedded), selected):
            equal = torch.equal(original, small.expand_as(original))
            scope.counts["projected_uniform_verified"] += 1
            if not equal:
                raise ValueError(f"Projected AdaLN rows are not bitwise uniform: {name}")
            checks.append(dict(exact=True, elements=original.numel()))
        key = (id(model), name, tuple(temb.shape))
        if key not in scope.verified_projections:
            scope.projection_checks.append(dict(module=name, shape=list(temb.shape), outputs=checks))
            scope.verified_projections.add(key)
    scope.counts["post_projection_calls"] += 1
    scope.shapes[str((tuple(temb.shape), tuple(selected[0].shape)))] += 1
    return selected
