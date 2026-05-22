"""Monkey-patch natten dispatch so MPS tensors route to our Metal kernels.

Falls through to upstream natten for CPU / CUDA tensors so the shim is
transparent on non-MPS hardware.

This is a *temporary* shape — eventually we want a proper `metal-fna`
backend registered into natten's dispatch table via PR upstream.
"""

from __future__ import annotations

import os
import warnings
import torch


_PATCHED = False


def install(force: bool = False) -> bool:
    """Patch `natten.na2d`.  Returns True if patched, False if skipped."""
    global _PATCHED
    if _PATCHED and not force:
        return False
    if os.environ.get("NATTEN_MPS_DISABLE", "").strip() == "1":
        return False

    try:
        import natten as _natten
    except ImportError:
        warnings.warn(
            "natten not installed; natten-mps shim not activated.", stacklevel=2
        )
        return False

    if not hasattr(_natten, "na2d"):
        warnings.warn(
            "natten.na2d not found (older natten?); shim not activated.",
            stacklevel=2,
        )
        return False

    _orig_na2d = _natten.na2d

    def _na2d_dispatch(query, key, value, kernel_size, *args, **kwargs):
        # Route MPS to our kernels; everything else to upstream.
        if query.device.type == "mps":
            return _na2d_mps_impl(query, key, value, kernel_size, *args, **kwargs)
        return _orig_na2d(query, key, value, kernel_size, *args, **kwargs)

    _natten.na2d = _na2d_dispatch
    _natten._original_na2d = _orig_na2d  # type: ignore[attr-defined]

    # If anything imported `from natten import na2d` before our shim ran,
    # it holds a stale reference to the original function.  Walk
    # sys.modules and swap any module-local `na2d` binding identical (by
    # object identity) to the original we just replaced.  This is the
    # same trick used by the rental capture wrapper — proven necessary
    # for NAF's `from natten import na2d` import pattern.
    import sys as _sys
    _patched_local = []
    for _modname, _mod in list(_sys.modules.items()):
        if _mod is None or _mod is _natten:
            continue
        try:
            _local = getattr(_mod, "na2d", None)
        except Exception:
            continue
        if _local is _orig_na2d:
            try:
                setattr(_mod, "na2d", _na2d_dispatch)
                _patched_local.append(_modname)
            except Exception:
                pass
    if _patched_local:
        # Visible-but-not-noisy: print once per process so it's clear
        # the dispatch ALSO covers the local binding.
        print(f"[natten-mps] dispatch shim installed "
              f"(natten.na2d + local: {_patched_local})", flush=True)

    _PATCHED = True
    return True


def _na2d_mps_impl(query, key, value, kernel_size, *args, **kwargs):
    """Translate natten's modern fused na2d call into our split path
    (until na2d_fused is implemented).

    Modern natten layout: [B, X, Y, H, D]  (heads-last)
    Our kernels expect:   [B, H, X, Y, D]  (heads-second)
    """
    from . import _ops  # noqa: F401  ensures ops are registered
    from einops import rearrange

    # Resolve scale (modern na2d default is head_dim ** -0.5)
    scale = kwargs.get("scale")
    if scale is None:
        scale = query.shape[-1] ** -0.5

    # Normalize kernel_size + dilation to ints
    ks = kernel_size if isinstance(kernel_size, int) else int(kernel_size[0])
    dilation = kwargs.get("dilation", 1)
    if not isinstance(dilation, int):
        dilation = int(dilation[0])

    # Modern layout -> legacy split layout
    q = rearrange(query, "b x y h d -> b h x y d").contiguous()
    k = rearrange(key,   "b x y h d -> b h x y d").contiguous()
    v = rearrange(value, "b x y h d -> b h x y d").contiguous()

    attn = torch.ops.natten_mps.na2d_qk(q, k, ks, dilation) * scale
    attn = attn.softmax(dim=-1).to(v.dtype)
    out = torch.ops.natten_mps.na2d_av(attn, v, ks, dilation)

    return rearrange(out, "b h x y d -> b x y h d").contiguous()
