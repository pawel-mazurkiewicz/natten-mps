# natten-mps

A Metal/MPS backend for [NATTEN](https://github.com/SHI-Labs/NATTEN) — Neighborhood
Attention on Apple Silicon.

**Status:** pre-alpha. Active development. Public goal is a `metal-fna` backend
addition to upstream natten.

## Why

natten 0.21+ ships CUDA-only backends (`cutlass-fna`, `hopper-fna`, `blackwell-fna`,
`flex-fna`). `flex-fna` runs on CPU via `torch.nn.attention.flex_attention` but
there is no path that runs on Apple Silicon GPUs. Models that depend on natten —
e.g. [valeoai/NAF](https://github.com/valeoai/NAF) — therefore either fail on
MPS or silently fall back to CPU.

`natten-mps` provides two custom MPS kernels backed by hand-written Metal
Shading Language:

- `na2d_qk` — windowed neighborhood dot product (Q·K)
- `na2d_av` — windowed weighted gather (attn · V)

…plus a fused `na2d` (Flash-style online softmax) targeting parity with natten's
CUDA `cutlass-fna` reference at ≤ 1e-4 max-abs (fp32).

## Usage (planned)

```python
import natten_mps   # registers ops + monkey-patches natten dispatch
import natten

# natten.na2d now dispatches to Metal kernels when inputs are on MPS,
# falls through to upstream backends on CPU / CUDA.
out = natten.na2d(q, k, v, kernel_size=9, dilation=1, stride=1)
```

Direct ops:
```python
from natten_mps import na2d_qk, na2d_av, na2d_fused
```

## Layout

```
natten_mps/
  __init__.py        # registers ops + shim on import
  _compile.py        # lazy torch.mps.compile_shader singleton
  _ops.py            # @custom_op + register_kernel("mps")
  _shim.py           # monkey-patch natten dispatch for MPS tensors
  shaders/
    na2d_qk.metal    # split path: Q·K
    na2d_av.metal    # split path: attn·V
    na2d_fused.metal # fused Flash-style (v2)
tests/
  test_parity.py     # vs natten 0.17.5 CPU naive (windowing/boundary spec)
  test_cuda_golden.py # vs CUDA cutlass-fna captured tensors
  test_boundary.py   # corner/edge/center positions
  test_dilation.py   # dilation ∈ {1, 2, 4}
```

## Reference & licensing

Algorithm spec follows natten 0.17.5 CPU naive (BSD-3 / Apache-2.0 license
mix per SHI-Labs/NATTEN). Validation references are captured CUDA
`cutlass-fna` outputs at NAF's actual shapes. MIT-licensed.
