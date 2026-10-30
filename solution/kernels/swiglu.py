import torch
import triton
import triton.language as tl

@triton.jit
def _swiglu_forward(
    X, Out, n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    # SwiGLU: x * sigmoid(x)
    silu_x = x / (1.0 + tl.exp(-x))
    out = silu_x
    tl.store(Out + offsets, out.to(X.dtype.element_ty), mask=mask)

def triton_swiglu(x):
    output = torch.empty_like(x)
    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    _swiglu_forward[grid](x, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return output