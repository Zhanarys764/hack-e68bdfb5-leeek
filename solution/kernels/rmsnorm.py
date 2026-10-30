import torch
import triton
import triton.language as tl

@triton.jit
def _rms_norm_forward(
    X, W, Out, Rstd,
    stride_x_row, stride_out_row,
    N: tl.constexpr, BLOCK_SIZE: tl.constexpr, eps: tl.constexpr
):
    row_idx = tl.program_id(0)
    X += row_idx * stride_x_row
    Out += row_idx * stride_out_row

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)
    tl.store(Rstd + row_idx, rstd)

    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    normed = x * rstd
    out = normed * w
    tl.store(Out + cols, out.to(X.dtype.element_ty), mask=mask)

def triton_rms_norm(x, weight, eps=1e-5):
    M, N = x.shape
    output = torch.empty_like(x)
    rstd = torch.empty(M, dtype=torch.float32, device=x.device)
    BLOCK_SIZE = triton.next_power_of_2(N)
    if BLOCK_SIZE > 4096:
        BLOCK_SIZE = 4096
    grid = (M,)
    _rms_norm_forward[grid](
        x, weight, output, rstd,
        x.stride(0), output.stride(0),
        N, BLOCK_SIZE=BLOCK_SIZE, eps=eps
    )
    return output