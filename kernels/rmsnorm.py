import torch
import triton
import triton.language as tl

@triton.jit
def _rms_norm_fwd_kernel(
    X,           
    Y,           
    W,           
    stride_x_row,
    stride_y_row,
    N,           
    eps,         
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    X += row_idx * stride_x_row
    Y += row_idx * stride_y_row

    _sum = 0.0
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.sum(x * x, axis=0)

    mean_sq = _sum / N
    rsigma = tl.math.rsqrt(mean_sq + eps)

    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        output = x * rsigma * w
        tl.store(Y + cols, output.to(Y.dtype.element_ty), mask=mask)

class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps=1e-5):
        x_contig = x.contiguous()
        weight_contig = weight.contiguous()
        original_shape = x_contig.shape
        
        M = x_contig.numel() // x_contig.shape[-1]
        N = x_contig.shape[-1]
        y = torch.empty_like(x_contig)
        
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE > 4096:
            BLOCK_SIZE = 4096

        grid = (M,)
        _rms_norm_fwd_kernel[grid](
            x_contig, y, weight_contig,
            x_contig.stride(-2) if x_contig.ndim > 1 else N,
            y.stride(-2) if y.ndim > 1 else N,
            N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y.view(original_shape)

def rms_norm(x, weight, eps=1e-5):
    return RMSNormFunction.apply(x, weight, eps)
