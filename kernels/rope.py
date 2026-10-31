import torch
import triton
import triton.language as tl

@triton.jit
def _rope_kernel(
    Q, Q_out,
    Cos, Sin,
    stride_q_batch, stride_q_row, stride_q_head,
    stride_cos_row,
    N_CTX, H, DIM,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    row_idx = tl.program_id(1)
    head_idx = tl.program_id(2)
    
    Q_offset = batch_idx * stride_q_batch + row_idx * stride_q_row + head_idx * stride_q_head
    Q_ptr = Q + Q_offset
    Q_out_ptr = Q_out + Q_offset
    
    Cos_ptr = Cos + row_idx * stride_cos_row
    Sin_ptr = Sin + row_idx * stride_cos_row

    half_dim = DIM // 2
    
    for off in range(0, half_dim, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < half_dim
        
        x1 = tl.load(Q_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(Q_ptr + cols + half_dim, mask=mask, other=0.0).to(tl.float32)
        
        cos = tl.load(Cos_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(Sin_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        
        tl.store(Q_out_ptr + cols, out1.to(Q.dtype.element_ty), mask=mask)
        tl.store(Q_out_ptr + cols + half_dim, out2.to(Q.dtype.element_ty), mask=mask)

def apply_rope(q, cos, sin):
    q = q.contiguous()
    batch_size, seq_len, num_heads, head_dim = q.shape
    q_out = torch.empty_like(q)
    
    stride_q_batch = q.stride(0)
    stride_q_row = q.stride(1)
    stride_q_head = q.stride(2)
    stride_cos_row = cos.stride(-2)
    
    BLOCK_SIZE = triton.next_power_of_2(head_dim // 2)
    if BLOCK_SIZE > 1024:
        BLOCK_SIZE = 1024

    grid = (batch_size, seq_len, num_heads)
    
    _rope_kernel[grid](
        q, q_out,
        cos, sin,
        stride_q_batch, stride_q_row, stride_q_head,
        stride_cos_row,
        seq_len, num_heads, head_dim,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return q_out
