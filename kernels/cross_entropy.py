import torch
import triton
import triton.language as tl

@triton.jit
def _cross_entropy_fwd_kernel(
    Logits, Targets, Loss,
    stride_logits_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    Logits += row_idx * stride_logits_row
    
    # 1. Находим максимальный элемент в строке для численной стабильности (LogSumExp)
    max_val = -float('inf')
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        logits = tl.load(Logits + cols, mask=mask, other=-float('inf')).to(tl.float32)
        max_val = tl.max(tl.where(mask, logits, max_val), axis=0)
        
    # 2. Сумма экспонент (sum(exp(logits - max_val)))
    sum_exp = 0.0
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        logits = tl.load(Logits + cols, mask=mask, other=-float('inf')).to(tl.float32)
        sum_exp += tl.sum(tl.exp(logits - max_val), axis=0)
        
    log_sum_exp = max_val + tl.math.log(sum_exp)
    
    # 3. Получаем таргет для текущей строки
    target_idx = tl.load(Targets + row_idx)
    
    # 4. Считаем loss для элемента: -logit[target] + log_sum_exp
    target_logit = tl.load(Logits + target_idx).to(tl.float32)
    loss = log_sum_exp - target_logit
    
    tl.store(Loss + row_idx, loss)

def cross_entropy_loss(logits, targets):
    logits = logits.contiguous()
    targets = targets.contiguous()
    
    # Поддерживаем 2D логиты [batch_size, vocab_size]
    batch_size, vocab_size = logits.shape
    loss = torch.empty(batch_size, device=logits.device, dtype=torch.float32)
    
    BLOCK_SIZE = triton.next_power_of_2(vocab_size)
    if BLOCK_SIZE > 4096:
        BLOCK_SIZE = 4096
        
    grid = (batch_size,)
    
    _cross_entropy_fwd_kernel[grid](
        logits, targets, loss,
        logits.stride(0),
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return loss.mean()
