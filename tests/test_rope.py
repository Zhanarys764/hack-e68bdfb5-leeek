import torch
import pytest
from kernels.rope import apply_rope

@pytest.mark.parametrize("batch_size, seq_len, num_heads, head_dim", [
    (2, 128, 4, 64),
    (1, 256, 8, 128),
])
def test_rope(batch_size, seq_len, num_heads, head_dim):
    device = "cuda"
    dtype = torch.float16
    
    # Инициализация данных
    q = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    
    # cos и sin формы [seq_len, head_dim // 2]
    half_dim = head_dim // 2
    cos = torch.cos(torch.randn(seq_len, half_dim, device=device, dtype=torch.float32))
    sin = torch.sin(torch.randn(seq_len, half_dim, device=device, dtype=torch.float32))
    
    # Эталонный расчет на PyTorch
    def pytorch_rope(q, cos, sin):
        half_dim = q.shape[-1] // 2
        x1 = q[..., :half_dim].float()
        x2 = q[..., half_dim:].float()
        
        # Расширяем cos/sin под батч и головы для удобства сравнения
        c = cos.unsqueeze(0).unsqueeze(2) # [1, seq_len, 1, half_dim]
        s = sin.unsqueeze(0).unsqueeze(2)
        
        out1 = x1 * c - x2 * s
        out2 = x1 * s + x2 * c
        return torch.cat([out1, out2], dim=-1).to(dtype)

    ref_out = pytorch_rope(q, cos, sin)
    
    # Расчет через Triton ядро
    tri_out = apply_rope(q, cos, sin)
    
    # Проверка точности
    assert torch.allclose(tri_out, ref_out, atol=1e-2, rtol=1e-2)
