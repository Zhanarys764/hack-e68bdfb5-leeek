import torch
import pytest
from kernels.rmsnorm import rms_norm

@pytest.mark.parametrize("batch_size, seq_len, hidden_size", [
    (2, 512, 768),
    (4, 1024, 2048),
])
def test_rms_norm(batch_size, seq_len, hidden_size):
    device = "cuda"
    
    # Инициализация входных данных
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float16)
    weight = torch.ones(hidden_size, device=device, dtype=torch.float16)
    
    eps = 1e-5
    
    # Эталонный расчет через PyTorch
    def pytorch_rms_norm(x, w, eps):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + eps) * w

    ref_out = pytorch_rms_norm(x.float(), weight.float(), eps).to(torch.float16)
    
    # Расчет через Triton ядро
    tri_out = rms_norm(x, weight, eps)
    
    # Проверка точности
    assert torch.allclose(tri_out, ref_out, atol=1e-2, rtol=1e-2)
