import torch
import pytest
from kernels.cross_entropy import cross_entropy_loss

@pytest.mark.parametrize("batch_size, vocab_size", [
    (16, 1024),
    (32, 2048),
])
def test_cross_entropy(batch_size, vocab_size):
    device = "cuda"
    
    # Инициализация данных
    logits = torch.randn(batch_size, vocab_size, device=device, dtype=torch.float32)
    targets = torch.randint(0, vocab_size, (batch_size,), device=device, dtype=torch.long)
    
    # Эталонный расчет через PyTorch (torch.nn.functional.cross_entropy возвращает средний loss)
    ref_loss = torch.nn.functional.cross_entropy(logits, targets)
    
    # Расчет через Triton ядро
    tri_loss = cross_entropy_loss(logits, targets)
    
    # Проверка точности
    assert torch.allclose(tri_loss, ref_loss, atol=1e-2, rtol=1e-2)
