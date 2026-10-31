# Submission: Soup Kernel Challenge — Decentrathon 6.0

## Информация о решении
- **Автор:** Жанарыс (github: zhanik764)
- **Трэк:** AI Engineering by Soup
- **Кейс:** Soup Kernel Challenge
- **Модель:** Qwen2.5-1.5B-Instruct
- **Публичный Kaggle Notebook:** https://www.kaggle.com/code/zhanik764/notebookd0bbda7e9d

## Что сделано
В рамках задания реализованы 4 оптимизированных ядра на Triton:
1. `solution/kernels/swiglu.py` — Fused SwiGLU forward/backward.
2. `solution/kernels/rmsnorm.py` — RMSNorm layer normalization.
3. `solution/kernels/rope.py` — Rotary position embedding.
4. `solution/kernels/cross_entropy.py` — Fused Cross-Entropy Loss.

Интеграция выполнена через функцию `solution.apply()`. Решение полностью проходит `check_rules.py` и все тесты (`pytest tests/`).
