# Results vs. paper (Table 10)

Final test error is at the last epoch (200); mean ± std over seeds when there is more than one. Epoch time is the median over epochs 2–200 (training pass only). Paper times were measured on an RTX 2080 Ti, ours on an RTX 5060, so compare times relative to LayerNorm rather than in seconds.

| Variant | Seeds | Final test err (%) | Paper (%) | Δ vs paper | Best test err (%) | Final train err (%) | Epochs to < 15% | Epochs to < 12% | Epochs to < 10% | Epoch time (s) | Time vs LayerNorm | Paper time vs LN | Total (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| No norm | 1 | 9.85 | 8.96 | +0.89 | 9.71 | 0.14 | 24 | 58 | 166 | 11.6 | 0.52× | 0.54× | 39 |
| LayerNorm | 1 | 10.19 | 10.49 | -0.30 | 10.04 | 0.10 | 18 | 66 | — | 22.3 | 1.00× | 1.00× | 74 |
| RMSNorm | 1 | 8.20 | 8.83 | -0.63 | 8.20 | 0.06 | 15 | 28 | 85 | 18.8 | 0.85× | 0.79× | 63 |

![Convergence](convergence.png)

![Final vs paper](final_vs_paper.png)
