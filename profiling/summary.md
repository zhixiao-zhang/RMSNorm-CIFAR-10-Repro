# Normalization profiling (NVIDIA GeForce RTX 5060, torch 2.15.0+cu132, batch 100, norm_dims hw)

Step = forward + backward + Adam on one batch. Overhead is relative to the no-norm model. Norm layers = all norm layers timed in isolation (fwd+bwd) and summed. Epoch estimate = step time x 500 steps, excluding data movement and evaluation.

| Variant | Step (ms) | Overhead vs none | Est. s/epoch | Norm layers fwd (ms) | Norm layers fwd+bwd (ms) | Norm share of step |
|---|---|---|---|---|---|---|
| none | 22.91 +/- 0.13 | +0.00 ms (+0.0%) | 11.5 | 0.00 | 0.00 | - |
| layernorm_naive | 44.25 +/- 0.86 | +21.34 ms (+93.2%) | 22.1 | 6.69 | 23.62 | 53.4% |
| rmsnorm_naive | 37.25 +/- 0.09 | +14.34 ms (+62.6%) | 18.6 | 4.26 | 16.58 | 44.5% |
| layernorm_builtin | 29.46 +/- 0.10 | +6.55 ms (+28.6%) | 14.7 | 3.22 | 8.33 | 28.3% |
| rmsnorm_builtin | 29.54 +/- 0.41 | +6.63 ms (+28.9%) | 14.8 | 3.07 | 8.34 | 28.2% |

Time RMSNorm saves relative to LayerNorm (negative = RMSNorm is slower):

- Naive ops: train step +15.8%, norm layers +29.8%
- Fused builtin kernels: train step -0.3%, norm layers -0.1%
- Paper Table 10 (RTX 2080 Ti, Theano): epoch time +20.5% (39 s -> 31 s)
