# Reproducing RMSNorm on CIFAR-10 (ConvPool-CNN-C)

**Group members:**
- Oscar Fang ([GitHub](https://github.com/cjsrxzdyzds))
- Zhixiao Zhang ([GitHub](https://github.com/zhixiao-zhang))

## Summary

This project reproduces the CIFAR-10 experiment from *Root Mean Square Layer
Normalization* (Zhang & Sennrich, NeurIPS 2019) in PyTorch. RMSNorm simplifies
LayerNorm by dropping mean subtraction and rescaling by the root mean square
only. The paper reports that this keeps accuracy while cutting normalization cost.

We train the paper's ConvPool-CNN-C in three variants: no normalization,
LayerNorm, and RMSNorm. We compare them on test error, convergence, and GPU
training time per epoch on an NVIDIA RTX 5060, and use profiling to measure
the overhead of the normalization layers. The target numbers are the
paper's Table 10 (test error / seconds per epoch on an RTX 2080 Ti):
Baseline 8.96% / 21, LayerNorm 10.49% / 39, RMSNorm 8.83% / 31.

| File | Purpose |
|---|---|
| `models.py` | ConvPool-CNN-C with `none` / `layernorm` / `rmsnorm` |
| `data.py` | CIFAR-10 download, `(x-127.5)/128` scaling, ZCA whitening (cached to `data/cifar10_zca.pt`) |
| `train.py` | Training loop, per-epoch CSV log with GPU-synced epoch time |
| `summarize_results.py` | Training curves and results table vs. the paper, from `runs/` |
| `profile_norm.py` | GPU profiling of normalization cost (step timing, per-layer benchmark, kernel tables) |

## Run

```bash
python train.py --norm none
python train.py --norm layernorm
python train.py --norm rmsnorm
```

Quick smoke test: `python train.py --norm rmsnorm --epochs 2 --subset 5000 --no-save`

Outputs go to `runs/<norm>_<dims>_<impl>_seed<k>/`: `config.json`, `log.csv`, `summary.json`, `model.pt`.

## Results

```bash
python summarize_results.py
```

Reads every finished run in `runs/` (several seeds of a variant are averaged) and writes
`results/summary.md`, `results/summary.csv`, `results/convergence.png` and `results/final_vs_paper.png`.

First run (seed 1, 200 epochs, RTX 5060):

| Model | Final test error | Paper | Epochs to < 12% | Epoch time | vs LayerNorm (paper) |
|---|---|---|---|---|---|
| No norm | 9.85% | 8.96% | 58 | 11.6 s | 0.52× (0.54×) |
| LayerNorm | 10.19% | 10.49% | 66 | 22.3 s | 1.00× (1.00×) |
| RMSNorm | **8.20%** | 8.83% | 28 | 18.8 s | 0.85× (0.79×) |

![Convergence](results/convergence.png)

![Reproduction vs. paper](results/final_vs_paper.png)

## Profiling

```bash
python profile_norm.py            # add --trace for Chrome traces
```

Runs on random data (the cost does not depend on training state), so it does not
need a trained model. Do not run it while a training job is using the GPU.
It measures, for none / LayerNorm / RMSNorm with both `naive` and `builtin` implementations:
1. Forward and full training-step time (CUDA events, mean ± std over repeats); overhead vs. no norm.
2. Every norm layer in isolation at its real input shape, forward and forward+backward.
3. `torch.profiler` tables of the top GPU ops per variant.

Results go to `profiling/`: `summary.md`, `step_times.csv`, `layer_bench.csv`,
`kernels_<variant>.txt`, and `traces/` (with `--trace`).

## Setup taken from the paper and reference code

Paper (Zhang & Sennrich 2019, App. A.4):
- Adam, batch size 100; lr 3e-4 for the baseline, 3e-3 for normalized models
- Normalization statistics over **H and W** (per sample, per channel); gain and bias per channel

Not stated in the paper, taken from the code the paper says it follows
(TimSalimans/weight_norm `train.py`, plus the RMSNormLayer in the bzhangGo/rmsnorm README):
- 200 epochs; lr constant for 100 epochs, then linear decay; Adam beta1 0.9 → 0.5 at epoch 100
- ZCA whitening (reg 1e-5), no augmentation, Gaussian input noise σ=0.15, dropout 0.5 after each pool
- Leaky ReLU (slope 0.1); order conv → norm → activation; conv bias removed when a norm is used
- The final dense layer (10 logits) is normalized too
- RMSNorm: `x / sqrt(mean(x²) + 1e-6)`; LayerNorm uses the same eps

## Deviations / choices to document in the report
- PyTorch instead of Theano/Lasagne; PyTorch default weight init (the reference code's init was not reproduced).
- The data-dependent init step in the reference code applies to WeightNorm only, so it is not used here.
- `--norm-dims chw` (standard CNN LayerNorm over C,H,W) is available as an ablation; default `hw` follows the paper.
- `--impl builtin` swaps the explicit ops for PyTorch's fused `F.layer_norm` / `F.rms_norm`, for the speed comparison.
- Epoch time excludes evaluation; epoch 1 (cuDNN autotuning) is left out of the mean in `summary.json`.
