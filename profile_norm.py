"""Profile the cost of LayerNorm vs RMSNorm in ConvPool-CNN-C on the GPU.

Three measurements, all on random data (training state does not change the cost):

1. Step timing: forward and full training step (forward + backward + Adam) for
   each model variant, timed with CUDA events. Normalization overhead is the
   difference to the no-norm baseline.
2. Layer microbenchmark: every norm layer of the network in isolation, at the
   exact input shapes it sees in the model, forward and forward+backward.
   Summed over the network this is the cost the norm layers add per step.
3. Kernel tables: torch.profiler over a few training steps per variant, listing
   the top GPU kernels / ops (optionally a Chrome trace for each variant).

Outputs in --out-dir (default: profiling/):
  step_times.csv, layer_bench.csv, summary.md, kernels_<variant>.txt,
  traces/<variant>.json (only with --trace; open in chrome://tracing or Perfetto)

Do not run this while a training job is using the GPU: both timings would be wrong.

Example:
  python profile_norm.py
  python profile_norm.py --steps 50 --repeats 3 --trace
"""

import argparse
import csv
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, schedule

from models import ConvPoolCNNC, LayerNorm, RMSNorm, _Norm

VARIANTS = [  # (norm, impl)
    ("none", "naive"),
    ("layernorm", "naive"),
    ("rmsnorm", "naive"),
    ("layernorm", "builtin"),
    ("rmsnorm", "builtin"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--norm-dims", default="hw", choices=["hw", "chw"])
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20, help="untimed iterations before timing")
    p.add_argument("--steps", type=int, default=100, help="iterations per timed repeat")
    p.add_argument("--repeats", type=int, default=5, help="timed repeats (mean and std reported)")
    p.add_argument("--trace", action="store_true", help="also export Chrome traces")
    p.add_argument("--out-dir", default="profiling")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def variant_name(norm, impl):
    return "none" if norm == "none" else f"{norm}_{impl}"


def cuda_time_ms(fn, warmup, iters, repeats):
    """Mean and std (over repeats) of the per-call GPU time of fn, in ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / iters)
    return float(np.mean(times)), float(np.std(times))


def make_step(model, opt, x, y):
    def forward():
        model(x)

    def train_step():
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return forward, train_step


def norm_input_shapes(norm_dims, batch_size, device):
    """Input shape of every norm layer in the network, with counts."""
    model = ConvPoolCNNC("rmsnorm", norm_dims).to(device)
    shapes = []
    hooks = [m.register_forward_pre_hook(lambda m, inp: shapes.append(tuple(inp[0].shape)))
             for m in model.modules() if isinstance(m, _Norm)]
    with torch.no_grad():
        model(torch.randn(batch_size, 3, 32, 32, device=device))
    for h in hooks:
        h.remove()
    return Counter(shapes)


def bench_layers(args, device):
    shapes = norm_input_shapes(args.norm_dims, args.batch_size, device)
    rows = []
    for norm_cls in (LayerNorm, RMSNorm):
        for impl in ("naive", "builtin"):
            for shape, count in shapes.items():
                layer = norm_cls(shape[1], args.norm_dims, impl).to(device)
                x = torch.randn(shape, device=device, requires_grad=True)
                g = torch.randn(shape, device=device)
                inputs = (x, layer.weight, layer.bias)

                def fwd():
                    layer(x)

                def fwd_bwd():
                    torch.autograd.grad(layer(x), inputs, g)

                f_ms, f_sd = cuda_time_ms(fwd, args.warmup, args.steps, args.repeats)
                fb_ms, fb_sd = cuda_time_ms(fwd_bwd, args.warmup, args.steps, args.repeats)
                rows.append(dict(norm=norm_cls.__name__.lower(), impl=impl,
                                 shape="x".join(map(str, shape)), count=count,
                                 fwd_ms=f_ms, fwd_std=f_sd, fwd_bwd_ms=fb_ms, fwd_bwd_std=fb_sd))
                print(f"  {norm_cls.__name__:9s} {impl:7s} {str(shape):22s} x{count}: "
                      f"fwd {f_ms:.4f} ms, fwd+bwd {fb_ms:.4f} ms")
    return rows


def kernel_table(model, train_step, name, args):
    sort_key = "device_time_total"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=1, warmup=3, active=5)) as prof:
        for _ in range(9):
            train_step()
            prof.step()
    try:
        table = prof.key_averages().table(sort_by=sort_key, row_limit=25)
    except (AttributeError, KeyError):  # older torch
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=25)
    with open(os.path.join(args.out_dir, f"kernels_{name}.txt"), "w", encoding="utf-8") as f:
        f.write(f"# {name}: top ops over 5 training steps, sorted by GPU time\n\n{table}\n")
    if args.trace:
        os.makedirs(os.path.join(args.out_dir, "traces"), exist_ok=True)
        prof.export_chrome_trace(os.path.join(args.out_dir, "traces", f"{name}.json"))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for profiling")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    print(f"Device: {gpu} | torch {torch.__version__} | batch {args.batch_size} | "
          f"norm_dims {args.norm_dims}")

    x = torch.randn(args.batch_size, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (args.batch_size,), device=device)

    # 1 + 3. Step timing and kernel tables per variant.
    step_rows = []
    for norm, impl in VARIANTS:
        name = variant_name(norm, impl)
        model = ConvPoolCNNC(norm, args.norm_dims, impl).to(device).train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        forward, train_step = make_step(model, opt, x, y)
        f_ms, f_sd = cuda_time_ms(forward, args.warmup, args.steps, args.repeats)
        s_ms, s_sd = cuda_time_ms(train_step, args.warmup, args.steps, args.repeats)
        kernel_table(model, train_step, name, args)
        step_rows.append(dict(variant=name, norm=norm, impl=impl,
                              forward_ms=f_ms, forward_std=f_sd,
                              step_ms=s_ms, step_std=s_sd))
        print(f"{name:18s} forward {f_ms:7.3f} +/- {f_sd:.3f} ms | "
              f"train step {s_ms:7.3f} +/- {s_sd:.3f} ms")
        del model, opt
        torch.cuda.empty_cache()

    # 2. Norm layers in isolation.
    print("Norm layer microbenchmark:")
    layer_rows = bench_layers(args, device)

    write_csv(os.path.join(args.out_dir, "step_times.csv"), step_rows)
    write_csv(os.path.join(args.out_dir, "layer_bench.csv"), layer_rows)

    # Summary table.
    base = next(r for r in step_rows if r["norm"] == "none")["step_ms"]
    steps_per_epoch = 50000 // args.batch_size
    totals = {}
    for r in layer_rows:
        key = f"{r['norm']}_{r['impl']}"
        t = totals.setdefault(key, [0.0, 0.0])
        t[0] += r["count"] * r["fwd_ms"]
        t[1] += r["count"] * r["fwd_bwd_ms"]

    lines = [
        f"# Normalization profiling ({gpu}, torch {torch.__version__}, "
        f"batch {args.batch_size}, norm_dims {args.norm_dims})",
        "",
        "Step = forward + backward + Adam on one batch. Overhead is relative to the "
        "no-norm model. Norm layers = all norm layers timed in isolation (fwd+bwd) "
        f"and summed. Epoch estimate = step time x {steps_per_epoch} steps, "
        "excluding data movement and evaluation.",
        "",
        "| Variant | Step (ms) | Overhead vs none | Est. s/epoch | Norm layers fwd (ms) "
        "| Norm layers fwd+bwd (ms) | Norm share of step |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in step_rows:
        over = r["step_ms"] - base
        nf, nfb = totals.get(r["variant"], [0.0, 0.0])
        share = f"{nfb / r['step_ms']:.1%}" if r["norm"] != "none" else "-"
        lines.append(
            f"| {r['variant']} | {r['step_ms']:.2f} +/- {r['step_std']:.2f} | "
            f"{over:+.2f} ms ({over / base:+.1%}) | {r['step_ms'] * steps_per_epoch / 1000:.1f} | "
            f"{nf:.2f} | {nfb:.2f} | {share} |")

    def saved(a, b):  # fraction of a's time that b saves (negative = b is slower)
        return 1 - b / a

    step = {r["variant"]: r["step_ms"] for r in step_rows}
    lines += [
        "",
        "Time RMSNorm saves relative to LayerNorm (negative = RMSNorm is slower):",
        "",
        f"- Naive ops: train step {saved(step['layernorm_naive'], step['rmsnorm_naive']):+.1%}, "
        f"norm layers {saved(totals['layernorm_naive'][1], totals['rmsnorm_naive'][1]):+.1%}",
        f"- Fused builtin kernels: train step "
        f"{saved(step['layernorm_builtin'], step['rmsnorm_builtin']):+.1%}, "
        f"norm layers {saved(totals['layernorm_builtin'][1], totals['rmsnorm_builtin'][1]):+.1%}",
        "- Paper Table 10 (RTX 2080 Ti, Theano): epoch time +20.5% (39 s -> 31 s)",
    ]
    summary = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print()
    print(summary)


if __name__ == "__main__":
    main()
