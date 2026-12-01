"""Train ConvPool-CNN-C on CIFAR-10 with no norm / LayerNorm / RMSNorm.

Protocol (RMSNorm paper App. A.4 + TimSalimans/weight_norm train.py):
  Adam, batch size 100, 200 epochs
  lr 3e-4 for the no-norm baseline, 3e-3 for normalized models
  lr constant for the first half, then linear decay to ~0:
      lr_epoch = lr * min(2 - epoch / (epochs/2), 1)
  Adam beta1 = 0.9 for the first half, 0.5 for the second; beta2 = 0.999

Examples:
  python train.py --norm none
  python train.py --norm layernorm
  python train.py --norm rmsnorm
  python train.py --norm rmsnorm --epochs 2 --subset 5000   # quick smoke test

Each run writes runs/<name>/{config.json, log.csv, summary.json, model.pt}.
log.csv has per-epoch train loss/error, test loss/error, lr, and GPU-synced
training time (seconds, training pass only, evaluation excluded).
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import load_cifar10_zca
from models import NORM_TYPES, ConvPoolCNNC


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--norm", required=True, choices=NORM_TYPES)
    p.add_argument("--norm-dims", default="hw", choices=["hw", "chw"],
                   help="axes for norm statistics on conv maps: hw = paper (per channel), "
                        "chw = standard CNN LayerNorm")
    p.add_argument("--impl", default="naive", choices=["naive", "builtin"],
                   help="naive = explicit torch ops; builtin = fused F.layer_norm/F.rms_norm")
    p.add_argument("--lr", type=float, default=None,
                   help="default: 3e-4 for --norm none, 3e-3 otherwise")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--subset", type=int, default=0,
                   help="use only the first N training images (0 = all); for smoke tests")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--name", default=None, help="run name (default: auto)")
    p.add_argument("--deterministic", action="store_true",
                   help="deterministic cuDNN (slower; off by default so timing is realistic)")
    p.add_argument("--no-save", action="store_true", help="skip saving model.pt")
    return p.parse_args()


def set_seed(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def schedule(epoch, epochs, base_lr):
    half = epochs / 2
    lr = base_lr * min(2.0 - epoch / half, 1.0)
    beta1 = 0.9 if epoch < half else 0.5
    return lr, beta1


@torch.no_grad()
def evaluate(model, x, y, batch_size=500):
    model.eval()
    loss_sum, wrong = 0.0, 0
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size])
        yb = y[i:i + batch_size]
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        wrong += (logits.argmax(1) != yb).sum().item()
    return loss_sum / len(x), wrong / len(x)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    args = parse_args()
    if args.lr is None:
        args.lr = 3e-4 if args.norm == "none" else 3e-3
    name = args.name or f"{args.norm}_{args.norm_dims}_{args.impl}_seed{args.seed}"
    out = os.path.join(args.out_dir, name)
    os.makedirs(out, exist_ok=True)

    set_seed(args.seed, args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Device: {gpu_name} | torch {torch.__version__}")

    # Whole dataset lives on the GPU (~740 MB float32), so no DataLoader overhead
    # pollutes the per-epoch timing.
    xtr, ytr, xte, yte = load_cifar10_zca(args.data_dir)
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
    xtr, ytr, xte, yte = (t.to(device) for t in (xtr, ytr, xte, yte))
    n = len(xtr)

    model = ConvPoolCNNC(args.norm, args.norm_dims, args.impl).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"Parameters: {n_params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    config = dict(vars(args), device=gpu_name, torch=torch.__version__, params=n_params)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    log_path = os.path.join(out, "log.csv")
    fields = ["epoch", "lr", "beta1", "train_loss", "train_error",
              "test_loss", "test_error", "epoch_time_s", "peak_mem_mb"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    epoch_times, best_test = [], 1.0
    for epoch in range(args.epochs):
        lr, beta1 = schedule(epoch, args.epochs, args.lr)
        for g in opt.param_groups:
            g["lr"], g["betas"] = lr, (beta1, 0.999)

        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        perm = torch.randperm(n, device=device)
        loss_sum = torch.zeros((), device=device)
        wrong = torch.zeros((), device=device, dtype=torch.long)
        n_seen = 0

        sync(device)
        t0 = time.perf_counter()
        for i in range(0, n - args.batch_size + 1, args.batch_size):  # drop last
            idx = perm[i:i + args.batch_size]
            xb, yb = xtr[idx], ytr[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(yb)
            wrong += (logits.detach().argmax(1) != yb).sum()
            n_seen += len(yb)
        sync(device)
        epoch_time = time.perf_counter() - t0
        epoch_times.append(epoch_time)

        train_loss, train_err = loss_sum.item() / n_seen, wrong.item() / n_seen
        test_loss, test_err = evaluate(model, xte, yte)
        best_test = min(best_test, test_err)
        peak_mb = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0

        row = [epoch + 1, f"{lr:.6g}", beta1, f"{train_loss:.5f}", f"{train_err:.5f}",
               f"{test_loss:.5f}", f"{test_err:.5f}", f"{epoch_time:.3f}", f"{peak_mb:.0f}"]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[{name}] epoch {epoch + 1:3d}/{args.epochs} lr {lr:.2e} | "
              f"train loss {train_loss:.4f} err {train_err:.2%} | "
              f"test loss {test_loss:.4f} err {test_err:.2%} | {epoch_time:.1f}s")

    # Epoch 1 includes cuDNN autotuning / warm-up, so exclude it from the mean when possible.
    timed = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    summary = dict(name=name, norm=args.norm, norm_dims=args.norm_dims, impl=args.impl,
                   final_test_error=test_err, best_test_error=best_test,
                   final_train_error=train_err,
                   mean_epoch_time_s=float(np.mean(timed)),
                   std_epoch_time_s=float(np.std(timed)),
                   total_train_time_s=float(np.sum(epoch_times)))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if not args.no_save:
        torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
