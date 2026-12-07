"""Plot training curves and summarize results against the RMSNorm paper (Table 10).

Reads every runs/<name>/{config.json, log.csv} written by train.py, groups runs
by (norm, norm_dims, impl) so several seeds are averaged, and writes to --out-dir
(default: results/):

  convergence.png      test error and train loss per epoch
  final_vs_paper.png   final test error and epoch time (relative to LayerNorm), ours vs paper
  summary.md           results table (Markdown) with the paper's numbers alongside
  summary.csv          same table, machine-readable

Example:
  python summarize_results.py
  python summarize_results.py --runs-dir runs --out-dir results
"""

import argparse
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Paper Table 10 (ConvPool-CNN-C, RTX 2080 Ti): test error (%), seconds per epoch.
PAPER = {"none": (8.96, 21.0), "layernorm": (10.49, 39.0), "rmsnorm": (8.83, 31.0)}
LABELS = {"none": "No norm", "layernorm": "LayerNorm", "rmsnorm": "RMSNorm"}
ORDER = ["none", "layernorm", "rmsnorm"]
# Categorical slots in fixed order (validated palette: blue, orange, aqua).
COLORS = {"none": "#257de0", "layernorm": "#f47230", "rmsnorm": "#00b894"}
PAPER_COLOR = "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
THRESHOLDS = (0.15, 0.12, 0.10)  # report first epoch with test error below these


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out-dir", default="results")
    return p.parse_args()


def load_runs(runs_dir):
    groups = defaultdict(list)
    for cfg_path in sorted(glob.glob(os.path.join(runs_dir, "*", "config.json"))):
        run_dir = os.path.dirname(cfg_path)
        log_path = os.path.join(run_dir, "log.csv")
        if not os.path.exists(os.path.join(run_dir, "summary.json")):
            print(f"skip {run_dir}: not finished")
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        with open(log_path) as f:
            rows = list(csv.DictReader(f))
        log = {k: np.array([float(r[k]) for r in rows])
               for k in ("epoch", "train_loss", "train_error", "test_loss",
                         "test_error", "epoch_time_s")}
        groups[(cfg["norm"], cfg["norm_dims"], cfg["impl"])].append(
            dict(seed=cfg["seed"], dir=run_dir, log=log))
    return groups


def variant_label(key):
    norm, dims, impl = key
    extra = [s for s in (dims != "hw" and dims, impl != "naive" and impl) if s]
    return LABELS[norm] + (f" ({', '.join(extra)})" if extra else "")


def mean_std(values):
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)


def first_below(test_error, epochs, th):
    hit = np.nonzero(test_error < th)[0]
    return int(epochs[hit[0]]) if len(hit) else None


def summarize(groups):
    rows = []
    for key in sorted(groups, key=lambda k: (ORDER.index(k[0]), k[1], k[2])):
        runs = groups[key]
        final = [r["log"]["test_error"][-1] * 100 for r in runs]
        best = [r["log"]["test_error"].min() * 100 for r in runs]
        train = [r["log"]["train_error"][-1] * 100 for r in runs]
        # Median over epochs 2..N per run (epoch 1 includes cuDNN autotuning),
        # robust to a few epochs slowed by other GPU use.
        times = [st.median(r["log"]["epoch_time_s"][1:]) for r in runs]
        total = [r["log"]["epoch_time_s"].sum() / 60 for r in runs]
        row = dict(key=key, variant=variant_label(key), norm=key[0], seeds=len(runs),
                   final=mean_std(final), best=mean_std(best), train=mean_std(train),
                   time=mean_std(times), total_min=float(np.mean(total)))
        for th in THRESHOLDS:
            eps = [first_below(r["log"]["test_error"], r["log"]["epoch"], th) for r in runs]
            row[f"ep_{th}"] = (None if any(e is None for e in eps) else float(np.mean(eps)))
        rows.append(row)

    # Epoch time relative to LayerNorm with the same dims/impl.
    lookup = {r["key"]: r for r in rows}
    for r in rows:
        ln = lookup.get(("layernorm",) + r["key"][1:])
        r["time_vs_ln"] = r["time"][0] / ln["time"][0] if ln else None
    return rows


def fmt_pm(ms, digits=2):
    m, s = ms
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if s else "")


def write_tables(rows, out_dir):
    th_cols = [f"Epochs to < {int(th * 100)}%" for th in THRESHOLDS]
    header = (["Variant", "Seeds", "Final test err (%)", "Paper (%)", "Δ vs paper",
               "Best test err (%)", "Final train err (%)"] + th_cols +
              ["Epoch time (s)", "Time vs LayerNorm", "Paper time vs LN", "Total (min)"])
    table = []
    for r in rows:
        paper_err, paper_t = PAPER[r["norm"]]
        paper_ln_t = PAPER["layernorm"][1]
        table.append([
            r["variant"], str(r["seeds"]), fmt_pm(r["final"]), f"{paper_err:.2f}",
            f"{r['final'][0] - paper_err:+.2f}", fmt_pm(r["best"]), fmt_pm(r["train"]),
            *[("—" if r[f"ep_{th}"] is None else f"{r[f'ep_{th}']:.0f}") for th in THRESHOLDS],
            fmt_pm(r["time"], 1),
            "—" if r["time_vs_ln"] is None else f"{r['time_vs_ln']:.2f}×",
            f"{paper_t / paper_ln_t:.2f}×", f"{r['total_min']:.0f}",
        ])

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)

    md = ["# Results vs. paper (Table 10)", "",
          "Final test error is at the last epoch (200); mean ± std over seeds when there "
          "is more than one. Epoch time is the median over epochs 2–200 (training pass "
          "only). Paper times were measured on an RTX 2080 Ti, ours on an RTX 5060, so "
          "compare times relative to LayerNorm rather than in seconds.", "",
          "| " + " | ".join(header) + " |",
          "|" + "---|" * len(header)]
    md += ["| " + " | ".join(row) + " |" for row in table]
    md += ["", "![Convergence](convergence.png)", "", "![Final vs paper](final_vs_paper.png)", ""]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return header, table


def style_axes(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=4)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def line_style(key):
    _, dims, impl = key
    return "-" if (dims, impl) == ("hw", "naive") else (0, (4, 2))


def plot_convergence(groups, rows, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=200)
    panels = [("test_error", "Test error (%)", 100, axes[0]),
              ("train_loss", "Train loss (log scale)", 1, axes[1])]
    for metric, title, scale, ax in panels:
        style_axes(ax)
        ends = []
        for r in rows:
            key = r["key"]
            curves = np.stack([run["log"][metric] for run in groups[key]]) * scale
            ep = groups[key][0]["log"]["epoch"]
            color = COLORS[key[0]]
            if len(curves) > 1:
                ax.fill_between(ep, curves.min(0), curves.max(0), color=color, alpha=0.15,
                                linewidth=0)
            mean = curves.mean(0)
            ax.plot(ep, mean, color=color, linewidth=2, linestyle=line_style(key),
                    label=r["variant"], solid_capstyle="round")
            ends.append((mean[-1], r["variant"]))
        ax.axvline(100, color=AXIS, linewidth=1, linestyle=(0, (2, 2)))
        ax.set_xlim(0, 200)
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        if metric == "test_error":
            ax.set_ylim(5, 30)
            ax.text(101, 29.3, "LR decay starts", color=INK2, fontsize=8, va="top")
        else:
            ax.set_yscale("log")
            ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.8)
        # Direct labels at line ends, nudged apart so they never overlap.
        ends.sort()
        ymin, ymax = ax.get_ylim()
        placed = []
        for val, name in ends:
            pos = val
            if placed:
                if metric == "test_error":
                    pos = max(pos, placed[-1] + 0.045 * (ymax - ymin))
                else:
                    pos = max(pos, placed[-1] * (ymax / ymin) ** 0.05)
            placed.append(pos)
            ax.annotate(name, xy=(200, val), xytext=(204, pos), textcoords="data",
                        color=INK, fontsize=8.5, va="center", annotation_clip=False)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right",
                   bbox_to_anchor=(0.97, 0.9))
    fig.suptitle("ConvPool-CNN-C on CIFAR-10: convergence", x=0.01, ha="left",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.95, 0.97), w_pad=3)
    fig.savefig(os.path.join(out_dir, "convergence.png"), facecolor="white")
    plt.close(fig)


def plot_final_vs_paper(rows, out_dir):
    base = [r for r in rows if r["key"][1:] == ("hw", "naive")] or rows
    names = [r["variant"] for r in base]
    x = np.arange(len(base))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=200)
    panels = [
        ("Final test error (%)",
         [r["final"][0] for r in base], [PAPER[r["norm"]][0] for r in base], "{:.2f}"),
        ("Epoch time relative to LayerNorm",
         [r["time_vs_ln"] or np.nan for r in base],
         [PAPER[r["norm"]][1] / PAPER["layernorm"][1] for r in base], "{:.2f}×"),
    ]
    for ax, (title, ours, paper, fmt) in zip(axes, panels):
        style_axes(ax)
        b1 = ax.bar(x - w / 2 - 0.01, ours, w, color=[COLORS[r["norm"]] for r in base],
                    label="This work (RTX 5060)")
        b2 = ax.bar(x + w / 2 + 0.01, paper, w, color=PAPER_COLOR, label="Paper (RTX 2080 Ti)")
        for bars in (b1, b2):
            for bar in bars:
                ax.annotate(fmt.format(bar.get_height()),
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=8.5, color=INK)
        ax.set_xticks(np.concatenate([x - w / 2 - 0.01, x + w / 2 + 0.01]),
                      ["Ours"] * len(x) + ["Paper"] * len(x), color=INK2, fontsize=8.5)
        for xi, name in zip(x, names):
            ax.annotate(name, (xi, 0), xytext=(0, -22), textcoords="offset points",
                        xycoords=("data", "axes fraction"), ha="center", va="top",
                        color=INK, fontsize=9.5, fontweight="bold")
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(np.nanmax(ours), max(paper)) * 1.18)
    fig.suptitle("Reproduction vs. paper (ours: RTX 5060, colored by model; "
                 "paper: Table 10, RTX 2080 Ti, gray)", x=0.01, ha="left", color=INK,
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=4)
    fig.savefig(os.path.join(out_dir, "final_vs_paper.png"), facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    groups = load_runs(args.runs_dir)
    if not groups:
        raise SystemExit(f"no finished runs in {args.runs_dir}/")
    os.makedirs(args.out_dir, exist_ok=True)
    rows = summarize(groups)
    header, table = write_tables(rows, args.out_dir)
    plot_convergence(groups, rows, args.out_dir)
    plot_final_vs_paper(rows, args.out_dir)

    # Console may not be UTF-8 (e.g. Windows code pages): print an ASCII version.
    ascii_map = str.maketrans({"Δ": "d", "×": "x", "—": "-", "±": "+/-", "–": "-"})
    header = [h.translate(ascii_map) for h in header]
    table = [[c.translate(ascii_map) for c in t] for t in table]
    widths = [max(len(h), *(len(t[i]) for t in table)) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for t in table:
        print("  ".join(c.ljust(w) for c, w in zip(t, widths)))
    print(f"\nWrote {args.out_dir}/summary.md, summary.csv, convergence.png, final_vs_paper.png")


if __name__ == "__main__":
    main()
