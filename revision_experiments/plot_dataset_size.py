#!/usr/bin/env python3
"""Plot first-hitting epoch histograms across dataset sizes (Figure 4)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import core

RR_COLOR, SGD_COLOR = "#1f77b4", "#ff7f0e"


def load_runs(results_dir: Path):
    runs = {}
    for path in sorted(Path(results_dir).glob("**/runs/*.json")):
        data = json.loads(path.read_text())
        if data.get("status") != "complete":
            continue
        cfg = data["config"]
        key = (int(cfg["n_train"]), cfg["algorithm"], int(cfg["seed"]))
        norms = [float(h["grad_norm"]) for h in data["history"]]
        runs[key] = norms
    if not runs:
        raise ValueError(f"No completed runs found under {results_dir}")
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epsilon", type=float, default=1e-3)
    p.add_argument("--n-trains", type=int, nargs="*", default=None)
    args = p.parse_args()

    runs = load_runs(args.results)
    sizes = sorted(args.n_trains) if args.n_trains else sorted({k[0] for k in runs})
    if sizes == [7500, 15000, 30000, 45000, 60000]:
        sizes = [15000, 30000, 45000, 60000]
    seeds = sorted({k[2] for k in runs if k[0] in sizes})
    max_epoch = len(next(iter(runs.values()))) - 1

    bin_width = max(1, max_epoch // 20)
    edges = np.array([-0.5, 0.5, *np.arange(0.5 + bin_width, max_epoch + 0.6, bin_width)])
    centers, widths = (edges[:-1] + edges[1:]) / 2.0, np.diff(edges)
    nonhit_x = max_epoch * 1.25

    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, axes = plt.subplots(1, len(sizes), figsize=(6.5, 2.6), sharex=True, sharey=True, layout="constrained")
    if len(sizes) == 1:
        axes = [axes]

    summary_rows = []
    ymax = 5
    for idx, (ax, n) in enumerate(zip(axes, sizes)):
        for alg, color, sign in (("rr", RR_COLOR, -1), ("sgd", SGD_COLOR, 1)):
            paired_seeds = [s for s in seeds if (n, alg, s) in runs]
            hits = [
                next((t for t, g in enumerate(runs[(n, alg, s)]) if g <= args.epsilon), None)
                for s in paired_seeds
            ]
            finite = [t for t in hits if t is not None]
            nonhits = len(hits) - len(finite)
            all_censored = [t if t is not None else max_epoch + 1 for t in hits]
            uncond_med = float(np.median(all_censored))
            summary_rows.append({
                "n_train": n,
                "algorithm": alg,
                "trials": len(hits),
                "hits": len(finite),
                "nonhits": nonhits,
                "median_all_trials": f">{max_epoch}" if uncond_med > max_epoch else uncond_med,
                "median_hits_only": float(np.median(finite)) if finite else None,
            })
            counts = np.histogram(finite, bins=edges)[0]
            ymax = max(ymax, int(counts.max(initial=0)), nonhits)
            ax.bar(centers + sign * widths * 0.21, counts, width=widths * 0.4, color=color, label=alg.upper())
            ax.bar(nonhit_x + sign * (max_epoch * 0.015), nonhits, width=max_epoch * 0.028, color=color)

        ax.axvline(max_epoch * 1.1, color="0.65", linestyle=":", linewidth=0.7)
        ax.set_title(f"({chr(97 + idx)}) $n={n}$", fontsize=8.5)
        ax.set_xlim(-max_epoch * 0.04, max_epoch * 1.4)
        ax.set_xticks([0, max_epoch // 2, max_epoch, nonhit_x], ["0", str(max_epoch // 2), str(max_epoch), f">{max_epoch}"])
        ax.grid(axis="y", color="0.85", linewidth=0.6)

    axes[0].set_ylim(0, ymax * 1.12)
    axes[0].set_ylabel("Count")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=8)

    args.output.mkdir(parents=True, exist_ok=True)
    core.write_csv(args.output / "hitting_time_summary.csv", summary_rows)
    pdf_path = args.output / "rr_dataset_size_hitting.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {pdf_path} and {args.output / 'hitting_time_summary.csv'}")


if __name__ == "__main__":
    main()
