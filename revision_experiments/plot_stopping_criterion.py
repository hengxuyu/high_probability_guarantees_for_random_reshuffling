#!/usr/bin/env python3
"""Plot doubling-block step-size schedule and RR-sc stopping trajectories (Figure 6)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

import core

PURPLE, GREEN = "#9467bd", "#2ca02c"


def load_runs(results_dir: Path, alpha0: float):
    runs = []
    for path in sorted(Path(results_dir).glob("**/runs/*.json")):
        data = json.loads(path.read_text())
        if data.get("status") != "complete":
            continue
        cfg = data["config"]
        if cfg.get("algorithm") == "rr" and abs(float(cfg["alpha0"]) - alpha0) < 1e-12:
            runs.append(data)
    if not runs:
        raise ValueError(f"No completed RR runs for alpha0={alpha0} under {results_dir}")
    return sorted(runs, key=lambda r: int(r["config"]["seed"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--alpha0", type=float, default=0.05)
    p.add_argument("--threshold", type=float, default=1e-3)
    args = p.parse_args()

    runs = load_runs(args.results, args.alpha0)
    num_epochs = len(runs[0]["history"])
    epochs = np.arange(1, num_epochs + 1)
    rates = np.array([float(h["learning_rate"]) for h in runs[0]["history"]])
    g_mat = np.array([[float(h["g_norm"]) for h in r["history"]] for r in runs])
    grad_mat = np.array([[float(h["grad_start_norm"]) for h in r["history"]] for r in runs])

    trig_epochs, trig_grads = [], []
    for r in runs:
        hit = next((h for h in r["history"] if float(h["g_norm"]) <= args.threshold), None)
        if hit is not None:
            trig_epochs.append(int(hit["completed_epochs"]))
            trig_grads.append(float(hit["grad_start_norm"]))

    summary = {
        "alpha0": args.alpha0,
        "threshold": args.threshold,
        "total_runs": len(runs),
        "triggered_runs": len(trig_epochs),
        "min_trigger_epoch": min(trig_epochs) if trig_epochs else None,
        "median_trigger_epoch": float(np.median(trig_epochs)) if trig_epochs else None,
        "max_trigger_epoch": max(trig_epochs) if trig_epochs else None,
        "mean_returned_grad_norm": float(np.mean(trig_grads)) if trig_grads else None,
        "max_returned_grad_norm": float(np.max(trig_grads)) if trig_grads else None,
        "returned_grad_le_1e-2": sum(g <= 1e-2 for g in trig_grads),
    }

    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")

    ax1.stairs(rates, np.arange(0.5, num_epochs + 1.5), baseline=None, color="black", linewidth=1.2)
    ax1.set_xlim(0, num_epochs + 1)
    xticks = sorted({1, num_epochs // 4, num_epochs // 2, (3 * num_epochs) // 4, num_epochs})
    ax1.set_xticks(xticks)
    ax1.set_xlabel("Iteration / Epoch")
    ax1.set_ylabel(r"$\alpha_t$")
    fmt = ScalarFormatter(useMathText=False)
    fmt.set_powerlimits((0, 0))
    ax1.yaxis.set_major_formatter(fmt)

    ax2.set_yscale("log")
    if trig_epochs:
        lo, hi, med = summary["min_trigger_epoch"], summary["max_trigger_epoch"], summary["median_trigger_epoch"]
        ax2.axvspan(lo, hi, color="0.6", alpha=0.18, linewidth=0)
        ax2.axvline(med, color="0.4", linestyle=":", linewidth=0.9)
        ax2.text(med, 0.95, f"{lo}-{hi}", transform=ax2.get_xaxis_transform(), ha="center", va="top", fontsize=9)

    for mat, color, label in ((g_mat, PURPLE, r"$\|g_t\|$"), (grad_mat, GREEN, r"$\|\nabla f(x_t)\|$")):
        ax2.fill_between(epochs, mat.min(axis=0), mat.max(axis=0), color=color, alpha=0.14)
        ax2.plot(epochs, mat.mean(axis=0), color=color, linewidth=1.2, label=label)

    ax2.axhline(args.threshold, color="black", linestyle="--", linewidth=0.9)
    ax2.set_xlim(0, num_epochs + 1)
    ax2.set_xticks(xticks)
    ax2.set_xlabel("Iteration / Epoch")
    ax2.set_ylabel("Norm")
    ax2.legend(loc="upper right", framealpha=0.85, fontsize=9)

    args.output.mkdir(parents=True, exist_ok=True)
    core.write_csv(args.output / "first_trigger_summary.csv", [summary])
    pdf_path = args.output / "rr_stopping_criterion.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {pdf_path} and {args.output / 'first_trigger_summary.csv'}")


if __name__ == "__main__":
    main()
