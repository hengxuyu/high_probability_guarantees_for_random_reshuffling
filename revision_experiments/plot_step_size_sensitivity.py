#!/usr/bin/env python3
"""Plot paired SGD - RR step-size sensitivity heatmaps (Figure 5)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

import core

RR_COLOR, SGD_COLOR = "#1f77b4", "#ff7f0e"
DIFF_CMAP = LinearSegmentedColormap.from_list("sgd_minus_rr", [SGD_COLOR, "#ffffff", RR_COLOR])
PANELS = (
    ("train_loss", "(a) Training loss\nat $x_T$"),
    ("grad_norm", "(b) Full gradient\nnorm at $x_T$"),
    ("test_loss", "(c) Test loss\nat $x_T$"),
    ("min_test_loss", "(d) Minimum test loss\n(per seed)"),
)


def load_runs(results_dir: Path):
    runs = {}
    for path in sorted(Path(results_dir).glob("**/runs/*.json")):
        data = json.loads(path.read_text())
        if data.get("status") != "complete":
            continue
        cfg = data["config"]
        key = (float(cfg["alpha0"]), float(cfg["gamma"]), cfg["algorithm"], int(cfg["seed"]))
        runs[key] = data["history"]
    if not runs:
        raise ValueError(f"No completed runs found under {results_dir}")
    return runs


def format_cell(mean_val: float, se_val: float) -> str:
    m = f"{mean_val:+.3f}" if abs(mean_val) < 0.1 else f"{mean_val:+.2f}"
    if abs(mean_val) < 0.1:
        m = m.replace("+0.", "+.").replace("-0.", "-.")
    if not np.isfinite(se_val):
        return m
    s = f"{se_val:.3f}"[1:] if se_val < 0.1 else f"{se_val:.2f}"
    return f"{m}\n({s})"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    runs = load_runs(args.results)
    alpha0s = sorted({k[0] for k in runs})
    gammas = sorted({k[1] for k in runs})
    seeds = sorted({k[3] for k in runs})

    rows = []
    for metric, _ in PANELS:
        for alpha0 in alpha0s:
            for gamma in gammas:
                rr_vals, sgd_vals = [], []
                for seed in seeds:
                    rr_h = runs.get((alpha0, gamma, "rr", seed))
                    sgd_h = runs.get((alpha0, gamma, "sgd", seed))
                    if rr_h is None or sgd_h is None:
                        continue
                    if metric == "min_test_loss":
                        rr_vals.append(min(float(h["test_loss"]) for h in rr_h))
                        sgd_vals.append(min(float(h["test_loss"]) for h in sgd_h))
                    else:
                        rr_vals.append(float(rr_h[-1][metric]))
                        sgd_vals.append(float(sgd_h[-1][metric]))
                diffs = np.asarray(sgd_vals) - np.asarray(rr_vals)
                se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else float("nan")
                rows.append({
                    "alpha0": alpha0,
                    "gamma": gamma,
                    "metric": metric,
                    "rr_mean": float(np.mean(rr_vals)),
                    "sgd_mean": float(np.mean(sgd_vals)),
                    "paired_mean_delta": float(np.mean(diffs)),
                    "paired_se_delta": se,
                    "paired_count": len(diffs),
                })

    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.6), sharey=True, layout="constrained")
    lookup = {(r["metric"], r["alpha0"], r["gamma"]): r for r in rows}

    for idx, (ax, (metric, title)) in enumerate(zip(axes, PANELS)):
        means = np.array([[lookup[(metric, a, g)]["paired_mean_delta"] * 1000.0 for a in alpha0s] for g in gammas])
        ses = np.array([[lookup[(metric, a, g)]["paired_se_delta"] * 1000.0 for a in alpha0s] for g in gammas])
        bound = max(0.5, float(np.ceil(np.max(np.abs(means)) * 2.0) / 2.0))
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)

        img = ax.pcolormesh(
            np.arange(len(alpha0s) + 1) - 0.5,
            np.arange(len(gammas) + 1) - 0.5,
            means, cmap=DIFF_CMAP, norm=norm, shading="flat",
        )
        ax.set_title(title, fontsize=8.2)
        ax.set_xticks(range(len(alpha0s)), [f"{a:g}" for a in alpha0s])
        ax.set_yticks(range(len(gammas)), [f"{g:g}" for g in gammas])
        ax.set_xlabel(r"$\alpha_0$")
        if idx == 0:
            ax.set_ylabel(r"$\gamma$")
        for (i, j), val in np.ndenumerate(means):
            r, g, b, _ = DIFF_CMAP(norm(val))
            fg = "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.48 else "black"
            ax.text(j, i, format_cell(val, ses[i, j]), ha="center", va="center", fontsize=7.5, color=fg)
        cb = fig.colorbar(img, ax=ax, orientation="horizontal", fraction=0.085, pad=0.14, aspect=30)
        cb.set_ticks([-bound, 0.0, bound])
        cb.set_label(r"$\Delta$ ($\times 10^{-3}$)", fontsize=8)

    args.output.mkdir(parents=True, exist_ok=True)
    core.write_csv(args.output / "four_panel_statistics.csv", rows)
    pdf_path = args.output / "rr_step_size_sensitivity_four_panel.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {pdf_path} and {args.output / 'four_panel_statistics.csv'}")


if __name__ == "__main__":
    main()
