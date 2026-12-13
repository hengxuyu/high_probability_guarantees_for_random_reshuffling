#!/usr/bin/env python3
"""Step-size sensitivity experiment for RR and SGD on MNIST (Figure 5)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

import core


def run_group(configs, train, test, paths):
    device = train[0].device
    model = core.StackedMLPs([c["seed"] for c in configs], device)
    generators = [torch.Generator(device="cpu").manual_seed(c["seed"] + core.SAMPLING_SEED_OFFSET) for c in configs]
    epochs = configs[0]["epochs"]
    results = [{"config": c, "status": "incomplete", "history": []} for c in configs]

    for epoch in range(epochs + 1):
        rates = [c["alpha0"] * (c["gamma"] ** max(0, epoch - 1)) for c in configs]
        if epoch > 0:
            core.train_stacked_epoch(
                model, *train, [c["algorithm"] for c in configs],
                generators, rates, configs[0]["batch_size"],
            )
        metrics = core.evaluate_train_stacked(model, *train, configs[0]["eval_batch_size"])
        if test is not None:
            metrics.update(core.evaluate_test_stacked(model, *test, configs[0]["eval_batch_size"]))
        vals = {k: v.detach().cpu().tolist() for k, v in metrics.items()}
        for i, res in enumerate(results):
            res["history"].append({"epoch": epoch, "learning_rate": rates[i], **{k: vals[k][i] for k in vals}})
            if epoch == epochs:
                res["status"] = "complete"
        if epoch % 10 == 0 or epoch == epochs:
            print(f"epoch={epoch}/{epochs} (models={len(configs)})", flush=True)

    for path, res in zip(paths, results):
        core.write_json(path, res)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--parallel-models", type=int, default=200)
    p.add_argument("--alpha0s", nargs="+", type=float, default=[0.01, 0.05, 0.1, 0.2])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.7, 0.95, 0.99])
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=2048)
    args = p.parse_args()

    core.configure_torch()
    device = core.choose_device(args.device)
    train, test = core.load_mnist(args.data_dir, download=args.download, device=device)

    pending = []
    for alpha0 in args.alpha0s:
        for gamma in args.gammas:
            for seed in args.seeds:
                for alg in ("rr", "sgd"):
                    path = args.output / "runs" / f"{alg}_a{alpha0!r}_g{gamma!r}_s{seed}.json"
                    if path.exists():
                        continue
                    cfg = {
                        "algorithm": alg, "alpha0": alpha0, "gamma": gamma, "seed": seed,
                        "epochs": args.epochs, "batch_size": args.batch_size,
                        "eval_batch_size": args.eval_batch_size,
                    }
                    pending.append((cfg, path))

    for start in range(0, len(pending), args.parallel_models):
        chunk = pending[start:start + args.parallel_models]
        run_group([c for c, _ in chunk], train, test, [p for _, p in chunk])


if __name__ == "__main__":
    main()
