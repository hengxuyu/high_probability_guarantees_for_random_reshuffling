#!/usr/bin/env python3
"""Horizon-free doubling-block step size and stopping criterion RR-sc (Figure 6)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

import core


def block_schedule(epoch: int, n: int = 60000, alpha0: float = 0.05, delta: float = 0.05) -> dict:
    """Zero-based epoch t in doubling blocks S_k = 2^k, T_k = 2^k - 1."""
    k = (epoch + 1).bit_length() - 1
    length = 1 << k
    delta_k = 6.0 * delta / (math.pi ** 2 * (k + 1) ** 2)
    ell0 = math.log(8.0 * n * math.pi ** 2 / (6.0 * delta))
    ell_k = ell0 + k * math.log(2.0) + 2.0 * math.log(k + 1)
    return {
        "block_index": k,
        "block_length": length,
        "block_start_epoch": length - 1,
        "delta_k": delta_k,
        "ell_0": ell0,
        "ell_k": ell_k,
        "learning_rate": alpha0 * ell0 / ell_k,
    }


def train_rr_epoch_with_accumulator(model: core.StackedMLPs, x, y, generators, learning_rates, batch_size: int = 8):
    """Run one FP32 RR epoch while accumulating pre-update batch-mean gradients in FP64."""
    orders = core.prepare_orders(len(y), ["rr"] * model.model_count, generators, x.device)
    accumulated = {
        name: torch.zeros_like(p, dtype=torch.float64)
        for name, p in zip(model.names, model.values)
    }
    rates = torch.as_tensor(learning_rates, dtype=torch.float32, device=x.device)
    model.train()
    for start in range(0, len(y), batch_size):
        ids = orders[:, start:start + batch_size]
        model.zero_grad(set_to_none=True)
        core.per_model_losses(model(x[ids]), y[ids]).mean(1).sum().backward()
        with torch.no_grad():
            for name, p in zip(model.names, model.values):
                accumulated[name].add_(p.grad.detach())
                shape = (-1,) + (1,) * (p.ndim - 1)
                p.add_(-rates.reshape(shape) * p.grad)
    num_batches = len(y) // batch_size
    return {name: val.div_(num_batches) for name, val in accumulated.items()}


def vector_norm(vectors: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([v.flatten(1).square().sum(1) for v in vectors.values()]).sum(0).sqrt()


def run_group(configs, train, paths):
    device = train[0].device
    n_samples = len(train[1])
    model = core.StackedMLPs([c["seed"] for c in configs], device)
    generators = [torch.Generator(device="cpu").manual_seed(c["seed"] + core.SAMPLING_SEED_OFFSET) for c in configs]
    epochs = configs[0]["epochs"]
    eval_bs = configs[0]["eval_batch_size"]

    start_metrics = core.evaluate_train_stacked(model, *train, eval_bs)
    results = [{"config": c, "status": "incomplete", "first_trigger": None, "history": []} for c in configs]

    for t in range(epochs):
        schedules = [block_schedule(t, n_samples, c["alpha0"], c["delta"]) for c in configs]
        start_grad = start_metrics["grad_norm"].detach().cpu().tolist()
        g_vec = train_rr_epoch_with_accumulator(
            model, *train, generators, [s["learning_rate"] for s in schedules], configs[0]["batch_size"],
        )
        g_norm = vector_norm(g_vec).detach().cpu().tolist()
        end_metrics = core.evaluate_train_stacked(model, *train, eval_bs)
        end_grad = end_metrics["grad_norm"].detach().cpu().tolist()

        for i, (cfg, res) in enumerate(zip(configs, results)):
            triggered = g_norm[i] <= cfg["threshold"]
            rec = {
                "epoch": t,
                "completed_epochs": t + 1,
                "block_index": schedules[i]["block_index"],
                "learning_rate": schedules[i]["learning_rate"],
                "g_norm": g_norm[i],
                "grad_start_norm": start_grad[i],
                "grad_end_norm": end_grad[i],
                "criterion_triggered": triggered,
            }
            if triggered and res["first_trigger"] is None:
                res["first_trigger"] = {
                    "epoch": t,
                    "completed_epochs": t + 1,
                    "g_norm": g_norm[i],
                    "grad_start_norm": start_grad[i],
                    "learning_rate": schedules[i]["learning_rate"],
                }
            res["history"].append(rec)
            if t == epochs - 1:
                res["status"] = "complete"
        start_metrics = end_metrics
        if (t + 1) % 10 == 0 or t == epochs - 1:
            print(f"completed_epochs={t + 1}/{epochs}", flush=True)

    for path, res in zip(paths, results):
        core.write_json(path, res)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--alpha0", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--threshold", type=float, default=0.001)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=2048)
    args = p.parse_args()

    core.configure_torch()
    device = core.choose_device(args.device)
    train, _ = core.load_mnist(args.data_dir, download=args.download, device=device)

    configs, paths = [], []
    for seed in args.seeds:
        path = args.output / "runs" / f"rr_a{args.alpha0:g}_s{seed}.json"
        if path.exists():
            continue
        configs.append({
            "algorithm": "rr", "seed": seed, "epochs": args.epochs,
            "alpha0": args.alpha0, "delta": args.delta, "threshold": args.threshold,
            "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
        })
        paths.append(path)

    if configs:
        run_group(configs, train, paths)


if __name__ == "__main__":
    main()
