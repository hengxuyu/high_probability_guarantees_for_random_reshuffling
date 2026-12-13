#!/usr/bin/env python3
"""Dataset-size scaling experiment on stratified MNIST subsets (Figure 4)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

import core

SUBSET_SEED_OFFSET = 2_000_003
DEFAULT_SIZES = [15000, 30000, 45000, 60000]


def build_nested_subsets(labels: torch.Tensor, seed: int, sizes: list[int]) -> dict[int, torch.Tensor]:
    """Stratified largest-remainder subsets nested across sizes and sorted to canonical order."""
    labels = labels.detach().cpu().to(torch.long)
    sizes = sorted(sizes)
    classes = sorted(labels.unique().tolist())
    populations = [torch.nonzero(labels == cls).flatten() for cls in classes]
    counts = [len(ids) for ids in populations]
    gen = torch.Generator(device="cpu").manual_seed(seed + SUBSET_SEED_OFFSET)
    permutations = [ids[torch.randperm(len(ids), generator=gen)] for ids in populations]

    result, prev_quotas = {}, [0] * len(classes)
    for n in sizes:
        quotas = [(n * c) // len(labels) for c in counts]
        remainders = [(n * c) % len(labels) for c in counts]
        priority = sorted(range(len(classes)), key=lambda k: (-remainders[k], classes[k]))
        for idx in priority[:n - sum(quotas)]:
            quotas[idx] += 1
        if any(a > b for a, b in zip(prev_quotas, quotas)):
            raise ValueError("Non-monotone class quotas")
        ids = torch.cat([perm[:q] for perm, q in zip(permutations, quotas)]).sort().values
        result[n], prev_quotas = ids, quotas
    return result


def train_indexed_epoch(model: core.StackedMLPs, x, y, subset_indices, algorithms, generators, rates, batch_size: int = 8):
    n = subset_indices.shape[1]
    if n == len(y):
        return core.train_stacked_epoch(model, x, y, algorithms, generators, rates, batch_size)
    orders = core.prepare_orders(n, algorithms, generators, x.device)
    full_orders = subset_indices.gather(1, orders)
    rates = torch.as_tensor(rates, dtype=torch.float32, device=x.device)
    model.train()
    for start in range(0, n, batch_size):
        ids = full_orders[:, start:start + batch_size]
        model.zero_grad(set_to_none=True)
        core.per_model_losses(model(x[ids]), y[ids]).mean(1).sum().backward()
        with torch.no_grad():
            for p in model.values:
                shape = (-1,) + (1,) * (p.ndim - 1)
                p.add_(-rates.reshape(shape) * p.grad)


def evaluate_indexed_train(model: core.StackedMLPs, x, y, subset_indices, chunk_size: int = 2048):
    count, n = subset_indices.shape
    if n == len(y):
        return core.evaluate_train_stacked(model, x, y, chunk_size)
    model.eval()
    model.zero_grad(set_to_none=True)
    totals = torch.zeros(count, dtype=torch.float32, device=x.device)
    correct = torch.zeros(count, dtype=torch.int64, device=x.device)
    with torch.enable_grad():
        for start in range(0, n, chunk_size):
            ids = subset_indices[:, start:start + chunk_size]
            labels, logits = y[ids], model(x[ids])
            summed = core.per_model_losses(logits, labels).sum(1)
            (summed / n).sum().backward()
            totals += summed.detach()
            correct += (logits.argmax(2) == labels).sum(1)
    squared = torch.stack([p.grad.flatten(1).square().sum(1) for p in model.values]).sum(0)
    model.zero_grad(set_to_none=True)
    return {
        "train_loss": totals / n,
        "grad_norm": squared.sqrt(),
        "train_accuracy": correct.to(torch.float32) / n,
    }


def run_size_group(configs, train, test, subset_indices, paths):
    device = train[0].device
    model = core.StackedMLPs([c["seed"] for c in configs], device)
    generators = [torch.Generator(device="cpu").manual_seed(c["seed"] + core.SAMPLING_SEED_OFFSET) for c in configs]
    epochs = configs[0]["epochs"]
    results = [{"config": c, "status": "incomplete", "history": []} for c in configs]

    for epoch in range(epochs + 1):
        rates = [c["alpha0"] * (c["gamma"] ** max(0, epoch - 1)) for c in configs]
        if epoch > 0:
            train_indexed_epoch(
                model, *train, subset_indices,
                [c["algorithm"] for c in configs], generators, rates, configs[0]["batch_size"],
            )
        metrics = evaluate_indexed_train(model, *train, subset_indices, configs[0]["eval_batch_size"])
        if test is not None:
            metrics.update(core.evaluate_test_stacked(model, *test, configs[0]["eval_batch_size"]))
        vals = {k: v.detach().cpu().tolist() for k, v in metrics.items()}
        for i, res in enumerate(results):
            res["history"].append({"epoch": epoch, "learning_rate": rates[i], **{k: vals[k][i] for k in vals}})
            if epoch == epochs:
                res["status"] = "complete"
        if epoch % 10 == 0 or epoch == epochs:
            print(f"n={configs[0]['n_train']} epoch={epoch}/{epochs}", flush=True)

    for path, res in zip(paths, results):
        core.write_json(path, res)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--n-trains", type=int, nargs="+", default=list(DEFAULT_SIZES))
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--alpha0", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=2048)
    args = p.parse_args()

    core.configure_torch()
    device = core.choose_device(args.device)
    train, test = core.load_mnist(args.data_dir, download=args.download, device=device)

    subsets_by_seed = {
        seed: build_nested_subsets(train[1], seed, args.n_trains)
        for seed in args.seeds
    }
    for n in args.n_trains:
        configs, paths, subsets = [], [], []
        for seed in args.seeds:
            for alg in ("rr", "sgd"):
                path = args.output / "runs" / f"{alg}_n{n}_s{seed}.json"
                if path.exists():
                    continue
                configs.append({
                    "algorithm": alg, "n_train": n, "seed": seed, "epochs": args.epochs,
                    "alpha0": args.alpha0, "gamma": args.gamma,
                    "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
                })
                paths.append(path)
                subsets.append(subsets_by_seed[seed][n])
        if configs:
            run_size_group(configs, train, test, torch.stack(subsets).to(device), paths)


if __name__ == "__main__":
    main()
