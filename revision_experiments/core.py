"""Shared MLP model, without/with-replacement samplers, and exact full-gradient evaluation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch import nn

SAMPLING_SEED_OFFSET = 1_000_003


class SimpleMLP(nn.Module):
    """Two-hidden-layer tanh MLP (784 -> 50 -> 50 -> 10) on MNIST."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 50)
        self.fc2 = nn.Linear(50, 50)
        self.fc3 = nn.Linear(50, 10)

    def forward(self, x):
        x = x.reshape(x.shape[0], 784)
        return self.fc3(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


class StackedMLPs(nn.Module):
    """Batched independent SimpleMLP instances along axis 0 (no cross-model coupling)."""

    def __init__(self, seeds, device="cpu"):
        super().__init__()
        states = [initial_state(seed) for seed in seeds]
        self.names = list(states[0])
        self.values = nn.ParameterList([
            nn.Parameter(torch.stack([s[name] for s in states]).to(device=device, dtype=torch.float32))
            for name in self.names
        ])

    @property
    def model_count(self):
        return self.values[0].shape[0]

    def forward(self, x):
        params = dict(zip(self.names, self.values))
        for layer in ("fc1", "fc2", "fc3"):
            x = torch.bmm(x, params[layer + ".weight"].transpose(1, 2))
            x = x + params[layer + ".bias"][:, None, :]
            if layer != "fc3":
                x = torch.tanh(x)
        return x

    def individual_state(self, index):
        return {name: val[index].detach().clone() for name, val in zip(self.names, self.values)}


def initial_state(seed: int):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return {k: v.detach().clone() for k, v in SimpleMLP().state_dict().items()}


def sample_order(n: int, algorithm: str, generator: torch.Generator):
    if algorithm == "rr":
        return torch.randperm(n, generator=generator)
    if algorithm == "sgd":
        return torch.randint(n, (n,), generator=generator)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def prepare_orders(n: int, algorithms, generators, device):
    return torch.stack([
        sample_order(n, alg, gen) for alg, gen in zip(algorithms, generators)
    ]).to(device)


def per_model_losses(logits, labels):
    models, samples, classes = logits.shape
    return nn.functional.cross_entropy(
        logits.reshape(models * samples, classes),
        labels.reshape(-1),
        reduction="none",
    ).reshape(models, samples)


def train_stacked_epoch(model: StackedMLPs, x, y, algorithms, generators, learning_rates, batch_size: int = 8):
    model.train()
    orders = prepare_orders(len(y), algorithms, generators, x.device)
    rates = torch.as_tensor(learning_rates, dtype=torch.float32, device=x.device)
    for start in range(0, len(y), batch_size):
        ids = orders[:, start:start + batch_size]
        model.zero_grad(set_to_none=True)
        # Mean over minibatch samples, sum over independent models (derivative 1 per model).
        per_model_losses(model(x[ids]), y[ids]).mean(1).sum().backward()
        with torch.no_grad():
            for p in model.values:
                shape = (-1,) + (1,) * (p.ndim - 1)
                p.add_(-rates.reshape(shape) * p.grad)


def evaluate_train_stacked(model: StackedMLPs, x, y, chunk_size: int = 2048):
    model.eval()
    model.zero_grad(set_to_none=True)
    count, n = model.model_count, len(y)
    totals = torch.zeros(count, dtype=torch.float32, device=x.device)
    correct = torch.zeros(count, dtype=torch.int64, device=x.device)
    with torch.enable_grad():
        for start in range(0, n, chunk_size):
            bx, by = x[start:start + chunk_size], y[start:start + chunk_size]
            labels = by.unsqueeze(0).expand(count, -1)
            logits = model(bx.unsqueeze(0).expand(count, -1, -1))
            summed = per_model_losses(logits, labels).sum(1)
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


@torch.no_grad()
def evaluate_test_stacked(model: StackedMLPs, x, y, chunk_size: int = 2048):
    model.eval()
    count, n = model.model_count, len(y)
    totals = torch.zeros(count, dtype=torch.float32, device=x.device)
    correct = torch.zeros(count, dtype=torch.int64, device=x.device)
    for start in range(0, n, chunk_size):
        bx, by = x[start:start + chunk_size], y[start:start + chunk_size]
        labels = by.unsqueeze(0).expand(count, -1)
        logits = model(bx.unsqueeze(0).expand(count, -1, -1))
        totals += per_model_losses(logits, labels).sum(1)
        correct += (logits.argmax(2) == labels).sum(1)
    return {
        "test_loss": totals / n,
        "test_accuracy": correct.to(torch.float32) / n,
    }


def configure_torch(threads: int = 1):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_mnist(data_dir: Path, download: bool = True, device: torch.device | str = "cpu"):
    from torchvision.datasets import MNIST

    def _tensors(train: bool):
        ds = MNIST(str(data_dir), train=train, download=download)
        n = len(ds)
        return (
            ds.data.reshape(n, 784).float().div_(255.0).to(device),
            ds.targets.clone().to(device),
        )

    return _tensors(True), _tensors(False)


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
