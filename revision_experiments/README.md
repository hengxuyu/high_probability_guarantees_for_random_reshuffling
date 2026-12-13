# Extended Experiments (Figures 4–6)

Self-contained scripts for the additional Section 5 experiments:

- `core.py`: Two-hidden-layer `tanh` MLP (`784 -> 50 -> 50 -> 10`), paired CPU weight initialization, RR (without-replacement) and SGD (with-replacement) epoch updates, and exact full-dataset gradient evaluation.
- `run_dataset_size.py` / `plot_dataset_size.py`: Dataset-size scaling across stratified MNIST subsets $n \in \{15000, 30000, 45000, 60000\}$ (**Figure 4**).
- `run_step_size_sensitivity.py` / `plot_step_size_sensitivity.py`: Paired step-size sensitivity across $\alpha_0 \in \{0.01, 0.05, 0.1, 0.2\}$ and $\gamma \in \{0.7, 0.95, 0.99\}$ (**Figure 5**).
- `run_stopping_criterion.py` / `plot_stopping_criterion.py`: Doubling-block step-size schedule $\alpha_t = \alpha_0 \ell_0 / \ell_k$ and stopping diagnostics $\|g_t\|$ and $\|\nabla f(x_t)\|$ for `RR-sc` (**Figure 6**).
- `test_experiments.py`: Unit tests checking numerical parity between batched model execution and single-model `torch.optim.SGD`.

Run unit tests (CPU-only, no dataset download needed):

```sh
PYTHONPATH=revision_experiments python -m unittest discover -s revision_experiments -p 'test_*.py' -v
```

Multi-GPU execution is supported directly by passing disjoint `--seeds` ranges (e.g., `0..24`, `25..49`, `50..74`, `75..99` with `CUDA_VISIBLE_DEVICES=0..3`) writing to the same `--output` directory.
