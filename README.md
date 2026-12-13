# High Probability Guarantees for Random Reshuffling

This repository contains the code used to reproduce the numerical experiments and figures in the paper **High Probability Guarantees for Random Reshuffling** ([arXiv:2311.11841](https://arxiv.org/pdf/2311.11841)).

## Dependencies

```sh
pip install -r revision_experiments/requirements.txt
```

## Figures 1–3 (Baseline Experiments)

1. **Empirical Lipschitz gradient estimates along the RR trajectory (Figure 1)**:
   ```sh
   python verify_rr_conditions.py
   python plot_lipschitz_estimate.py estimate_lipschitz_parameter
   ```

2. **Comparison between RR and SGD (Figures 2–3)**:
   ```sh
   cd rr_vs_sgd
   ./run.sh
   cd ..
   python plot_rr_vs_sgd.py rr_vs_sgd
   ```

## Figures 4–6 (Extended Experiments)

Scripts for Figures 4–6 are in [`revision_experiments/`](revision_experiments/README.md).

1. **Dataset-size scaling on stratified MNIST subsets (Figure 4)**:
   ```sh
   python revision_experiments/run_dataset_size.py \
     --data-dir data --download \
     --n-trains 15000 30000 45000 60000 \
     --epochs 100 --alpha0 0.05 --gamma 0.95 --batch-size 8 \
     --seeds $(seq 0 99) \
     --output results/dataset_size

   python revision_experiments/plot_dataset_size.py \
     --results results/dataset_size \
     --output results/dataset_size/figures
   ```

2. **Step-size sensitivity across $(\alpha_0, \gamma)$ (Figure 5)**:
   ```sh
   python revision_experiments/run_step_size_sensitivity.py \
     --data-dir data --download \
     --alpha0s 0.01 0.05 0.1 0.2 --gammas 0.7 0.95 0.99 \
     --epochs 100 --batch-size 8 \
     --seeds $(seq 0 99) \
     --output results/sensitivity

   python revision_experiments/plot_step_size_sensitivity.py \
     --results results/sensitivity \
     --output results/sensitivity/figures
   ```

3. **Blockwise step sizes and stopping behavior of `RR-sc` (Figure 6)**:
   ```sh
   python revision_experiments/run_stopping_criterion.py \
     --data-dir data --download \
     --epochs 100 --alpha0 0.05 --delta 0.05 --threshold 0.001 --batch-size 8 \
     --seeds $(seq 100 199) \
     --output results/stopping

   python revision_experiments/plot_stopping_criterion.py \
     --results results/stopping \
     --output results/stopping/figures
   ```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
