"""Unit tests verifying mathematical parity of batched RR, SGD, subsets, and RR-sc."""
from __future__ import annotations

import math
import unittest

import torch

import core
import run_dataset_size as dataset_exp
import run_stopping_criterion as stopping_exp

core.configure_torch()


class ExperimentParityTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(1234)
        self.x = torch.randn(24, 784, generator=gen)
        self.y = torch.randint(10, (24,), generator=gen)

    def test_stacked_matches_serial_sgd_and_rr(self):
        configs = [(7, "rr", 0.05, 0.95), (7, "sgd", 0.05, 0.95), (11, "rr", 0.1, 0.7)]
        stack = core.StackedMLPs([s for s, *_ in configs])
        stack_gens = [torch.Generator().manual_seed(s + core.SAMPLING_SEED_OFFSET) for s, *_ in configs]

        serial_models, serial_opts, serial_gens = [], [], []
        for seed, _, lr, _ in configs:
            m = core.SimpleMLP()
            m.load_state_dict(core.initial_state(seed))
            serial_models.append(m)
            serial_opts.append(torch.optim.SGD(m.parameters(), lr=lr))
            serial_gens.append(torch.Generator().manual_seed(seed + core.SAMPLING_SEED_OFFSET))

        # Paired RR and SGD share identical initial weights.
        for k in serial_models[0].state_dict():
            self.assertTrue(torch.equal(serial_models[0].state_dict()[k], serial_models[1].state_dict()[k]))

        for epoch in range(1, 4):
            rates = [lr * (gamma ** (epoch - 1)) for _, _, lr, gamma in configs]
            core.train_stacked_epoch(stack, self.x, self.y, [alg for _, alg, *_ in configs], stack_gens, rates, batch_size=8)
            for m, opt, gen, (_, alg, *_), rate in zip(serial_models, serial_opts, serial_gens, configs, rates):
                opt.param_groups[0]["lr"] = rate
                order = core.sample_order(len(self.y), alg, gen)
                for ids in order.split(8):
                    opt.zero_grad()
                    torch.nn.functional.cross_entropy(m(self.x[ids]), self.y[ids]).backward()
                    opt.step()

            eval_out = core.evaluate_train_stacked(stack, self.x, self.y, chunk_size=10)
            for idx, m in enumerate(serial_models):
                for name, param in m.state_dict().items():
                    torch.testing.assert_close(stack.individual_state(idx)[name], param, atol=3e-6, rtol=3e-5)
                m.zero_grad()
                loss = torch.nn.functional.cross_entropy(m(self.x), self.y)
                loss.backward()
                grad_norm = torch.cat([p.grad.flatten() for p in m.parameters()]).norm().item()
                self.assertAlmostEqual(eval_out["train_loss"][idx].item(), loss.item(), delta=3e-6)
                self.assertAlmostEqual(eval_out["grad_norm"][idx].item(), grad_norm, delta=3e-6)

    def test_nested_subsets_and_indexed_training(self):
        labels = torch.arange(40) % 10
        subsets = dataset_exp.build_nested_subsets(labels, seed=3, sizes=[10, 20, 40])
        self.assertTrue(torch.isin(subsets[10], subsets[20]).all())
        self.assertTrue(torch.equal(subsets[40], torch.arange(40)))

    def test_doubling_block_schedule_and_g_accumulator(self):
        for t, expected_k in [(0, 0), (1, 1), (2, 1), (3, 2), (6, 2), (7, 3), (15, 4), (31, 5), (63, 6)]:
            s = stopping_exp.block_schedule(t, n=60000, alpha0=0.05, delta=0.05)
            self.assertEqual(s["block_index"], expected_k)
            dk = 6.0 * 0.05 / (math.pi ** 2 * (expected_k + 1) ** 2)
            ell0 = math.log(8.0 * 60000 / (6.0 * 0.05 / math.pi ** 2))
            ell_k = math.log(8.0 * 60000 * (2 ** expected_k) / dk)
            self.assertAlmostEqual(s["learning_rate"], 0.05 * ell0 / ell_k, places=15)

        stack = core.StackedMLPs([42])
        gen_stack = [torch.Generator().manual_seed(42 + core.SAMPLING_SEED_OFFSET)]
        serial = core.SimpleMLP()
        serial.load_state_dict(core.initial_state(42))
        gen_serial = torch.Generator().manual_seed(42 + core.SAMPLING_SEED_OFFSET)

        g_actual = stopping_exp.train_rr_epoch_with_accumulator(stack, self.x, self.y, gen_stack, [0.05], batch_size=8)
        g_expected = {name: torch.zeros_like(p, dtype=torch.float64) for name, p in serial.named_parameters()}
        for ids in torch.randperm(len(self.y), generator=gen_serial).split(8):
            serial.zero_grad()
            torch.nn.functional.cross_entropy(serial(self.x[ids]), self.y[ids]).backward()
            with torch.no_grad():
                for name, p in serial.named_parameters():
                    g_expected[name].add_(p.grad.double())
                    p.add_(-0.05 * p.grad)
        for name, want in g_expected.items():
            torch.testing.assert_close(g_actual[name][0], want / 3.0, atol=1e-7, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
