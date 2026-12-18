"""Independent identities for the analytical, stochastic and learned policies."""
import csv
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from benchmarks import continuous, cost, grid, switching
from certify import lower_bound, upper_bound
from train import N, RHO, SEEDS, chain, evaluate, fractions, restore, schedule


class ExecutionTests(unittest.TestCase):
    def test_twap(self):
        for p in (1.5, 2):
            self.assertEqual(continuous(p, 0)[0], 1.)
            for n in [1, 8, 32]:
                value, x, _ = grid(p, 0, n)
                assert_allclose(x, np.linspace(1, 0, n + 1))
                self.assertAlmostEqual(value, 1.)

    def test_power_integral(self):
        # Reintegrate the primal instead of evaluating its conjugate.
        for p in (1.5, 2):
            for z in (.25, 4., 16.):
                target, e = continuous(p, z)
                def speed(x):
                    return ((e + z*x*x)/(p - 1))**(1/p)
                horizon = quad(lambda x: 1 / speed(x), 0, 1)[0]
                total = quad(lambda x: (speed(x)**p + z*x*x) / speed(x), 0, 1)[0]
                self.assertAlmostEqual(horizon, 1., places=9)
                self.assertAlmostEqual(total, target, places=9)

    def test_quadratic_grid(self):
        # Difference equation for integrated (not endpoint) inventory risk.
        for n in (8, 32, 128):
            z = 4 / n**2
            angle = np.arccosh((1 + z/3) / (1 - z/6))
            exact = np.sinh(angle*np.arange(n, -1, -1)) / np.sinh(angle*n)
            value, nodes, error = grid(2, 4, n)
            assert_allclose(nodes, exact, atol=1e-11)
            self.assertLess(error, 2e-11)
            self.assertAlmostEqual(value, cost(exact, 2, 4), places=11)

    def test_mesh_rate(self):
        for p in (1.5, 2):
            losses = [grid(p, 4, n)[0] - continuous(p, 4)[0] for n in (16, 32, 64)]
            assert_allclose(np.array(losses[:-1]) / losses[1:], 4, rtol=.005)

    def test_switching_without_jumps(self):
        assert_allclose(switching(0., RHO), [continuous(2, z)[0] for z in RHO])
        assert_allclose(evaluate(0.)[0], [grid(2, z, N)[0] for z in RHO])

    def test_chain_conditionals(self):
        for speed in (.1, 1., 8., 16.):
            P, K = chain(speed)
            assert_allclose(P.sum(axis=1), 1)
            assert_allclose(K.mean(axis=0), RHO.mean() / (3*N))
            # Independent analytic integral for constant inventory.
            integral = RHO.mean()/N + (RHO-RHO.mean())*(-np.expm1(-2*speed/N))/(2*speed)
            assert_allclose(K.sum(axis=1), integral, atol=1e-13)

    def test_enumerate_regime_paths(self):
        n = 6
        P, K = chain(3., n)
        retained = evaluate(1., n=n)[1]
        total = 0.
        for states in itertools.product(range(2), repeat=n):
            probability = .5
            x, bill = 1., 0.
            for j, i in enumerate(states):
                y = retained[j, i] * x
                bill += n*(x-y)**2 + K[i] @ [x*x, x*y, y*y]
                if j < n-1:
                    probability *= P[i, states[j+1]]
                x = y
            total += probability * bill
        self.assertAlmostEqual(total, evaluate(3., retained, n)[0].mean(), places=12)

    @torch.no_grad()
    def test_weights_and_exports(self):
        with (ROOT / "results/schedules.csv").open() as f:
            saved = list(csv.reader(f))[1:]
        self.assertEqual(len(saved), 6)
        for name, p in (("lq", 2), ("power", 1.5)):
            for seed in SEEDS:
                risks = torch.tensor([0., 1., 4., 9., 16.])
                j, x = schedule(restore(name, seed), p, risks)
                self.assertTrue(torch.all(x[:, -1] == 0))
                self.assertTrue(torch.all(x.diff() <= 0))
                assert_allclose(x[0], np.linspace(1, 0, N+1), atol=1e-13)
                record = next(r for r in saved if r[:2] == [name, str(seed)])
                assert_allclose(x[2], np.array(record[2:], dtype=float)/1e12, atol=1e-12, rtol=0)
                self.assertAlmostEqual(float(j[2]), cost(x[2].numpy(), p, 4), places=12)
        for name in ("nominal", "mixture"):
            for seed in SEEDS:
                k = fractions(restore(name, seed))
                self.assertTrue(torch.all((0 <= k) & (k <= 1)))
                self.assertTrue(torch.all(k[-1] == 0))

    def test_six_certificates(self):
        with (ROOT / "results/schedules.csv").open() as f:
            saved = list(csv.reader(f))[1:]
        for model, ceiling in [("lq", 159), ("power", 398)]:
            lo = lower_bound(model)
            for name, seed, *x in saved:
                if name == model:
                    hi = upper_bound(list(map(int, x)), name)
                    self.assertGreaterEqual(hi, lo)
                    self.assertLess((hi-lo)*10**6, ceiling*lo)


if __name__ == "__main__":
    unittest.main()
