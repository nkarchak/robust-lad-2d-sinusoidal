"""Unit tests for 2D sinusoidal LSE, LAD, and RQE estimators."""

import unittest
import numpy as np

from src.estimators import fit_single_component, generate_2d_sinusoid


class TestSinusoidalEstimators(unittest.TestCase):
    def test_noiseless_exact_recovery(self):
        true_A, true_B = 2.5, -1.75
        true_lam, true_mu = 0.85, 1.32
        y = generate_2d_sinusoid(20, 20, [(true_A, true_B)], [(true_lam, true_mu)])

        for method in ("lse", "lad"):
            est = fit_single_component(y, method=method, init_freq=(0.82, 1.30))
            self.assertAlmostEqual(est["lambda"], true_lam, places=3)
            self.assertAlmostEqual(est["mu"], true_mu, places=3)
            self.assertAlmostEqual(est["A"], true_A, places=2)
            self.assertAlmostEqual(est["B"], true_B, places=2)

    def test_lad_beats_lse_under_heavy_outliers(self):
        rng = np.random.default_rng(7)
        true_A, true_B = 3.0, 2.0
        true_lam, true_mu = 0.70, 1.15
        noise = rng.standard_normal((20, 20)) * 0.25
        # Inject 6% extreme heavy-tailed impulse spikes
        mask = rng.random((20, 20)) < 0.06
        noise[mask] += rng.choice([-45.0, 45.0], size=int(mask.sum()))
        y = generate_2d_sinusoid(20, 20, [(true_A, true_B)], [(true_lam, true_mu)], noise)

        est_lse = fit_single_component(y, method="lse", init_freq=(0.72, 1.13))
        est_lad = fit_single_component(y, method="lad", init_freq=(0.72, 1.13))

        err_lse = np.hypot(est_lse["A"] - true_A, est_lse["B"] - true_B)
        err_lad = np.hypot(est_lad["A"] - true_A, est_lad["B"] - true_B)
        self.assertLess(err_lad, err_lse)


if __name__ == "__main__":
    unittest.main()
