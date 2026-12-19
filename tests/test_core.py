import unittest

import numpy as np

from spha_lab.core import (acc, angular_distances, ari, attention_refine, auc,
                           aux_weights, baselines, contrastive_loss_grad,
                           generate, js_divergence, laplacian_filter, margins,
                           nmi, normalize, prf, run_spha, soft_assign,
                           spherical_kmeans)

HARD = dict(signal=1.2, noise=0.8, proto_corr=1.0)


class TestGeometry(unittest.TestCase):
    def test_normalize_rows(self):
        Y = normalize(np.random.default_rng(0).normal(size=(20, 8)))
        self.assertTrue(np.allclose(np.linalg.norm(Y, axis=1), 1))

    def test_angular_distance_self_and_opposite(self):
        Y = np.array([[1.0, 0.0], [-1.0, 0.0]])
        th = angular_distances(Y, np.array([[1.0, 0.0]]))
        self.assertAlmostEqual(th[0, 0], 0.0, places=3)
        self.assertAlmostEqual(th[1, 0], np.pi, places=3)

    def test_soft_assign_sums_to_one_and_sharpens(self):
        rng = np.random.default_rng(1)
        Y, C = normalize(rng.normal(size=(30, 8))), normalize(rng.normal(size=(4, 8)))
        Q = soft_assign(Y, C, Tp=0.1)
        self.assertTrue(np.allclose(Q.sum(1), 1))
        sharp = soft_assign(Y, C, Tp=0.01).max(1).mean()
        soft = soft_assign(Y, C, Tp=1.0).max(1).mean()
        self.assertGreater(sharp, soft)

    def test_margin_zero_at_midpoint(self):
        C = normalize(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]))
        mid = normalize(np.array([[1.0, 1.0]]))
        self.assertAlmostEqual(margins(mid, C)[0], 0.0, places=6)
        self.assertGreater(margins(np.array([[1.0, 0.0]]), C)[0], 0.5)

    def test_js_bounds_and_symmetry(self):
        Q1 = np.array([[1.0, 0.0], [0.5, 0.5], [0.9, 0.1]])
        Q2 = np.array([[0.0, 1.0], [0.5, 0.5], [0.1, 0.9]])
        D = js_divergence(Q1, Q2)
        self.assertAlmostEqual(D[0], 1.0, places=6)
        self.assertAlmostEqual(D[1], 0.0, places=9)
        self.assertTrue(np.allclose(D, js_divergence(Q2, Q1)))
        self.assertTrue(np.all((D >= 0) & (D <= 1)))

    def test_spherical_kmeans_recovers_clusters(self):
        rng = np.random.default_rng(2)
        C = np.eye(4, 8)
        Y = normalize(np.repeat(C, 25, axis=0) + 0.05 * rng.normal(size=(100, 8)))
        _, lab = spherical_kmeans(Y, 4, rng)
        self.assertGreater(ari(np.repeat(np.arange(4), 25), lab), 0.95)


class TestMetrics(unittest.TestCase):
    def test_perfect_scores(self):
        a = np.array([0, 0, 1, 1, 2, 2]); b = np.array([2, 2, 0, 0, 1, 1])
        self.assertAlmostEqual(ari(a, b), 1.0)
        self.assertAlmostEqual(nmi(a, b), 1.0)
        self.assertAlmostEqual(acc(a, b), 1.0)

    def test_known_ari(self):
        a = np.array([0, 0, 1, 1]); b = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(ari(a, b), -0.5)

    def test_prf_and_auc(self):
        p, r, f1 = prf([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual((p, r), (0.5, 0.5))
        self.assertAlmostEqual(auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)


class TestDataAndMechanisms(unittest.TestCase):
    def test_generate_flags_disjoint(self):
        d = generate(n=200, hard_frac=0.2, unstable_frac=0.1, seed=3)
        self.assertEqual(d["boundary"].sum(), 40)
        self.assertEqual(d["unstable"].sum(), 20)
        self.assertFalse(np.any(d["boundary"] & d["unstable"]))
        self.assertTrue(np.allclose(d["A"], d["A"].T))
        self.assertEqual(np.trace(d["A"]), 0)

    def test_filter_preserves_sqrt_degree_eigenvector(self):
        # Ahat = D^-1/2 (A+I) D^-1/2 has eigenvector sqrt(degree), eigenvalue 1
        d = generate(n=50, seed=0)
        deg = d["A"].sum(1) + 1.0
        X = np.sqrt(deg)[:, None] * np.ones((1, 3))
        self.assertTrue(np.allclose(laplacian_filter(X, d["A"], 2), X, atol=1e-9))

    def test_attention_only_changes_selected(self):
        rng = np.random.default_rng(4)
        H = normalize(rng.normal(size=(20, 8)))
        C = normalize(rng.normal(size=(4, 8)))
        sel = np.array([1, 5, 9])
        Z = attention_refine(H, C, sel, rng.random(20))
        mask = np.ones(20, bool); mask[sel] = False
        self.assertTrue(np.allclose(Z[mask], H[mask]))
        self.assertTrue(np.allclose(np.linalg.norm(Z, axis=1), 1))

    def test_attention_proto_mode_ignores_hard_context(self):
        rng = np.random.default_rng(5)
        H = normalize(rng.normal(size=(10, 8)))
        C = normalize(rng.normal(size=(3, 8)))
        eta = np.zeros(10)
        Z1 = attention_refine(H, C, np.array([0]), eta, mode="proto")
        H2 = H.copy(); H2[1:] = normalize(rng.normal(size=(9, 8)))
        Z2 = attention_refine(H2, C, np.array([0]), eta, mode="proto")
        self.assertTrue(np.allclose(Z1[0], Z2[0]))

    def test_aux_weights_confidence_and_rho_once(self):
        Q = np.array([[0.95, 0.05], [0.9, 0.1], [0.5, 0.5]])
        Q1 = np.array([[0.99, 0.01], [0.01, 0.99], [0.5, 0.5]])
        Q2 = np.array([[0.01, 0.99], [0.99, 0.01], [0.5, 0.5]])
        W, Wt, D, S = aux_weights(Q, Q1, Q2, xi=0.7, rho=0.75, delta_js=0.02)
        self.assertEqual(np.trace(W), 0)
        self.assertEqual(W[0, 2], 0)          # low-confidence node filtered
        self.assertTrue(S[0] and S[1])
        self.assertAlmostEqual(Wt[0, 1], 0.75 * W[0, 1])  # rho once, not rho^2

    def test_contrastive_gradient_finite_difference(self):
        rng = np.random.default_rng(6)
        Z1 = normalize(rng.normal(size=(12, 6)))
        Z2 = normalize(rng.normal(size=(12, 6)))
        Wt = rng.random((12, 12)) * 0.5; np.fill_diagonal(Wt, 0)
        loss, g1, g2 = contrastive_loss_grad(Z1, Z2, Wt, lam=0.5, tau=0.5)
        self.assertGreaterEqual(loss, 0)
        eps = 1e-6
        for (i, j, Z, g) in [(0, 0, Z1, g1), (3, 2, Z2, g2)]:
            Zp = Z.copy(); Zp[i, j] += eps
            Zm = Z.copy(); Zm[i, j] -= eps
            lp = contrastive_loss_grad(Zp if Z is Z1 else Z1,
                                       Zp if Z is Z2 else Z2, Wt)[0]
            lm = contrastive_loss_grad(Zm if Z is Z1 else Z1,
                                       Zm if Z is Z2 else Z2, Wt)[0]
            self.assertAlmostEqual(g[i, j], (lp - lm) / (2 * eps), places=4)


class TestRun(unittest.TestCase):
    def test_run_spha_smoke_and_set_sizes(self):
        d = generate(seed=0, **HARD)
        r = run_spha(d, seed=0, epochs=40)
        for k in ["ari", "nmi", "acc"]:
            self.assertTrue(-1 <= r[k] <= 1)
        self.assertAlmostEqual(r["frac_B"], r["frac_H"], places=9)  # |H|=|B|
        self.assertTrue(0 <= r["aux_precision"] <= 1)

    def test_deterministic_same_seed(self):
        d = generate(seed=1, **HARD)
        r1 = run_spha(d, seed=1, epochs=30)
        r2 = run_spha(d, seed=1, epochs=30)
        self.assertAlmostEqual(r1["ari"], r2["ari"], places=12)

    def test_js_detects_unstable_at_init(self):
        aucs = []
        for s in range(4):
            d = generate(seed=s, **HARD)
            aucs.append(run_spha(d, seed=s, epochs=5)["auc_js_unstable_init"])
        self.assertGreater(np.mean(aucs), 0.85)

    def test_baselines_keys(self):
        d = generate(seed=0, **HARD)
        b = baselines(d, seed=0)
        self.assertEqual(set(b), {"spherical_km", "euclidean_km",
                                  "oracle_proto", "spherical_km_raw"})


if __name__ == "__main__":
    unittest.main()
