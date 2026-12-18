import unittest

import numpy as np

from weight_sampling_lab.core import (entropy, kl, majority_vote_accuracy,
                                      make_head, match_temperature,
                                      norm_layer_factor, pairwise_win_prob,
                                      pairwise_win_prob_softmax,
                                      relative_scales, sequence_choices,
                                      softmax, top1_dist_factor,
                                      top1_dist_iid, top1_dist_scales, tv)


class TestBasics(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        rng = np.random.default_rng(0)
        p = softmax(rng.standard_normal((5, 9)), T=0.7)
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)

    def test_kl_self_is_zero_and_nonnegative(self):
        rng = np.random.default_rng(0)
        p = softmax(rng.standard_normal((4, 8)))
        q = softmax(rng.standard_normal((4, 8)))
        np.testing.assert_allclose(kl(p, p), 0.0, atol=1e-12)
        self.assertTrue(np.all(kl(p, q) > 0))

    def test_entropy_bounds(self):
        p = np.full((3, 16), 1 / 16)
        np.testing.assert_allclose(entropy(p), np.log(16), atol=1e-12)

    def test_pairwise_gap_zero_is_half(self):
        self.assertAlmostEqual(pairwise_win_prob(0.0, 1.0), 0.5)
        self.assertAlmostEqual(pairwise_win_prob_softmax(0.0, 0.7), 0.5)

    def test_pairwise_matches_monte_carlo(self):
        rng = np.random.default_rng(1)
        z = np.array([[0.0, -1.5]])
        p = top1_dist_iid(z, 1.0, 60000, rng)
        self.assertAlmostEqual(p[0, 1], pairwise_win_prob(1.5, 1.0), delta=0.01)

    def test_gaussian_tail_thinner_than_softmax_far_gap(self):
        # at the roughly matched T=0.55*s, far-behind tokens win less often
        # under Gaussian noise than under softmax, near tokens win more
        self.assertLess(pairwise_win_prob(6.0, 1.0),
                        pairwise_win_prob_softmax(6.0, 0.55))
        self.assertGreater(pairwise_win_prob(1.0, 1.0),
                           pairwise_win_prob_softmax(1.0, 0.55))


class TestTop1Dist(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.head = make_head(self.rng, vocab=32, dim=16, n_ctx=8,
                              logit_scale=1.5)
        self.z = self.head["z"]

    def test_head_logits_consistent(self):
        np.testing.assert_allclose(self.z, self.head["H"] @ self.head["W"].T)

    def test_small_sigma_recovers_greedy(self):
        p = top1_dist_iid(self.z, 1e-6, 2000, self.rng)
        np.testing.assert_allclose(p.max(-1), 1.0, atol=1e-9)
        self.assertTrue(np.all(np.argmax(p, -1) == np.argmax(self.z, -1)))

    def test_large_sigma_near_uniform(self):
        p = top1_dist_iid(self.z, 1e4, 40000, self.rng)
        self.assertLess(tv(p, np.full_like(p, 1 / p.shape[1])).mean(), 0.05)

    def test_matched_temperature_increases_with_sigma(self):
        Ts = []
        for s in [0.25, 0.5, 1.0, 2.0]:
            p = top1_dist_iid(self.z, s, 20000, self.rng)
            Ts.append(match_temperature(self.z, p)[0])
        self.assertTrue(all(b > a for a, b in zip(Ts, Ts[1:])))

    def test_matched_kl_small_but_positive(self):
        p = top1_dist_iid(self.z, 1.0, 40000, self.rng)
        T, k = match_temperature(self.z, p)
        self.assertGreater(k, 0.002)
        self.assertLess(k, 0.1)
        # softmax at matched T puts more mass on the greedy token
        self.assertGreater(softmax(self.z, T).max(-1).mean(),
                           p.max(-1).mean())

    def test_per_context_sigma(self):
        s = np.linspace(0.05, 3.0, len(self.z))
        p = top1_dist_iid(self.z, s, 20000, self.rng)
        self.assertGreater(p[0].max(), p[-1].max())
        self.assertLess(entropy(p[0]), entropy(p[-1]))

    def test_norm_layer_factor_covariance(self):
        W, H = self.head["W"], self.head["H"]
        A = norm_layer_factor(W, H, 0.7)
        cov = A[0] @ A[0].T
        expected = 0.49 * (W * H[0]) @ (W * H[0]).T
        np.testing.assert_allclose(cov, expected, atol=1e-12)

    def test_norm_layer_correlation_same_cluster(self):
        head = make_head(self.rng, vocab=64, dim=32, n_ctx=4, logit_scale=1.5,
                         n_clusters=8, cluster_spread=0.3)
        A = norm_layer_factor(head["W"], head["H"], 1.0)[0]
        cov = A @ A.T
        d = np.sqrt(np.diag(cov))
        corr = cov / np.outer(d, d)
        cl = head["cluster"]
        iu = np.triu_indices(64, 1)
        same = (cl[:, None] == cl[None, :])[iu]
        self.assertGreater(corr[iu][same].mean(), corr[iu][~same].mean() + 0.3)

    def test_relative_scales_formula(self):
        W, H = self.head["W"], self.head["H"]
        sc = relative_scales(W, H, 0.3)
        expected = 0.3 * np.sqrt((H ** 2) @ (W ** 2).T)
        np.testing.assert_allclose(sc, expected)

    def test_variance_seeking_zero_logits(self):
        head = make_head(self.rng, vocab=64, dim=32, n_ctx=16,
                         logit_scale=1.5, row_norm_spread=0.5)
        p = top1_dist_scales(np.zeros_like(head["z"]),
                             relative_scales(head["W"], head["H"], 0.2),
                             30000, self.rng)
        rn = np.linalg.norm(head["W"], axis=1)
        topq = rn >= np.quantile(rn, 0.75)
        botq = rn <= np.quantile(rn, 0.25)
        self.assertGreater(p[:, topq].sum(-1).mean(), 0.5)
        self.assertLess(p[:, botq].sum(-1).mean(), 0.1)

    def test_factor_iid_equivalent(self):
        # factor A = s I must reproduce iid noise distribution
        C, V = self.z.shape
        A = np.stack([1.0 * np.eye(V)] * C)
        p_f = top1_dist_factor(self.z, A, 40000, self.rng)
        p_i = top1_dist_iid(self.z, 1.0, 40000, self.rng)
        self.assertLess(tv(p_f, p_i).mean(), 0.03)


class TestSequences(unittest.TestCase):
    def test_fixed_model_rho1_same_logits_same_choice(self):
        rng = np.random.default_rng(3)
        z_steps = np.tile(np.linspace(1, -1, 16), (8, 1))
        ch = sequence_choices(z_steps, 1.0, 500, rng, "fixed_model", rho=1.0)
        self.assertTrue(np.all(ch == ch[:, :1]))

    def test_fixed_model_coherence_exceeds_redraw(self):
        rng = np.random.default_rng(4)
        L, V = 16, 32
        z_steps = np.full((L, V), -2.0)
        z_steps[:, 0] = 0.3
        z_steps[:, 1] = 0.0
        fixed = sequence_choices(z_steps, 0.8, 8000, rng, "fixed_model",
                                 rho=0.9)
        redraw = sequence_choices(z_steps, 0.8, 8000, rng, "redraw")
        coh = lambda ch: np.mean((ch == 0).all(1) | (ch == 1).all(1))
        self.assertGreater(coh(fixed), coh(redraw) + 0.1)
        # marginals agree
        self.assertAlmostEqual((fixed == 0).mean(), (redraw == 0).mean(),
                               delta=0.03)

    def test_token_mode_marginal(self):
        rng = np.random.default_rng(5)
        z_steps = np.array([[1.0, 0.0, -1.0]] * 4)
        ch = sequence_choices(z_steps, 1.0, 20000, rng, "token")
        p = softmax(z_steps[:1])[0]
        for tok in range(3):
            self.assertAlmostEqual((ch == tok).mean(), p[tok], delta=0.02)

    def test_majority_fixed_model_hurts_when_quality_varies(self):
        rng = np.random.default_rng(6)
        base = rng.beta(2, 2, 4000)
        logit = np.log(base / (1 - base)) + 0.8
        P = 1 / (1 + np.exp(-(logit[:, None]
                              + 1.5 * rng.standard_normal((4000, 200)))))
        r = majority_vote_accuracy(P, 15, rng)
        self.assertLess(r["maj_fixed"], r["maj_redraw"] - 0.02)
        self.assertLess(r["pass_fixed"], r["pass_redraw"] - 0.01)

    def test_majority_no_quality_variance_no_gap(self):
        rng = np.random.default_rng(7)
        P = np.tile(np.linspace(0.3, 0.9, 4000)[:, None], (1, 50))
        r = majority_vote_accuracy(P, 15, rng)
        self.assertAlmostEqual(r["maj_fixed"], r["maj_redraw"], delta=0.03)


if __name__ == "__main__":
    unittest.main()
