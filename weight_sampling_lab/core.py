"""Toy simulation of weight-space sampling (arXiv:2612.27227).

The paper perturbs model weights with isotropic Gaussian noise and always
takes the top-1 prediction; the frequency with which each token wins (the
top-1 distribution) closely matches softmax sampling at some temperature,
larger perturbations match higher temperatures, and perturbing only the
normalization layers (<0.01% of parameters) recovers most of the variation.

This lab isolates the mechanism in a linear head, where it is exact:

    logits z = W h + b,   W (V x d), h (d,)

  * Perturbing W isotropically, dW ~ N(0, sigma^2 I), gives logit noise
    dz = dW h with iid components N(0, sigma^2 ||h||^2).  So weight-space
    sampling on a linear head is a *Gaussian race*: argmax_i (z_i + s g_i),
    s = sigma ||h||, g iid standard normal.  Softmax sampling at
    temperature T is a *Gumbel race*: argmax_i (z_i + T u_i), u iid Gumbel.
    The whole single-token question is Gaussian-vs-Gumbel noise shape.
  * Perturbing only a norm-layer scale gamma (d parameters) gives
    dz = W (dgamma * h), i.e. correlated logit noise with covariance
    sigma^2 W diag(h^2) W^T -- tokens with similar rows move together.
  * Perturbing the bias only is again iid noise (V parameters).
  * Relative perturbation (noise proportional to |W|) makes the logit-noise
    variance token-dependent: Var(dz_i) = sigma^2 sum_j W_ij^2 h_j^2, so
    high-row-norm tokens get more variance and win more often than their
    logits alone would predict ("variance-seeking" bias).
  * Across a sequence, drawing the perturbed model ONCE and reusing it
    keeps the same marginal at every step (for fixed contexts) but makes
    choices correlated/coherent; redrawing per token or sampling tokens
    independently does not.  That joint-distribution difference is where
    weight-space sampling is not just a temperature knob.

Everything is numpy Monte Carlo with fixed seeds; no real model is used and
no benchmark numbers from the paper are reproduced.
"""

from __future__ import annotations

from math import erf, sqrt

import numpy as np

EPS = 1e-15


# ------------------------------------------------------------------ basics
def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float)
    a = z / T
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def kl(p, q):
    """KL(p || q) along the last axis."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return np.sum(p * np.log(np.maximum(p, EPS) / np.maximum(q, EPS)), axis=-1)


def entropy(p):
    p = np.asarray(p, dtype=float)
    return -np.sum(p * np.log(np.maximum(p, EPS)), axis=-1)


def tv(p, q):
    return 0.5 * np.sum(np.abs(np.asarray(p) - np.asarray(q)), axis=-1)


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def pairwise_win_prob(gap, s):
    """P(token trailing by `gap` beats the leader) in a 2-token Gaussian
    race with per-token noise std s: Phi(-gap / (s sqrt(2)))."""
    return norm_cdf(-gap / (s * sqrt(2.0)))


def pairwise_win_prob_softmax(gap, T):
    """Same for softmax sampling at temperature T: logistic(-gap / T)."""
    return 1.0 / (1.0 + np.exp(gap / T))


# ------------------------------------------------------------- top-1 dists
def _counts_from_idx(idx, n_ctx, vocab):
    flat = (np.arange(n_ctx)[None, :] * vocab + idx).ravel()
    return np.bincount(flat, minlength=n_ctx * vocab).reshape(n_ctx, vocab)


def top1_dist_iid(z, s, n_samples, rng, chunk=4000):
    """Top-1 distribution of argmax(z + s g), g iid standard normal.

    z: (C, V) contexts x vocab.  s: scalar or (C,) per-context noise std.
    Returns (C, V) empirical frequencies.
    """
    z = np.asarray(z, dtype=float)
    C, V = z.shape
    s_arr = np.broadcast_to(np.asarray(s, dtype=float), (C,))
    counts = np.zeros((C, V))
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        noise = rng.standard_normal((m, C, V)) * s_arr[None, :, None]
        idx = np.argmax(z[None] + noise, axis=-1)
        counts += _counts_from_idx(idx, C, V)
        done += m
    return counts / n_samples


def top1_dist_factor(z, A, n_samples, rng, chunk=2000):
    """Top-1 distribution with correlated logit noise dz = eps @ A.T.

    z: (C, V); A: (C, V, k) factor so Cov(dz) = A A^T per context.
    """
    z = np.asarray(z, dtype=float)
    C, V = z.shape
    k = A.shape[-1]
    counts = np.zeros((C, V))
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        eps = rng.standard_normal((m, C, k))
        noise = np.einsum("mck,cvk->mcv", eps, A)
        idx = np.argmax(z[None] + noise, axis=-1)
        counts += _counts_from_idx(idx, C, V)
        done += m
    return counts / n_samples


def top1_dist_scales(z, scales, n_samples, rng, chunk=4000):
    """Top-1 distribution with per-token noise std `scales` (C, V) or (V,)."""
    z = np.asarray(z, dtype=float)
    C, V = z.shape
    sc = np.broadcast_to(np.asarray(scales, dtype=float), (C, V))
    counts = np.zeros((C, V))
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        noise = rng.standard_normal((m, C, V)) * sc[None]
        idx = np.argmax(z[None] + noise, axis=-1)
        counts += _counts_from_idx(idx, C, V)
        done += m
    return counts / n_samples


def match_temperature(z, p, lo=0.01, hi=50.0, n_grid=240):
    """Temperature minimising mean KL(p || softmax(z/T)) over contexts.

    Coarse log grid + one local refinement.  Returns (T, mean_KL).
    """
    # KL(p || softmax(z/T)) = -H(p) - E_p[z]/T + logsumexp(z/T); the first
    # term is constant in T, so scan the rest vectorised over the grid.
    z = np.asarray(z, dtype=float)
    ez = float(np.mean(np.sum(p * z, axis=-1)))
    hp = float(entropy(p).mean())

    def scan(a, b, n):
        Ts = np.exp(np.linspace(np.log(a), np.log(b), n))
        a_scaled = z[None] / Ts[:, None, None]
        a_scaled = a_scaled - a_scaled.max(axis=-1, keepdims=True)
        lse = (np.log(np.exp(a_scaled).sum(axis=-1))
               + (z / Ts[:, None, None]).max(axis=-1))
        vals = -hp - ez / Ts + lse.mean(axis=1)
        i = int(np.argmin(vals))
        return Ts, vals, i

    Ts, vals, i = scan(lo, hi, n_grid)
    a = Ts[max(i - 1, 0)]
    b = Ts[min(i + 1, n_grid - 1)]
    Ts2, vals2, j = scan(a, b, 60)
    return float(Ts2[j]), float(vals2[j])


def match_sigma_for_entropy(z, target_entropy, n_samples, rng,
                            sigmas=None):
    """Pick the iid noise std whose top-1 entropy is closest to target.

    Used to compare perturbation sites at matched diversity rather than
    matched raw sigma (sites have very different logit-noise scales).
    Returns (sigma, p_top1, entropy).
    """
    if sigmas is None:
        sigmas = np.exp(np.linspace(np.log(0.02), np.log(8.0), 25))
    best = None
    for s in sigmas:
        p = top1_dist_iid(z, s, n_samples, rng)
        h = float(entropy(p).mean())
        if best is None or abs(h - target_entropy) < abs(best[2] - target_entropy):
            best = (float(s), p, h)
    return best


# ---------------------------------------------------------------- contexts
def make_head(rng, vocab=64, dim=32, n_ctx=32, logit_scale=1.0,
              n_clusters=0, cluster_spread=0.3, row_norm_spread=0.0):
    """Random linear head + contexts.

    W rows optionally clustered (tokens in a cluster have similar rows,
    like near-synonyms) and optionally given lognormal row norms.
    Contexts h are standard normal scaled so that logit std across the
    vocab is about `logit_scale`.  Returns dict(W, H, z, cluster).
    """
    if n_clusters:
        centers = rng.standard_normal((n_clusters, dim))
        cluster = rng.integers(0, n_clusters, vocab)
        W = centers[cluster] + cluster_spread * rng.standard_normal((vocab, dim))
    else:
        cluster = np.zeros(vocab, dtype=int)
        W = rng.standard_normal((vocab, dim))
    if row_norm_spread:
        W = W * np.exp(row_norm_spread * rng.standard_normal(vocab))[:, None]
    H = rng.standard_normal((n_ctx, dim))
    z = H @ W.T
    z = z * (logit_scale / z.std())
    # fold the rescale into H so z == H @ W.T still holds exactly
    H = H * (logit_scale / (H @ W.T).std())
    z = H @ W.T
    return dict(W=W, H=H, z=z, cluster=cluster)


def norm_layer_factor(W, H, sigma):
    """Factor A (C, V, d) for norm-scale perturbation: dz = W (dgamma*h),
    dgamma ~ N(0, sigma^2 I_d)  =>  A[c] = sigma * W * H[c] (columns)."""
    return sigma * W[None, :, :] * H[:, None, :]


def relative_scales(W, H, sigma):
    """Per-token logit-noise std for relative perturbation dW ~ sigma*|W|:
    Var(dz_i) = sigma^2 sum_j W_ij^2 h_j^2."""
    return sigma * np.sqrt((H ** 2) @ (W ** 2).T)


# ---------------------------------------------------------------- sequences
def sequence_choices(z_steps, s, n_seq, rng, mode, rho=0.7):
    """Choices over a sequence of steps with fixed per-step logits.

    z_steps: (L, V) logits at each step (same for every sequence).
    mode:
      "fixed_model"  one perturbed model per sequence.  With a linear head
                     dz_t = dW h_t, so logit noise across steps correlates
                     like the hidden states do: dz_t = s*(sqrt(rho)*common
                     + sqrt(1-rho)*fresh_t), rho ~ cos(h_t, h_t').  rho=1
                     is the same h every step; rho=0 degenerates to redraw.
      "redraw"       fresh weight perturbation every step.
      "token"        softmax sampling at the temperature matched to s is
                     the caller's job; here s is interpreted as T directly.
    Returns (n_seq, L) token indices.
    """
    z_steps = np.asarray(z_steps, dtype=float)
    L, V = z_steps.shape
    if mode == "fixed_model":
        common = rng.standard_normal((n_seq, 1, V))
        fresh = rng.standard_normal((n_seq, L, V))
        dz = s * (np.sqrt(rho) * common + np.sqrt(1.0 - rho) * fresh)
        return np.argmax(z_steps[None] + dz, axis=-1)
    if mode == "redraw":
        dz = s * rng.standard_normal((n_seq, L, V))
        return np.argmax(z_steps[None] + dz, axis=-1)
    if mode == "token":
        p = softmax(z_steps, T=s)
        u = rng.random((n_seq, L, 1))
        return np.argmax(np.cumsum(p, axis=-1)[None] >= u, axis=-1)
    raise ValueError(f"unknown mode {mode!r}")


def majority_vote_accuracy(p_correct_per_model, k, rng, n_problems=4000):
    """Self-consistency toy: each problem has a base success probability;
    a perturbed model shifts it (logit-normal), token sampling does not.

    p_correct_per_model: (n_problems, n_models) success prob of each
    perturbed model on each problem.  For each problem we draw k samples
    either all from ONE perturbed model (fixed) or each from a fresh model
    (redraw == token sampling in this toy, since only the marginal matters)
    and take a majority vote (ties count as half).  Returns dict with both
    accuracies and pass@k for both.
    """
    P = np.asarray(p_correct_per_model, dtype=float)
    n_prob, n_models = P.shape
    # fixed: one model per (problem, replicate); use one replicate per problem
    model_idx = rng.integers(0, n_models, n_prob)
    p_fixed = P[np.arange(n_prob), model_idx]
    draws_fixed = rng.random((n_prob, k)) < p_fixed[:, None]
    # redraw: fresh model per draw
    idx = rng.integers(0, n_models, (n_prob, k))
    p_redraw = P[np.arange(n_prob)[:, None], idx]
    draws_redraw = rng.random((n_prob, k)) < p_redraw

    def maj(d):
        frac = d.mean(axis=1)
        return float(np.mean((frac > 0.5) + 0.5 * (frac == 0.5)))

    return dict(
        maj_fixed=maj(draws_fixed),
        maj_redraw=maj(draws_redraw),
        pass_fixed=float(np.mean(draws_fixed.any(axis=1))),
        pass_redraw=float(np.mean(draws_redraw.any(axis=1))),
        mean_p=float(P.mean()),
    )
