"""Benchmarks for weight-sampling-lab.  Run: python3 benchmarks/bench_weight_sampling.py

Default regime unless stated: linear head V=64 tokens, d=32, 24 contexts,
logit std across vocab 1.5, 20000 perturbed models per estimate.  s is the
per-token logit-noise std (s = sigma * ||h|| for isotropic weight noise).
T_match minimises mean KL(top1_dist || softmax(z/T)).
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weight_sampling_lab.core import (entropy, kl, majority_vote_accuracy,
                                      make_head, match_sigma_for_entropy,
                                      match_temperature, norm_layer_factor,
                                      pairwise_win_prob,
                                      pairwise_win_prob_softmax,
                                      relative_scales, sequence_choices,
                                      softmax, top1_dist_factor,
                                      top1_dist_iid, top1_dist_scales, tv)

N = 20000


def base_head(rng, **kw):
    kw.setdefault("vocab", 64)
    kw.setdefault("dim", 32)
    kw.setdefault("n_ctx", 24)
    kw.setdefault("logit_scale", 1.5)
    return make_head(rng, **kw)


def table1_sigma():
    print("\n== 1. Quét s: temperature khớp nhất theo sigma nhiễu ==")
    rng = np.random.default_rng(1)
    z = base_head(rng)["z"]
    for s in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
        p = top1_dist_iid(z, s, N, rng)
        T, k = match_temperature(z, p)
        q = softmax(z, T)
        print(f"s={s:4.2f} T_match={T:.3f} T/s={T/s:.3f} KL={k:.4f} "
              f"TV={tv(p, q).mean():.4f} entropy={entropy(p).mean():.3f} "
              f"p_top={p.max(-1).mean():.3f} q_top={q.max(-1).mean():.3f}")


def table2_shape():
    print("\n== 2. Hình dạng Gaussian race vs Gumbel (softmax): cặp 2 token, s=1, T=0,55 ==")
    for gap in [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]:
        print(f"gap={gap:3.1f} P(kẻ thua thắng) Gaussian="
              f"{pairwise_win_prob(gap, 1.0):.5f} softmax="
              f"{pairwise_win_prob_softmax(gap, 0.55):.5f}")
    rng = np.random.default_rng(2)
    z = base_head(rng)["z"]
    p = top1_dist_iid(z, 1.0, N, rng)
    T, _ = match_temperature(z, p)
    q = softmax(z, T)
    order = np.argsort(-z, axis=-1)
    ps = np.take_along_axis(p, order, axis=-1)
    qs = np.take_along_axis(q, order, axis=-1)
    for name, sl in [("hạng 1", slice(0, 1)), ("hạng 2-5", slice(1, 5)),
                     ("hạng 6-20", slice(5, 20)), ("hạng 21-64", slice(20, 64))]:
        print(f"khối lượng {name}: weight={ps[:, sl].sum(-1).mean():.4f} "
              f"softmax(T={T:.3f})={qs[:, sl].sum(-1).mean():.4f}")


def table3_vocab():
    print("\n== 3. Cỡ vocab V (s=1, logit std 1,5) ==")
    rng = np.random.default_rng(3)
    for V in [8, 32, 128, 512, 2048]:
        z = make_head(rng, vocab=V, dim=32, n_ctx=12, logit_scale=1.5)["z"]
        p = top1_dist_iid(z, 1.0, 12000, rng)
        T, k = match_temperature(z, p)
        print(f"V={V:5d} T_match={T:.3f} KL={k:.4f} "
              f"entropy={entropy(p).mean():.3f} (max {np.log(V):.3f}) "
              f"p_top={p.max(-1).mean():.3f}")


def table4_logit_scale():
    print("\n== 4. Thang logit của context (s=1, V=64) ==")
    rng = np.random.default_rng(4)
    for ls in [0.5, 1.0, 2.0, 4.0]:
        z = base_head(rng, logit_scale=ls)["z"]
        p = top1_dist_iid(z, 1.0, N, rng)
        T, k = match_temperature(z, p)
        print(f"logit_std={ls:3.1f} T_match={T:.3f} KL={k:.4f} "
              f"entropy={entropy(p).mean():.3f} p_top={p.max(-1).mean():.3f}")


def _match_entropy_factor(z, make_factor, target, rng):
    best = None
    for sg in np.exp(np.linspace(np.log(0.01), np.log(2.0), 16)):
        p = top1_dist_factor(z, make_factor(sg), 8000, rng)
        h = float(entropy(p).mean())
        if best is None or abs(h - target) < abs(best[2] - target):
            best = (float(sg), p, h)
    sg = best[0]
    p = top1_dist_factor(z, make_factor(sg), N, rng)
    return sg, p, float(entropy(p).mean())


def table5_site():
    print("\n== 5. Vị trí nhiễu ở entropy khớp nhau (~2,0), head có cụm token ==")
    rng = np.random.default_rng(5)
    head = base_head(rng, n_clusters=8, cluster_spread=0.3)
    W, H, z, cl = head["W"], head["H"], head["z"], head["cluster"]
    greedy = np.argmax(z, axis=-1)
    same = lambda p: np.mean([p[c][cl == cl[greedy[c]]].sum()
                              for c in range(len(z))])
    grid = np.exp(np.linspace(np.log(0.02), np.log(8.0), 16))
    s, p, h = match_sigma_for_entropy(z, 2.0, 8000, rng, sigmas=grid)
    p = top1_dist_iid(z, s, N, rng)
    T, k = match_temperature(z, p)
    print(f"toàn bộ W (iid)   params={W.size:5d} s={s:.3f} entropy={entropy(p).mean():.3f} "
          f"T={T:.3f} KL={k:.4f} p_top={p.max(-1).mean():.3f} cùng-cụm={same(p):.3f}")
    print(f"chỉ bias (iid)    params={W.shape[0]:5d} (giống hệt dòng trên về phân phối)")
    sg, p, h = _match_entropy_factor(z, lambda v: norm_layer_factor(W, H, v),
                                     2.0, rng)
    T, k = match_temperature(z, p)
    print(f"chỉ norm-scale    params={H.shape[1]:5d} sigma={sg:.3f} entropy={h:.3f} "
          f"T={T:.3f} KL={k:.4f} p_top={p.max(-1).mean():.3f} cùng-cụm={same(p):.3f}")
    best = None
    for sg in np.exp(np.linspace(np.log(0.005), np.log(1.0), 16)):
        p = top1_dist_scales(z, relative_scales(W, H, sg), 8000, rng)
        hh = float(entropy(p).mean())
        if best is None or abs(hh - 2.0) < abs(best[2] - 2.0):
            best = (float(sg), p, hh)
    p = top1_dist_scales(z, relative_scales(W, H, best[0]), N, rng)
    T, k = match_temperature(z, p)
    print(f"tương đối |W|     params={W.size:5d} sigma={best[0]:.3f} "
          f"entropy={entropy(p).mean():.3f} T={T:.3f} KL={k:.4f} "
          f"p_top={p.max(-1).mean():.3f} cùng-cụm={same(p):.3f}")


def table6_variance_seeking():
    print("\n== 6. Nhiễu tương đối: logits bằng 0 hết, ai thắng? ==")
    rng = np.random.default_rng(6)
    for spread in [0.0, 0.5, 1.0]:
        head = base_head(rng, row_norm_spread=spread)
        W, H = head["W"], head["H"]
        p = top1_dist_scales(np.zeros_like(head["z"]),
                             relative_scales(W, H, 0.2), N, rng)
        rn = np.linalg.norm(W, axis=1)
        topq = rn >= np.quantile(rn, 0.75)
        botq = rn <= np.quantile(rn, 0.25)
        print(f"row_norm_spread={spread:.1f} khối lượng tứ phân vị norm cao nhất="
              f"{p[:, topq].sum(-1).mean():.3f} thấp nhất="
              f"{p[:, botq].sum(-1).mean():.3f} (đều=0,25) "
              f"entropy={entropy(p).mean():.3f}")


def table7_hnorm():
    print("\n== 7. ||h|| không đều giữa context: s = 0,8 * exp(spread*N(0,1)) ==")
    rng = np.random.default_rng(7)
    z = make_head(rng, vocab=64, dim=32, n_ctx=48, logit_scale=1.5)["z"]
    for spread in [0.0, 0.3, 0.6, 1.0]:
        s = 0.8 * np.exp(spread * rng.standard_normal(48) - spread ** 2 / 2)
        p = top1_dist_iid(z, s, N, rng)
        Tg, kg = match_temperature(z, p)
        Ts = np.array([match_temperature(z[c:c + 1], p[c:c + 1])[0]
                       for c in range(48)])
        print(f"spread={spread:.1f} T_chung={Tg:.3f} KL_chung={kg:.4f} "
              f"T từng context p10/p50/p90="
              f"{np.quantile(Ts, .1):.3f}/{np.quantile(Ts, .5):.3f}/"
              f"{np.quantile(Ts, .9):.3f} entropy={entropy(p).mean():.3f}")


def table8_sequence():
    print("\n== 8. Chuỗi 16 bước, hai token phong cách A/B mỗi bước ==")
    rng = np.random.default_rng(8)
    L, V = 16, 64
    z_steps = np.full((L, V), -2.0) + 0.3 * rng.standard_normal((L, V))
    z_steps[:, 0] = 0.3
    z_steps[:, 1] = 0.0
    p1 = top1_dist_iid(z_steps[:1], 0.8, 40000, rng)
    T, _ = match_temperature(z_steps[:1], p1)
    print(f"(s=0,8 khớp T={T:.3f} ở bước đơn; P(A) weight={p1[0, 0]:.3f})")
    for mode, s, rho in [("fixed_model", 0.8, 0.0), ("fixed_model", 0.8, 0.3),
                         ("fixed_model", 0.8, 0.7), ("fixed_model", 0.8, 0.95),
                         ("redraw", 0.8, 0.0), ("token", T, 0.0)]:
        ch = sequence_choices(z_steps, s, 20000, rng, mode, rho=rho)
        frac_a = (ch == 0).mean(axis=1)
        corr = np.corrcoef((ch[:, 0] == 0), (ch[:, 1] == 0))[0, 1]
        print(f"{mode:12s} rho={rho:.2f} P(A)={(ch == 0).mean():.3f} "
              f"P(toàn A hoặc toàn B)={np.mean((ch == 0).all(1) | (ch == 1).all(1)):.4f} "
              f"P(fracA>0,8 hoặc <0,2)={np.mean((frac_a > .8) | (frac_a < .2)):.3f} "
              f"corr bước0-1={corr:.3f}")


def table9_majority():
    print("\n== 9. Self-consistency: một model nhiễu cho cả k mẫu vs vẽ lại mỗi mẫu ==")
    rng = np.random.default_rng(9)
    for tau in [0.0, 0.5, 1.0, 1.5]:
        base = rng.beta(2, 2, 4000)
        logit = np.log(base / (1 - base)) + 0.8
        P = 1 / (1 + np.exp(-(logit[:, None]
                              + tau * rng.standard_normal((4000, 200)))))
        for k in [5, 15]:
            r = majority_vote_accuracy(P, k, rng)
            print(f"tau_chất_lượng_model={tau:.1f} k={k:2d} mean_p={r['mean_p']:.3f} "
                  f"majority cố-định={r['maj_fixed']:.3f} vẽ-lại={r['maj_redraw']:.3f} "
                  f"pass@k cố-định={r['pass_fixed']:.3f} vẽ-lại={r['pass_redraw']:.3f}")


def table10_calibration():
    print("\n== 10. Hiệu chuẩn s=1,3 (khớp T~0,7 ở logit_std 1,5) rồi lệch thang logit ==")
    rng = np.random.default_rng(10)
    z = make_head(rng, vocab=64, dim=32, n_ctx=32, logit_scale=1.5)["z"]
    for ls in [0.75, 1.5, 3.0, 6.0]:
        zz = z * (ls / 1.5)
        p = top1_dist_iid(zz, 1.3, N, rng)
        print(f"logit_std={ls:4.2f} entropy={entropy(p).mean():.3f} "
              f"KL tới softmax T=0,7={kl(p, softmax(zz, 0.7)).mean():.4f} "
              f"T_match={match_temperature(zz, p)[0]:.3f} "
              f"p_top={p.max(-1).mean():.3f} "
              f"softmax0,7_top={softmax(zz, 0.7).max(-1).mean():.3f}")


def table11_estimator():
    print("\n== 11. Ước lượng phân phối top-1 từ M model nhiễu (s=1) ==")
    rng = np.random.default_rng(11)
    z = base_head(rng)["z"]
    p_true = top1_dist_iid(z, 1.0, 200000, rng)
    for M in [16, 64, 256, 1024, 4096]:
        tvs, unseen, distinct = [], [], []
        for _ in range(10):
            ph = top1_dist_iid(z, 1.0, M, rng)
            tvs.append(tv(ph, p_true).mean())
            unseen.append(np.where(ph > 0, 0, p_true).sum(-1).mean())
            distinct.append((ph > 0).sum(-1).mean())
        print(f"M={M:5d} TV lỗi ước lượng={np.mean(tvs):.4f} "
              f"khối lượng thật chưa thấy={np.mean(unseen):.4f} "
              f"số token thắng khác nhau/context={np.mean(distinct):.1f}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in [table1_sigma, table2_shape, table3_vocab, table4_logit_scale,
               table5_site, table6_variance_seeking, table7_hnorm,
               table8_sequence, table9_majority, table10_calibration,
               table11_estimator]:
        fn()
    print(f"\nTổng thời gian: {time.time() - t0:.1f} giây")
