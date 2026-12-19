"""SPHA toy simulation: spherical prototypes + hard-node awareness.

Faithful mechanisms from arXiv:2612.28242 (angular margins, boundary set B,
attention set H = Bottom_|B| of min view margin, high-confidence conflict
set F, dynamic noise grouping, JS-divergence sensitive set S, confidence
filtered soft co-clustering W downweighted by rho on S, auxiliary-positive
contrastive loss, prototype EMA).  The deep GCN encoder is replaced by a
learnable embedding matrix updated with the exact gradient of the paper's
contrastive loss (straight-through the attention refinement), so every
mechanism can be ablated against known ground truth on synthetic SBM data
with planted boundary (mixture) and unstable (view-noise) hard nodes.
"""
import itertools
import math

import numpy as np


def normalize(X):
    X = np.asarray(X, dtype=float)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def angular_distances(Y, C):
    """theta_ik = arccos(clip(y_i . u_k))  (paper Eq. III-B)."""
    return np.arccos(np.clip(normalize(Y) @ normalize(C).T, -1 + 1e-7, 1 - 1e-7))


def soft_assign(Y, C, Tp=0.10):
    """q_ik = softmax(-theta_ik / Tp)."""
    th = angular_distances(Y, C)
    a = -th / Tp
    a -= a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def margins(Y, C):
    """Angular margin b_i = theta_(2) - theta_(1); small = boundary."""
    th = np.sort(angular_distances(Y, C), axis=1)
    return th[:, 1] - th[:, 0]


def js_divergence(Q1, Q2):
    """Normalised Jensen-Shannon divergence per node, in [0, 1]."""
    M = 0.5 * (Q1 + Q2)
    def kl(P, Q):
        P = np.clip(P, 1e-15, None); Q = np.clip(Q, 1e-15, None)
        return np.sum(P * np.log(P / Q), axis=1)
    return (kl(Q1, M) + kl(Q2, M)) / (2 * math.log(2))


def spherical_kmeans(Y, K, rng, iters=100, init=None):
    Y = normalize(Y)
    if init is None:  # k-means++ on cosine distance
        centers = [Y[rng.integers(len(Y))]]
        for _ in range(K - 1):
            d = 1 - np.max(Y @ np.array(centers).T, axis=1)
            p = np.maximum(d, 0) ** 2
            centers.append(Y[rng.choice(len(Y), p=p / p.sum())])
        C = normalize(np.array(centers))
    else:
        C = normalize(init.copy())
    for _ in range(iters):
        lab = np.argmax(Y @ C.T, axis=1)
        new = C.copy()
        for k in range(K):
            if np.any(lab == k):
                new[k] = normalize(Y[lab == k].mean(axis=0, keepdims=True))[0]
        if np.allclose(new, C, atol=1e-10):
            C = new; break
        C = new
    return C, np.argmax(Y @ C.T, axis=1)


def euclidean_kmeans(X, K, rng, iters=100):
    idx = [rng.integers(len(X))]
    for _ in range(K - 1):
        d = np.min(np.sum((X[:, None, :] - X[idx][None]) ** 2, axis=2), axis=1)
        idx.append(rng.choice(len(X), p=d / d.sum()))
    C = X[idx].copy()
    for _ in range(iters):
        lab = np.argmin(np.sum((X[:, None, :] - C[None]) ** 2, axis=2), axis=1)
        new = np.array([X[lab == k].mean(axis=0) if np.any(lab == k) else C[k]
                        for k in range(K)])
        if np.allclose(new, C, atol=1e-10):
            C = new; break
        C = new
    return C, np.argmin(np.sum((X[:, None, :] - C[None]) ** 2, axis=2), axis=1)


# ---------------------------------------------------------------- metrics
def contingency(a, b):
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    M = np.zeros((ka, kb), dtype=float)
    for x, y in zip(a, b):
        M[x, y] += 1
    return M


def ari(a, b):
    M = contingency(a, b); n = M.sum()
    comb = lambda x: x * (x - 1) / 2
    s = comb(M).sum(); ra = comb(M.sum(1)).sum(); rb = comb(M.sum(0)).sum()
    exp = ra * rb / comb(n) if n > 1 else 0.0
    mx = 0.5 * (ra + rb)
    return 1.0 if mx == exp else (s - exp) / (mx - exp)


def nmi(a, b):
    M = contingency(a, b); n = M.sum(); P = M / n
    pa, pb = P.sum(1), P.sum(0)
    mi = sum(P[i, j] * math.log(P[i, j] / (pa[i] * pb[j]))
             for i in range(len(pa)) for j in range(len(pb)) if P[i, j] > 0)
    ha = -sum(p * math.log(p) for p in pa if p > 0)
    hb = -sum(p * math.log(p) for p in pb if p > 0)
    return 1.0 if ha + hb == 0 else 2 * mi / (ha + hb)


def acc(a, b):
    """Clustering accuracy with optimal label matching (brute force K<=8)."""
    M = contingency(a, b); K = max(M.shape)
    P = np.zeros((K, K)); P[:M.shape[0], :M.shape[1]] = M
    return max(sum(P[i, p[i]] for i in range(K))
               for p in itertools.permutations(range(K))) / M.sum()


def prf(selected, truth):
    sel, tru = np.asarray(selected, bool), np.asarray(truth, bool)
    tp = int(np.sum(sel & tru)); fp = int(np.sum(sel & ~tru)); fn = int(np.sum(~sel & tru))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def auc(score, truth):
    """Rank AUC of score (higher = more likely truth)."""
    s = np.asarray(score, float); t = np.asarray(truth, bool)
    if t.sum() == 0 or t.sum() == len(t):
        return float("nan")
    order = np.argsort(s); ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ties
    sv = s[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return (ranks[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum())


# ---------------------------------------------------------------- data
def generate(n=240, K=4, d=16, signal=2.2, noise=0.55, hard_frac=0.18,
             unstable_frac=0.15, p_in=0.10, p_out=0.012, seed=0,
             imbalance=0.0, proto_corr=0.0):
    """Attributed SBM with planted hard nodes.

    Boundary nodes: attribute centre is a near-even mixture of their own and
    a rival prototype.  Unstable nodes: ordinary centre but multiplied
    view-perturbation noise.  Returns dict with X, A, labels, truth flags.
    """
    rng = np.random.default_rng(seed)
    if proto_corr > 0:  # prototypes pulled toward a common direction
        common = normalize(rng.normal(size=(1, d)))[0]
        protos = normalize(rng.normal(size=(K, d)) +
                           proto_corr * math.sqrt(d) * common)
    elif d >= K:
        protos = np.linalg.qr(rng.normal(size=(d, K)))[0].T
    else:
        protos = normalize(rng.normal(size=(K, d)))
    w = np.exp(imbalance * rng.normal(size=K)); w /= w.sum()
    labels = rng.choice(K, size=n, p=w)
    boundary = np.zeros(n, bool); unstable = np.zeros(n, bool)
    perm = rng.permutation(n)
    nb, nu = int(round(hard_frac * n)), int(round(unstable_frac * n))
    boundary[perm[:nb]] = True
    unstable[perm[nb:nb + nu]] = True
    centers = protos[labels].copy()
    for i in np.where(boundary)[0]:
        rival = rng.choice([k for k in range(K) if k != labels[i]])
        a = rng.uniform(0.35, 0.65)
        centers[i] = normalize((a * protos[labels[i]] +
                                (1 - a) * protos[rival])[None])[0]
    X = signal * centers + noise * rng.normal(size=(n, d))
    same = labels[:, None] == labels[None, :]
    P = np.where(same, p_in, p_out)
    A = (rng.random((n, n)) < P).astype(float)
    A = np.triu(A, 1); A = A + A.T
    return dict(X=X, A=A, labels=labels, boundary=boundary,
                unstable=unstable, protos=protos, K=K)


def laplacian_filter(X, A, t=2):
    Ap = A.copy(); np.fill_diagonal(Ap, 0.0); Ap += np.eye(len(A))
    dinv = 1.0 / np.sqrt(Ap.sum(1))
    Ahat = Ap * dinv[:, None] * dinv[None, :]
    Y = X.copy()
    for _ in range(t):
        Y = Ahat @ Y
    return Y


# ---------------------------------------------------------------- SPHA toy
def attention_refine(H, C, sel, eta_tilde, beta=0.6, gamma=0.5, mode="paper"):
    """Paper III-D with identity projections: hard nodes query the context
    [hard nodes; prototypes]; query/value of hard nodes scaled by
    1+beta*eta_tilde; residual weight 1+gamma*eta_tilde."""
    Z = H.copy()
    if len(sel) == 0:
        return Z
    d = H.shape[1]
    scale = 1 + beta * eta_tilde[sel]
    if mode == "proto":
        U = C.copy(); V = U.copy()
    elif mode == "hard":
        U = H[sel].copy(); V = U.copy(); V *= scale[:, None]
    else:
        U = np.vstack([H[sel], C])
        V = U.copy(); V[:len(sel)] *= scale[:, None]
    Q = H[sel] * scale[:, None]
    att = np.exp(Q @ U.T / math.sqrt(d))
    att /= att.sum(1, keepdims=True)
    T = att @ V
    Z[sel] = normalize(H[sel] + (1 + gamma * eta_tilde[sel])[:, None] *
                       normalize(T))
    return Z


def aux_weights(Q, Q1, Q2, xi=0.7, rho=0.75, delta_js=0.02, js_downweight=True, s_mode="js"):
    """W_ij confidence-filtered soft co-clustering; Wtilde downweights S."""
    R = Q @ Q.T
    conf = Q.max(1)
    keep = (conf >= xi).astype(float)
    W = R * keep[:, None] * keep[None, :]
    np.fill_diagonal(W, 0.0)
    D = js_divergence(Q1, Q2)
    S = (D >= delta_js) if s_mode == "js" else (Q1.argmax(1) != Q2.argmax(1))
    Wt = W.copy()
    if js_downweight:
        if rho == 0:
            Wt[S, :] = 0.0; Wt[:, S] = 0.0
        else:
            Wt[S, :] *= rho; Wt[:, S] *= rho
            Wt[np.ix_(S, S)] /= rho  # multiplied once even if both in S
    return W, Wt, D, S


def contrastive_loss_grad(Z1, Z2, Wt, lam=0.5, tau=0.5):
    """Paper Eq. III-F loss and exact gradients wrt Z1, Z2."""
    S = Z1 @ Z2.T / tau
    E = np.exp(S - S.max(1, keepdims=True))
    num_w = lam * Wt.copy(); np.fill_diagonal(num_w, 1.0)
    num = np.sum(num_w * E, axis=1); den = E.sum(1)
    loss = float(np.mean(-np.log(num / den)))
    dS = (E / den[:, None] - num_w * E / num[:, None]) / (tau * len(Z1))
    return loss, dS @ Z2, dS.T @ Z1


def run_spha(data, epochs=120, delta=0.06, c_conf=0.55, lam=0.5,
             sigma_s=0.05, sigma_h=0.03, m_ema=0.9, Tp=0.10, tau=0.5,
             xi=0.7, rho=0.75, delta_js=0.02, lr=0.6, filter_t=2,
             attention=True, dynamic_noise=True, js_downweight=True,
             conflict=True, seed=0, unstable_mult=4.0, alpha=0.5,
             oracle_protos=False, warmup=30, return_state=False, attention_mode="paper",
             select_mode="minview", s_mode="js"):
    """Train the toy SPHA dynamics; returns metrics + set diagnostics."""
    rng = np.random.default_rng(1000 + seed)
    labels, K = data["labels"], data["K"]
    Xf = laplacian_filter(data["X"], data["A"], filter_t)
    E = normalize(Xf)
    if oracle_protos:
        C = data["protos"].copy()
    else:
        C, _ = spherical_kmeans(E, K, rng)
    sigma = np.full(len(E), sigma_s)
    # epoch-0 diagnostics (before any training washes out planted hardness)
    _mult = np.where(data["unstable"], unstable_mult, 1.0)
    _H2 = normalize(E + (sigma_s * _mult)[:, None] * rng.normal(size=E.shape))
    _H = normalize(alpha * E + (1 - alpha) * _H2)
    _b = margins(_H, C)
    _B0 = _b < delta
    _Q1, _Q2 = soft_assign(E, C, Tp), soft_assign(_H2, C, Tp)
    _D0 = js_divergence(_Q1, _Q2)
    init_diag = dict(B0=_B0, b0=_b, D0=_D0, S0=_D0 >= delta_js)
    diag = {}
    for epoch in range(epochs):
        mult = np.where(data["unstable"], unstable_mult, 1.0)
        H1 = E.copy()
        H2 = normalize(E + (sigma * mult)[:, None] *
                       rng.normal(size=E.shape))
        H = normalize(alpha * H1 + (1 - alpha) * H2)
        b = margins(H, C)
        B = b < delta
        r = np.minimum(margins(H1, C), margins(H2, C))
        M = int(B.sum())
        if select_mode == "fused":
            sel = np.argsort(b)[:M] if M else np.array([], dtype=int)
        elif select_mode == "random":
            sel = rng.choice(len(E), size=M, replace=False) if M else np.array([], dtype=int)
        elif select_mode == "oracle":
            cand = np.where(data["boundary"])[0]
            sel = cand[np.argsort(r[cand])[:M]] if M else np.array([], dtype=int)
        else:
            sel = np.argsort(r)[:M] if M else np.array([], dtype=int)
        Hset = np.zeros(len(E), bool); Hset[sel] = True
        Q1h, Q2h = soft_assign(H1, C, Tp), soft_assign(H2, C, Tp)
        F = (~Hset) & (Q1h.argmax(1) != Q2h.argmax(1)) & \
            (np.minimum(Q1h.max(1), Q2h.max(1)) >= c_conf)
        if attention:
            def eta(Q):
                e = 1 - Q.max(1)
                return (e - e.min()) / max(e.max() - e.min(), 1e-12)
            Z1 = attention_refine(H1, C, sel, eta(Q1h), mode=attention_mode)
            Z2 = attention_refine(H2, C, sel, eta(Q2h), mode=attention_mode)
        else:
            Z1, Z2 = H1, H2
        Z = normalize(alpha * Z1 + (1 - alpha) * Z2)
        Q = soft_assign(Z, C, Tp)
        Q1, Q2 = soft_assign(Z1, C, Tp), soft_assign(Z2, C, Tp)
        W, Wt, Djs, S = aux_weights(Q, Q1, Q2, xi, rho, delta_js,
                                    js_downweight and epoch >= warmup, s_mode=s_mode)
        loss, g1, g2 = contrastive_loss_grad(Z1, Z2, Wt, lam, tau)
        E = normalize(E - lr * 0.5 * (g1 + g2))
        if (epoch + 1) % 10 == 0:  # prototype EMA
            Chat = normalize(Q.T @ Z)
            C = normalize(m_ema * C + (1 - m_ema) * Chat)
        if dynamic_noise:
            Dset = B | (F if (conflict and epoch >= warmup) else False)
            sigma = np.where(Dset, sigma_h, sigma_s)
        diag = dict(B=B, H=Hset, F=F, S=S, b=b, r=r, Djs=Djs, Q=Q, W=W,
                    Wt=Wt, Z=Z, C=C, loss=loss, sigma=sigma.copy())
    pred = diag["Q"].argmax(1)
    # align prediction to labels only for error diagnostics (oracle match)
    M = contingency(labels, pred); Kk = max(M.shape)
    P = np.zeros((Kk, Kk)); P[:M.shape[0], :M.shape[1]] = M
    best = max(itertools.permutations(range(Kk)),
               key=lambda p: sum(P[i, p[i]] for i in range(Kk)))
    inv = np.empty(Kk, int)
    for i, p in enumerate(best):
        inv[p] = i
    err = inv[pred] != labels
    same = labels[:, None] == labels[None, :]
    out = dict(
        ari=ari(labels, pred), nmi=nmi(labels, pred), acc=acc(labels, pred),
        loss=diag["loss"], err_rate=float(err.mean()),
        frac_B=float(diag["B"].mean()), frac_H=float(diag["H"].mean()), frac_F=float(diag["F"].mean()),
        frac_S=float(diag["S"].mean()),
        B_prf=prf(diag["B"], data["boundary"]),
        H_prf=prf(diag["H"], data["boundary"]),
        F_prf=prf(diag["F"], data["unstable"]),
        S_prf=prf(diag["S"], data["unstable"]),
        auc_margin_boundary=auc(-diag["b"], data["boundary"]),
        auc_margin_err=auc(-diag["b"], err),
        auc_js_unstable=auc(diag["Djs"], data["unstable"]),
        auc_js_err=auc(diag["Djs"], err),
        aux_precision=float(np.sum(diag["Wt"] * same) /
                            max(np.sum(diag["Wt"]), 1e-12)),
        aux_mass=float(np.sum(diag["Wt"]) / len(labels)),
        err_boundary=float(err[data["boundary"]].mean()) if data["boundary"].any() else 0.0,
        err_unstable=float(err[data["unstable"]].mean()) if data["unstable"].any() else 0.0,
        err_easy=float(err[~(data["boundary"] | data["unstable"])].mean()),
        frac_B0=float(init_diag["B0"].mean()),
        B0_prf=prf(init_diag["B0"], data["boundary"]),
        S0_prf=prf(init_diag["S0"], data["unstable"]),
        auc_margin_boundary_init=auc(-init_diag["b0"], data["boundary"]),
        auc_js_unstable_init=auc(init_diag["D0"], data["unstable"]),
    )
    if return_state:
        out["state"] = diag
    return out


def baselines(data, seed=0, filter_t=2):
    """Spherical / Euclidean k-means and oracle-prototype assignment."""
    rng = np.random.default_rng(2000 + seed)
    labels, K = data["labels"], data["K"]
    Xf = laplacian_filter(data["X"], data["A"], filter_t)
    _, p1 = spherical_kmeans(normalize(Xf), K, rng)
    _, p2 = euclidean_kmeans(Xf, K, rng)
    p3 = np.argmax(normalize(Xf) @ data["protos"].T, axis=1)
    _, p4 = spherical_kmeans(normalize(data["X"]), K, rng)  # no filtering
    return {name: dict(ari=ari(labels, p), nmi=nmi(labels, p), acc=acc(labels, p))
            for name, p in [("spherical_km", p1), ("euclidean_km", p2),
                            ("oracle_proto", p3), ("spherical_km_raw", p4)]}
