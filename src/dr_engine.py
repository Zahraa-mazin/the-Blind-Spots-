"""Metrics and statistics engine (pure numpy).

Copied verbatim from section 2 of ``src/dr_blindspots.py`` (the code between the
ENGINE-START and ENGINE-END markers), so that the tables can be recomputed from the
saved model outputs without a GPU. ``scripts/check_engine_sync.py`` verifies that the
two copies are identical.
"""
import numpy as np

# --- verbatim copy starts ---
GRID_TAU = np.arange(0.0, 2.01, 0.25)

def lse(z, axis=1):
    m = z.max(axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis, keepdims=True))).squeeze(axis)

def softmax_np(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

def score_ge(z, k):
    """Log-odds that the grade is >= k (k=3 severe, k=2 referable)."""
    return lse(z[:, k:]) - lse(z[:, :k])

def adjust(z, log_prior, tau):
    """Post-hoc logit adjustment: f_c(x) - tau * log pi_c."""
    return z - tau * log_prior[None, :]

def conf_metrics(conf):
    """conf (..., C, C), rows = true grade, columns = predicted grade -> dict of arrays with shape (...)."""
    C_ = conf.shape[-1]
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    rs, cs, N = conf.sum(-1), conf.sum(-2), conf.sum((-2, -1))
    den = rs + cs
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    rec = np.where(rs > 0, tp / np.maximum(rs, 1e-12), 0.0)
    ii = np.arange(C_)
    Wq = ((ii[:, None] - ii[None, :]) ** 2) / (C_ - 1) ** 2
    E = rs[..., :, None] * cs[..., None, :] / np.maximum(N[..., None, None], 1e-12)
    qwk = 1 - (Wq * conf).sum((-2, -1)) / np.maximum((Wq * E).sum((-2, -1)), 1e-12)
    out = {'acc': tp.sum(-1) / np.maximum(N, 1e-12), 'macro_f1': f1.mean(-1), 'qwk': qwk,
           'min_recall': np.where(rs > 0, rec, np.inf).min(-1)}
    for g in range(C_):
        out[f'recall_g{g}'] = rec[..., g]
    for name, k in (('severe', 3), ('ref', 2)):
        out[f'sens_{name}'] = conf[..., k:, k:].sum((-2, -1)) / np.maximum(conf[..., k:, :].sum((-2, -1)), 1e-12)
        out[f'spec_{name}'] = conf[..., :k, :k].sum((-2, -1)) / np.maximum(conf[..., :k, :].sum((-2, -1)), 1e-12)
    return out

def onehot_pairs(y, preds, C_=5):
    n = len(y)
    Z = np.zeros((len(preds), n, C_ * C_), np.float32)
    for s, p in enumerate(preds):
        Z[s, np.arange(n), y * C_ + p] = 1.0
    return Z

def auc_pair_matrix(score, ypos):
    sp, sn = score[ypos], score[~ypos]
    return ((sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])).astype(np.float32)

def auc_boot(M, ypos, W):
    """AUC for each bootstrap replicate; W (B, n) holds how often each image was drawn."""
    Wp, Wn = W[:, ypos], W[:, ~ypos]
    return ((Wp @ M) * Wn).sum(1) / np.maximum(Wp.sum(1) * Wn.sum(1), 1e-12)

def metrics_for(Ls, y, W, C_=5):
    """Ls: list over seeds of (n, C) logits. Returns dict metric -> array (n_seeds, B)."""
    W = np.asarray(W, np.float32)
    Z = onehot_pairs(y, [L.argmax(1) for L in Ls], C_)
    conf = np.einsum('bn,snk->sbk', W, Z, optimize=True).reshape(len(Ls), len(W), C_, C_)
    out = conf_metrics(conf)
    for name, k in (('severe', 3), ('ref', 2)):
        yp = y >= k
        out[f'auc_{name}'] = np.stack([auc_boot(auc_pair_matrix(score_ge(L, k), yp), yp, W) for L in Ls])
    return out

def make_boot_weights(n, B, seed):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)

def summarize(Ls, y, W):
    """Point estimates (mean/sd over seeds) and bootstrap CI of the seed-mean; also returns bootstrap vectors."""
    pt = metrics_for(Ls, y, np.ones((1, len(y)), np.float32))
    bs = metrics_for(Ls, y, W)
    S = len(Ls)
    rows, boot = {}, {}
    for k in pt:
        v, b = pt[k][:, 0], bs[k].mean(0)
        rows[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if S > 1 else float('nan'),
                       lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
        boot[k] = b
    return rows, boot

def diff_ci(m1, b1, m0, b0):
    d = b1 - b0
    return float(m1 - m0), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def ece_np(z, y, bins=15):
    p = softmax_np(z)
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

def macro_f1_np(y, pred, C_=5):
    conf = np.zeros((C_, C_))
    np.add.at(conf, (y, pred), 1)
    return float(conf_metrics(conf[None, None])['macro_f1'][0, 0])

def tune_tau(val_logits, yv, log_prior):
    best_t, best = 0.0, -1.0
    for t in GRID_TAU:
        f = macro_f1_np(yv, adjust(val_logits, log_prior, t).argmax(1))
        if f > best + 1e-12:
            best, best_t = f, float(t)
    return best_t
# --- verbatim copy ends ---
