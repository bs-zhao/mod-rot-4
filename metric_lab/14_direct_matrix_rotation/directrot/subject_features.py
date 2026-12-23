"""Per-subject response features F (subjects x b) from that subject's own X, Y only (never Z or T).
pool : mean_t phi (Y - pooled mean)                      (pure moment, no regression)
ols  : per-subject least squares of Y on phi, light ridge (binary: linear probability)
eb   : per-subject link-scale coefficients (logistic / Gaussian) with an empirical-Bayes prior N(mu, S);  S = cross-half covariance of the
       unshrunk half estimates, so independent trial noise does not inflate it.
Each is returned for all trials and for two disjoint random trial halves (index 0 = all, 1 = half A, 2 = half B)."""
import numpy as np


def halves(count, seed):
    g = np.random.default_rng([seed, 41]); return np.concatenate([(lambda h: h)(g.permutation(np.arange(c) % 2)) for c in count]).astype(np.int8)


def _psd(S, floor):
    ev, U = np.linalg.eigh((S + S.T) / 2); return (U * np.maximum(ev, floor * max(ev.max(), 1e-12))) @ U.T


def build(bl, xb, seed, batch=200, ridge=1e-2, newton=7):
    h = halves(bl.count, seed); N, b = len(bl.count), xb.b; T = int(bl.count.max()); tr = np.isin(bl.ids, bl.train); out = {q: np.zeros((3, N, b)) for q in ("pool", "ols", "lik")}
    ym = float(np.mean(bl.Y[np.isin(bl.sid, np.where(tr)[0])])); s2 = np.zeros((3, N)); I = np.eye(b)
    def batches():
        for i in range(0, N, batch):
            j = min(i + batch, N); n = j - i; P = np.zeros((n, T, b)); y = np.zeros((n, T)); w = np.zeros((3, n, T))
            lo, hi = bl.start[i], bl.start[j - 1] + bl.count[j - 1]; s = bl.sid[lo:hi] - i; t = np.arange(lo, hi) - bl.start[bl.sid[lo:hi]]; hh = h[lo:hi]
            P[s, t] = xb.phi(bl.X[lo:hi]); y[s, t] = bl.Y[lo:hi]; w[0][s, t] = 1; w[1][s, t] = hh == 0; w[2][s, t] = hh == 1; yield slice(i, j), P, y, w
    def gram(P, w): return np.matmul((P * w[..., None]).transpose(0, 2, 1), P)
    def fitlik(P, y, w, mu, Pr, start):
        B = start.copy()
        for _ in range(newton):
            eta = np.clip(np.einsum("ntb,nb->nt", P, B), -30, 30); p = 1 / (1 + np.exp(-eta)); g = np.einsum("ntb,nt->nb", P, w * (y - p)) - (B - mu) @ Pr; H = gram(P, w * np.maximum(p * (1 - p), 1e-6)) + Pr
            d = np.linalg.solve(H, g[..., None])[..., 0]; B += d * np.minimum(1, 5 / np.maximum(np.abs(d).max(1, keepdims=True), 1e-12))
            if np.abs(d).max() < 1e-6: break
        return B
    for sl, P, y, w in batches():
        for q in range(3):
            n = w[q].sum(1); out["pool"][q, sl] = np.einsum("ntb,nt->nb", P, w[q] * (y - ym)) / n[:, None]; G = gram(P, w[q]); S = np.einsum("ntb,nt->nb", P, w[q] * y); B = np.linalg.solve(G + ridge * n[:, None, None] * I, S[..., None])[..., 0]; out["ols"][q, sl] = B
            s2[q, sl] = (w[q] * (y - np.einsum("ntb,nb->nt", P, B)) ** 2).sum(1) / np.maximum(n - b, 1)
            out["lik"][q, sl] = fitlik(P, y, w[q], np.zeros(b), ridge * n.mean() * I * .25, np.zeros_like(B)) if bl.binary else B
    L = out.pop("lik"); mu = L[0][tr].mean(0); A, B = L[1][tr] - L[1][tr].mean(0), L[2][tr] - L[2][tr].mean(0); S = _psd(A.T @ B / len(A), 1e-3); Pr = np.linalg.inv(S); sig2 = float(s2[0][tr].mean()); eb = np.zeros((3, N, b))
    for sl, P, y, w in batches():
        for q in range(3): eb[q, sl] = fitlik(P, y, w[q], mu, Pr, np.tile(mu, (w.shape[1], 1))) if bl.binary else np.linalg.solve(gram(P, w[q]) / sig2 + Pr, (np.einsum("ntb,nt->nb", P, w[q] * y) / sig2 + Pr @ mu)[..., None])[..., 0]
    out["eb"] = eb; rel = {q: (lambda a, c: np.array([np.corrcoef(a[:, i], c[:, i])[0, 1] if a[:, i].std() > 1e-12 and c[:, i].std() > 1e-12 else 0. for i in range(b)]))(v[1][tr], v[2][tr]) for q, v in out.items()}
    return out, rel, dict(ybar=ym, sigma2=sig2, prior_ev=np.linalg.eigvalsh(S))
