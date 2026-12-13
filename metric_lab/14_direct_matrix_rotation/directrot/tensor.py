"""Signed latent tensors and their exact rotation.  Convention: U = V @ R.T, so a rank-r tensor transforms by applying R to every latent index.
A State holds only rotation-ready objects:
  J  (J,k,k)  first-order Gram per stimulus role (E over anchors of c D_j c^T);  UX_ij = (R J_j R^T)_ii
  JB (b-1,k,k) same per orthogonalised stimulus basis function (x1, x2, x1^2, ...): finer than the per-variable roles of J
  JC (K,k,k)  same per representative stimulus row;  JM mean over X; JT total
  HB (b,k,k)  signed mean second-order tensor per stimulus feature
  H2,l2       eigen-tensors of the second-order energy kernel: UU_ij = sum_r l_r (R H_r R^T)_ij^2      (l may be negative after cross-fitting)
  H2m,l2m     same for the stimulus-averaged second-order effect;   H3,l3 third order
  H2n,l2n     second-order energy of the NORMAL part only (second fundamental form of the response manifold v -> F(v)): any smooth change of
              latent coordinates adds only tangential terms F_c * d2t_c, so bent coordinates cannot create this block
  PD          latent posterior covariance per Z region from cross-half response residuals;   hA,hc,ZC,Z3,Z4  distribution of Z (latent_distribution)"""
import itertools, math
import numpy as np


def sym_index(k, r):
    """unique multisets and multiplicities of a symmetric rank-r tensor"""
    I = list(itertools.combinations_with_replacement(range(k), r)); m = np.array([math.factorial(r) / np.prod([math.factorial(i.count(a)) for a in set(i)]) for i in I]); return np.array(I).reshape(-1, r), m


def kernel(A, B=None, D=None):
    """A, B: (n, k,..,k, b) tensors; energy kernel sum_n A D B^T on unique entries (Frobenius-isometric), symmetrised; -> eigen tensors, eigenvalues"""
    B = A if B is None else B; n, k, b = A.shape[0], A.shape[1], A.shape[-1]; r = A.ndim - 2; I, m = sym_index(k, r); s = np.sqrt(m); pick = lambda T: T[(slice(None),) + tuple(I.T)] * s[None, :, None]
    a, c = pick(A), pick(B); a = a if D is None else a @ D; K = np.einsum("nib,njb->ij", a, c, optimize=True) / n; K = (K + K.T) / 2; ev, U = np.linalg.eigh(K); keep = np.abs(ev) > 1e-13 * max(np.abs(ev).max(), 1e-300); ev, U = ev[keep], U[:, keep]
    T = np.zeros((k,) * r + (len(ev),))
    for q, idx in enumerate(I):
        for pm in set(itertools.permutations(idx)): T[pm] = U[q] / s[q]
    return T, ev


def normal_part(g, h, rel=1e-3):
    """g (n,k,b) tangent vectors, h (n,k,k,b) second derivatives -> h minus its projection on span(g) at every anchor"""
    G = np.einsum("nib,njb->nij", g, g, optimize=True); ev, U = np.linalg.eigh(G); w = np.where(ev > rel * ev.max(-1, keepdims=True), 1 / np.maximum(ev, 1e-300), 0); Gi = np.einsum("nia,na,nja->nij", U, w, U, optimize=True)
    return h - np.einsum("nijl,nlm,nmb->nijb", np.einsum("nijb,nlb->nijl", h, g, optimize=True), Gi, g, optimize=True)


def rot2(R, H): return np.einsum("nia,abr,njb->nijr", R, H, R, optimize=True)
def rot3(R, H): return np.einsum("nia,njb,nlc,abcr->nijlr", R, R, R, H, optimize=True)


def features(S, R, need=None):
    """R: (n,k,k) -> raw (unclipped) energy blocks; need: subset of block names (None = all).  All products go through BLAS via R_ia R_jb."""
    want = lambda b: need is None or b in need; n, k, _ = R.shape; F = {}
    if "EG" in S:                                                                            # DM-E states carry no derivative tensors
        from . import predictive_complexity as pc, latent_distribution as ld
        F.update(pc.features(S, R, want)); F.update(ld.features(S, R, want)); return F
    P = (R[:, :, None, :, None] * R[:, None, :, None, :]).reshape(n, k * k, k * k); dg = np.arange(k) * (k + 1)
    q = lambda J: P[:, dg] @ J.reshape(len(J), -1).T                                        # (n, k, J): (R J_j R^T)_ii
    if want("UX"): F["UX"] = q(S["J"])
    if "JB" in S and want("UB"): F["UB"] = q(S["JB"])
    if want("UC"): F["UC"] = q(S["JC"])
    if want("UM"): F["UM"] = q(S["JM"][None])[..., 0]
    if want("U"): F["U"] = q(S["JT"][None])[..., 0]
    full = lambda J: np.moveaxis((P @ J.reshape(len(J), -1).T).reshape(n, k, k, len(J)), -1, 1)
    if want("JX"): F["JX"] = full(S["J"])
    if want("JCx"): F["JCx"] = full(S["JC"])
    if "PD" in S and want("PD"): F["PD"] = full(S["PD"])
    if "hc" in S: from .latent_distribution import features as zf; F.update(zf(S, R, want))
    if "HB" in S and want("HB"): F["HB"] = full(S["HB"])
    for b, h in (("UU", "2"), ("UUm", "2m"), ("UN", "2n")):
        if "H" + h in S and want(b): H = S["H" + h]; F[b] = ((P @ H.reshape(k * k, -1)) ** 2 @ S["l" + h]).reshape(n, k, k)
    if "H3" in S and want("UUU"):
        H = S["H3"]; r = H.shape[-1]; Y = (P @ H.reshape(k * k, -1)).reshape(n, k * k, k, r); F["UUU"] = (np.matmul(R[:, None], Y) ** 2 @ S["l3"]).reshape(n, k, k, k)
    return F
