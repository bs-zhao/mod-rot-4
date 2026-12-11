"""Unified FeatureSet from rotated orthonormal coefficients (README section 5).

Input C_R with shape (P, n_anchor, m): coefficient of basis term alpha for one
anchor and one complete observed X row (X is a categorical block, never split
into independent columns).  With an orthonormal product basis under the
reference measure, c_alpha(x)^2 is exactly the variance of that term, and
V_A(x) = sum_{supp(alpha) = A} c_alpha(x)^2 is the pure conditional Sobol (ANOVA)
energy of latent subset A given x.  Energies are summed over anchors (local
energy weighting) and averaged over X rows.  The constant term (alpha = 0) is
the X main effect / intercept and is excluded from every latent block.

All returned blocks are non-negative energies.  Overlapping blocks (TOTAL,
SELF, superset pairs) double count ANOVA terms by design; their normaliser is
recorded in NORMALISER.
"""
import itertools
import numpy as np


class Structure:
    """Index masks for a multi-index set A (P x k), constant row first."""

    def __init__(self, A, xbasis):
        A = np.asarray(A); assert not A[0].any(), "constant term must be first"
        self.A = A[1:]; self.k = k = A.shape[1]; P = len(self.A)
        a = self.A; act = a > 0; ns = act.sum(1); mx = a.max(1)
        self.pairs = list(itertools.combinations(range(k), 2))
        self.triples = list(itertools.combinations(range(k), 3))
        supp = [tuple(np.nonzero(r)[0]) for r in act]
        self.supports = sorted(set(supp), key=lambda s: (len(s), s))
        f = lambda m: np.asarray(m, float)
        self.M = dict(
            MAIN=f([[s == (i,) for s in supp] for i in range(k)]),
            TOTAL=f(act.T),
            UU2=f([[s == p for s in supp] for p in self.pairs]),
            UUT=f([act[:, i] & act[:, j] for i, j in self.pairs]),
            UUU3=f([[s == t for s in supp] for t in self.triples]) if k >= 3 else np.zeros((0, P)),
            UUUT=f([act[:, i] & act[:, j] & act[:, l] for i, j, l in self.triples]) if k >= 3 else np.zeros((0, P)),
            FULL=f([[s == S for s in supp] for S in self.supports]),
            ORDER=f([ns == r for r in range(1, min(k, int(a.sum(1).max())) + 1)]),
            PCEDEG=f([a.sum(1) == d for d in range(1, int(a.sum(1).max()) + 1)]),
            LIN=f([(ns == 1) & (a[:, i] == 1) for i in range(k)]),
            NLM=f([(ns == 1) & (a[:, i] >= 2) for i in range(k)]),
            SELF=f([a[:, i] >= 2 for i in range(k)]),
            MLINI=f([(a[:, i] == 1) & (ns >= 2) & (mx == 1) for i in range(k)]),
            NLMIXI=f([(a[:, i] >= 1) & (ns >= 2) & (mx >= 2) for i in range(k)]),
        )
        self.POW = f([(a[:, i] >= 2) & (a[:, j] >= 1) for i in range(k) for j in range(k) if i != j])
        self.mask = dict(MLIN=(mx == 1), NONMLIN=(mx >= 2), MIX=(ns >= 2), ALL=np.ones(P, bool))
        # degree-weighted complexities (P07) and partition labels (P12)
        self.excess_order = {p: (ns - 1.0) ** p for p in (1, 2)}
        self.excess_power = {p: (np.maximum(a - 1, 0) ** p).sum(1).astype(float) for p in (1, 2)}
        self.partition = [tuple(sorted(r[r > 0], reverse=True)) for r in a]
        self.part_ids = sorted(set(self.partition))
        self.PART = f([[pp == q for pp in self.partition] for q in self.part_ids])
        self.cost = {(eta, 0): ns + eta * np.maximum(a - 1, 0).sum(1) for eta in (.5, 1., 2.)}
        self.psi = xbasis                         # m x r orthonormal over the X panel, psi[:,0] = 1


def xbasis(Xs, quadratic=True):
    """Blind orthonormal X-row basis over the panel: constant, centred linear and
    centred squared standardised columns, Gram-Schmidt so that mean(psi_j psi_l) = delta."""
    Xs = np.asarray(Xs, float); m = len(Xs)
    cols = [np.ones(m)] + [Xs[:, j] - Xs[:, j].mean() for j in range(Xs.shape[1])]
    if quadratic:
        cols += [Xs[:, j] ** 2 - (Xs[:, j] ** 2).mean() for j in range(Xs.shape[1])]
    B = np.column_stack(cols)
    Q, Rr = np.linalg.qr(B)
    keep = np.abs(np.diag(Rr)) > 1e-8 * np.abs(Rr[0, 0])
    Q = Q[:, keep] * np.sqrt(m)
    if Q[0, 0] < 0: Q[:, 0] *= -1
    return Q


def features(C, S):
    """C: (P, n_anchor, m) rotated coefficients including the constant row 0."""
    C = C[1:]; P, na, m = C.shape
    E = C * C                                    # term energy per anchor and x
    Ex = E.sum(1) / na                           # P x m conditional (anchor-summed / n_anchor)
    e = Ex.mean(1)                               # P   global conditional energy
    cbar = C.mean(2)                             # P x na  coefficient of m(U) = E_X f
    emean = (cbar ** 2).sum(1) / na
    emod = np.maximum(e - emean, 0.0)
    G = np.einsum("pam,mj->paj", C, S.psi) / m   # coefficient projection on X basis
    ecoup = (G ** 2).sum(1) / na                 # P x r
    F = {}
    Vlat = float(e.sum()); F["V_lat"] = Vlat
    F["V_lat_x"] = Ex.sum(0)
    for b, M in S.M.items():
        F[b] = M @ e
    for b in ("MAIN", "TOTAL", "UU2", "UUT", "FULL"):
        F["C" + b] = S.M[b] @ Ex                 # block x m conditional
    F["MALL"] = S.M["FULL"] @ emean; F["XALL"] = S.M["FULL"] @ emod
    F["MMAIN"] = S.M["MAIN"] @ emean; F["XMAIN"] = S.M["MAIN"] @ emod
    F["MTOTAL"] = S.M["TOTAL"] @ emean; F["XTOTAL"] = S.M["TOTAL"] @ emod
    F["MODROLE"] = np.column_stack([F["MTOTAL"], F["XTOTAL"]])
    F["PCEALL"] = e; F["CPCEALL"] = Ex
    F["POWPAIR"] = S.POW @ e
    F["PROFILE"] = np.column_stack([F["LIN"], F["NLM"], F["MLINI"], F["NLMIXI"]])
    F["COUPLING"] = S.M["TOTAL"] @ ecoup         # k x r  (j=0: mean action)
    F["COUPLIN"] = S.M["LIN"] @ ecoup            # linear main effect x X basis
    F["XCOUP"] = F["COUPLING"][:, 1:]            # modulation-only coupling
    for name, mk in S.mask.items():
        F[name] = float(e[mk].sum()); F["v_" + name] = e[mk]
    F["PART"] = S.PART @ e
    F["E_excess_order"] = {p: float(e @ w) for p, w in S.excess_order.items()}
    F["E_excess_power"] = {p: float(e @ w) for p, w in S.excess_power.items()}
    F["E_cost"] = {kk: float(e @ w) for kk, w in S.cost.items()}
    F["coef_lin_x"] = C[[i for i in range(P) if S.A[i].sum() == 1 and S.A[i].max() == 1]]  # k x na x m signed
    F["cmean"] = cbar
    return F


def rotation_features(rot, C, S, R, na, m):
    CR = rot.rotate(C, R).reshape(-1, na, m)
    return features(CR, S)
