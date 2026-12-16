"""Fixed objectives over covariances of signed derivatives."""
from common import np
from directrot import latent_distribution as zi, metrics as dm
from structure_metrics import REG, Features
from wave4_2 import metrics as legacy


UU01 = "UU.global.soft.0.01"
UU03 = "UU.global.soft.0.03"
RWGL = "UX.RWGL"
FC = "FC[UX.RWGL|UU.GL.S0.03]"
WITH_ZI = FC + "+0.3ZI"
ORACLE_IDS = (
    "ADAPT.0.1[UX.col.a0.soft.0.03+UU.self.soft.0.01]",
    "ADAPT.0.1[UX.global.soft.0.03+UU.self.soft.0.01]",
    "F.0.5[UX.global.soft.0.03+UU.self.soft.0.01]",
    "F.0.75[UX.global.soft.0.03+UU.self.soft.0.01]",
    "L03|POOL.lq.1", "L03|POOL.lq.25", "L03|SL0.UXUU.e0.01", "L03|SL0.UXUU.e0.03",
)
IDS = (UU01, UU03, RWGL, FC, WITH_ZI, *ORACLE_IDS)
DM = dm.core_registry()
DM_PATH = "Lab14 directrot/metrics.py"
HIST = "Lab12 structure_metrics.py"
L03 = "Lab03 s9curves/metrics152.py"


def registry():
    return [dict(metric=m, family=f, source=s, formula=desc, components=n) for m, f, s, desc, n in (
        (UU01, "M1", HIST, "S_.01 over full k*k UU", 1),
        (UU03, "M1", HIST, "S_.03 over full k*k UU", 1),
        (RWGL, "M2", DM_PATH, ".75 energy-weighted row S_.03 + .25 global S_.03", 1),
        (FC, "M3", DM_PATH, "(RWGL+w*UUtri2.S_.03)/(1+w), w=trace(K_UU)/(trace(K_UU)+trace(K_G))", 2),
        (WITH_ZI, "M4", DM_PATH+" and directrot/latent_distribution.py", "FC + .3*sum estimated projected marginal entropy, nats", 3),
        *[(m, "M5", HIST, "(UX score+w*UU self S_.01)/(1+w), w=UU/(UU+.1*G)", 2)
          for m in ORACLE_IDS[:2]],
        *[(m, "M5", HIST, "fixed convex combination of UX.global.S_.03 and UU.self.S_.01", 2)
          for m in ORACLE_IDS[2:4]],
        *[(m, "M5", L03, "lq sum on pooled undoubled upper-triangle UU and all UX", 2)
          for m in ORACLE_IDS[4:6]],
        *[(m, "M5 / M3 control", L03, "sum of block-normalized q/(q+eps^2); UU full divisor, undoubled upper-triangle at score", 2)
          for m in ORACLE_IDS[6:]],
    )]


def trace(b):
    return float(np.trace(b, axis1=-2, axis2=-1).sum())


def batch_uu(Q, moment):
    k = Q.shape[-1]
    A = (Q[:, :, None, :, None] * Q[:, None, :, None, :]).reshape(-1, k * k, k * k)
    return np.maximum(((A @ moment[0]) * A).sum(-1).reshape(-1, k, k), 0)


def batch_ux(Q, moment):
    return np.maximum(((Q[:, None] @ moment[None]) * Q[:, None]).sum(-1).transpose(0, 2, 1), 0)


def norm(x, axis=-1):
    return x / (x.sum(axis=axis, keepdims=True) + 1e-300)


def score(block, c, axis=-1, norm_size=None):
    n = norm_size or block.shape[axis]
    return (block / (block + c / n)).mean(axis)


class Objectives:
    def __init__(self, blocks, latent=None, common=False):
        self.blocks = blocks
        self.latent = latent
        self.ux_key = "UX_COMMON" if common else "UX"
        self.uu_key = "UU_IN" if common else "UU"
        self.curvature = trace(blocks["UU"])
        self.gradient = trace(blocks["G"])
        self.w = self.curvature / (self.curvature + self.gradient + 1e-300)
        self.adaptive = self.curvature / (self.curvature + .1 * self.gradient + 1e-300)

    def measure(self, mid, rotations):
        Q = np.asarray(rotations, dtype=float)
        k = Q.shape[-1]
        single = Q.ndim == 2
        Q = Q.reshape(-1, k, k)
        r = self.batch(mid, Q)
        return float(r[0]) if single else r

    def batch(self, mid, Q):
        def uu():
            return batch_uu(Q, self.blocks[self.uu_key])
        if mid in (UU01, UU03):
            if self.curvature <= 1e-14:
                return np.full(len(Q), np.nan)
            return score(norm(uu().reshape(len(Q), -1)), .01 if mid == UU01 else .03)
        if self.ux_key not in self.blocks or trace(self.blocks[self.ux_key]) <= 1e-14:
            return np.full(len(Q), np.nan)
        B = batch_ux(Q, self.blocks[self.ux_key])
        if mid == RWGL:
            return DM[mid][0]({"UX": B})
        A = uu()
        if mid in (FC, WITH_ZI):
            F = {"UX": B, "UU": A, "curv": self.w}
            if mid == WITH_ZI:
                F.update(zi.features(self.latent, Q, {"ZH", "ZS"}.__contains__))
            return DM[mid][0](F)
        if mid in ORACLE_IDS[:4]:
            k = Q.shape[-1]
            q = norm(A.reshape(len(Q), -1))
            self_score = score(q.reshape(-1, k, k).diagonal(axis1=-2, axis2=-1), .01, norm_size=k*k)
            if mid == ORACLE_IDS[0]:
                cols = B.transpose(0, 2, 1)
                active = cols.sum(-1) > 1e-15 * np.maximum(cols.sum((1, 2))[:, None], 1e-300)
                ux = (score(norm(cols), .03) * active).sum(1) / active.sum(1)
            else:
                ux = score(norm(B.reshape(len(Q), -1)), .03)
            if mid in ORACLE_IDS[:2]:
                return (ux + self.adaptive * self_score) / (1 + self.adaptive)
            weight = .5 if mid == ORACLE_IDS[2] else .75
            return weight * ux + (1 - weight) * self_score
        tri = np.triu_indices(Q.shape[-1])
        if mid in ORACLE_IDS[4:6]:
            pooled = norm(np.column_stack((A[:, tri[0], tri[1]], B.reshape(len(Q), -1))))
            return (pooled ** (.1 if mid == ORACLE_IDS[4] else .25)).sum(1)
        eps2 = (.01 if mid == ORACLE_IDS[6] else .03) ** 2
        q_uu = A[:, tri[0], tri[1]] / (A.sum((1, 2))[:, None] + 1e-300)
        q_ux = norm(B.reshape(len(Q), -1))
        return (q_uu / (q_uu + eps2)).sum(1) + (q_ux / (q_ux + eps2)).sum(1)


def check_registry():
    from wave2.optimizers import haar
    rng = np.random.default_rng(1800)
    k = 4
    blocks = {name: x @ x.swapaxes(-2, -1) for name, x in
              (("G", rng.normal(size=(1,k,k))), ("UU", rng.normal(size=(1,k*k,k*k))),
               ("UX", rng.normal(size=(3,k,k))))}
    Q = haar(k, 7, rng)
    model = Objectives(blocks, zi.state(rng.normal(size=(80,k)),31)[0])
    for mid in (UU01, UU03, *ORACLE_IDS[:4]):
        ref = [Features(blocks, q).score(mid) for q in Q]
        np.testing.assert_allclose(model.measure(mid, Q), ref, rtol=1e-12, atol=1e-12)
    for mid in ORACLE_IDS[4:]:
        ref = [legacy.L03[mid.split("|")[1]](f.get("UX"),f.get("UU"),None)
               for f in (Features(blocks,q) for q in Q)]
        np.testing.assert_allclose(model.measure(mid,Q),ref,rtol=1e-12,atol=1e-12)
    for mid in (RWGL, FC, WITH_ZI):
        ref = [DM[mid][0]({"UX": f.get("UX")[None], "UU": f.get("UU")[None], "curv": model.w,
                           **zi.features(model.latent,q[None], {"ZH","ZS"}.__contains__)})[0]
               for f,q in zip((Features(blocks,r) for r in Q), Q)]
        np.testing.assert_allclose(model.measure(mid,Q),ref,rtol=1e-12,atol=1e-12)
