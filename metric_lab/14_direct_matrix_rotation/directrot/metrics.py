"""Batched metric registry (README 4.3).  Every metric maps the feature dict of n rotations to n losses; smaller = simpler.
Energies are clipped at 0 only after rotation (cross-fitted blocks may be negative; the clipped share is reported by the runner)."""
import itertools
import numpy as np
TINY = 1e-300
cl = lambda E: np.maximum(E, 0)
def nz(E): E = cl(E); return E / (E.sum(-1, keepdims=True) + TINY)
flat = lambda E: E.reshape(len(E), -1)
CS = np.geomspace(.003, .3, 9)

def soft(q, c, n=None): n = n or q.shape[-1]; return (q / (q + c / n)).mean(-1)
def softe(q, c): return (1 - np.exp(-q * q.shape[-1] / c)).mean(-1)
def lq(q, p): return (q ** p).sum(-1) / q.shape[-1] ** (1 - p)
def hoy(q): n = q.shape[-1]; return (1 / np.sqrt((q * q).sum(-1) + TINY) - 1) / (np.sqrt(n) - 1) if n > 1 else np.zeros(q.shape[:-1])
def ent(q): n = q.shape[-1]; return -(q * np.log(q + TINY)).sum(-1) / np.log(n) if n > 1 else np.zeros(q.shape[:-1])
def tail(q, r): return 1 - np.sort(q, -1)[..., ::-1][..., :r].sum(-1) if q.shape[-1] > r else np.zeros(q.shape[:-1])
def logsum(q, c): n = q.shape[-1]; return np.log1p(q * n / c).mean(-1) / np.log1p(1 / c)
def multi(q): return np.mean([soft(q, c) for c in CS], 0)
def ceil(f): return lambda q: tail(q, int(np.ceil(f * q.shape[-1])))

G = {**{f"S{c:g}": (lambda q, c=c: soft(q, c)) for c in (.003, .01, .03, .1, .3)}, **{f"E{c:g}": (lambda q, c=c: softe(q, c)) for c in (.01, .03, .1)}, **{f"Q{p:g}": (lambda q, p=p: lq(q, p)) for p in (.1, .25, .5)},
     "HOY": hoy, "ENT": ent, "T1": lambda q: tail(q, 1), "T25": ceil(.25), "T50": ceil(.5), "L.01": lambda q: logsum(q, .01), "L.1": lambda q: logsum(q, .1), "MS": multi}
RC = {k: G[k] for k in ("S0.01", "S0.03", "S0.1", "Q0.1", "Q0.25", "Q0.5", "HOY", "ENT", "T1")}
def group(E, f, a):
    """E: (n, groups, cells); each group normalised, weighted by mass^a"""
    E = cl(E); m = E.sum(-1); ok = m > 1e-12 * m.max(-1, keepdims=True); w = np.where(ok, np.where(ok, m, 1) ** a, 0); return (w * f(nz(E))).sum(-1) / w.sum(-1)
def rowsp(E, a, q, eps=1e-4): E = cl(E); s = E.sum(-1); sh = s / (s.sum(-1, keepdims=True) + TINY); w = sh ** a; return (w * ((E / (s[..., None] + TINY) + eps) ** q).mean(-1)).sum(-1) / w.sum(-1)
def tri(U, d=0): i, j = np.triu_indices(U.shape[-1], d); return U[:, i, j]
def uuq(U): U = cl(U); return U / (U.sum((-1, -2), keepdims=True) + TINY)
def diag(U): return np.einsum("nii->ni", U)
def off(B):                                                                              # (n, J, k, k) signed matrices
    e = (B ** 2).sum((-1, -2)); d = (np.einsum("njii->nji", B) ** 2).sum(-1); return e, d
def overlap(E): r = np.sqrt(nz(E)); C = np.einsum("nia,nja->nij", r, r); k = C.shape[-1]; return (C.sum((-1, -2)) - np.trace(C, axis1=-2, axis2=-1)) / (k * (k - 1))
def sl0(q, e): return (q / (q + e * e)).sum(-1)
def swap(E): return np.swapaxes(E, 1, 2)


def registry():
    M = {}; add = lambda n, f, *need: M.__setitem__(n, (f, need))
    for b in ("UX", "UC"):
        for n, f in G.items(): add(f"{b}.GL.{n}", lambda F, b=b, f=f: f(nz(flat(F[b]))), b)
        for a in (0, .5, 1):
            for n, f in RC.items():
                add(f"{b}.ROW{a}.{n}", lambda F, b=b, f=f, a=a: group(F[b], f, a), b); add(f"{b}.COL{a}.{n}", lambda F, b=b, f=f, a=a: group(swap(F[b]), f, a), b)
        add(f"{b}.PROF", lambda F, b=b: overlap(F[b]), b); add(f"{b}.RWGL", lambda F, b=b: .75 * group(F[b], G["S0.03"], 1) + .25 * G["S0.03"](nz(flat(F[b]))), b)
        add(f"{b}.ROWSP", lambda F, b=b: rowsp(F[b], .5, .1), b)
    for j, b in (("JX", "UX"), ("JCx", "UC")):
        add(f"JD.{b}.all", lambda F, j=j: (lambda e, d: 1 - d.sum(-1) / e.sum(-1))(*off(F[j])), j); add(f"JD.{b}.eq", lambda F, j=j: (lambda e, d: (1 - d / (e + TINY)).mean(-1))(*off(F[j])), j)
    add("JD.HB.all", lambda F: (lambda e, d: 1 - d.sum(-1) / e.sum(-1))(*off(F["HB"])), "HB"); add("JD.HB.anti", lambda F: (lambda e, d: d.sum(-1) / e.sum(-1))(*off(F["HB"])), "HB")
    M1X = lambda F: np.concatenate([F["UM"][..., None], F["UX"]], -1); add("UMX.RWGL", lambda F: .75 * group(M1X(F), G["S0.03"], 1) + .25 * G["S0.03"](nz(flat(M1X(F)))), "UM", "UX"); add("UM.GL.S0.03", lambda F: G["S0.03"](nz(F["UM"])), "UM")
    for b in ("UU", "UUm"):
        for n, f in G.items(): add(f"{b}.GL.{n}", lambda F, b=b, f=f: f(nz(tri(F[b] * (2 - np.eye(F[b].shape[-1]))))), b)
        add(f"{b}.selfshare", lambda F, b=b: diag(uuq(F[b])).sum(-1), b); add(f"{b}.mixshare", lambda F, b=b: 1 - diag(uuq(F[b])).sum(-1), b)
        for c in (.003, .01, .03, .1):
            add(f"{b}.SELF.S{c:g}", lambda F, b=b, c=c: soft(diag(uuq(F[b])), c, F[b].shape[-1] ** 2), b); add(f"{b}.MIX.S{c:g}", lambda F, b=b, c=c: soft(tri(uuq(F[b]), 1), c, F[b].shape[-1] ** 2), b)
        for n in ("S0.03", "Q0.1", "HOY", "ENT"): add(f"{b}.ROW.5.{n}", lambda F, b=b, f=G[n]: group(F[b], f, .5), b)
    for d in (.001, .01, .1): add(f"RELSELF.{d:g}", lambda F, d=d: (lambda u, g: (u / (u + d * g + TINY)).mean(-1))(cl(diag(F["UU"])), cl(F["U"])), "UU", "U")
    def u3(F):
        E = cl(F["UUU"]); k = E.shape[-1]; i = np.arange(k); s = E[:, i, i, i].sum(-1); t = E.sum((1, 2, 3)) + TINY; two = 3 * (np.einsum("niij->n", E) - s); return s / t, two / t, 1 - (s + two) / t
    add("UUU.selfshare", lambda F: u3(F)[0], "UUU"); add("UUU.two", lambda F: u3(F)[1], "UUU"); add("UUU.nonmultilin", lambda F: 1 - u3(F)[2], "UUU"); add("UUU.mix", lambda F: 1 - u3(F)[0], "UUU")
    for c in (.01, .03): add(f"UUU.GL.S{c:g}", lambda F, c=c: soft(nz(flat(F["UUU"])), c), "UUU")
    for e in (.01, .03, .05): add(f"SL0.UXUU.e{e:g}", lambda F, e=e: sl0(nz(flat(F["UX"])), e) + sl0(tri(uuq(F["UU"])), e), "UX", "UU")
    get = lambda n: M[n][0]
    xc = ("UX.RWGL", "UX.GL.S0.03", "UX.COL0.S0.03", "UX.GL.Q0.1", "UC.RWGL", "UC.GL.S0.03", "UMX.RWGL", "JD.UX.eq", "JD.UC.eq"); uc = ("UU.SELF.S0.01", "UU.MIX.S0.01", "UU.GL.S0.03", "UU.selfshare", "RELSELF.0.01", "JD.HB.all", "UUm.SELF.S0.01")
    for a, b in itertools.product(xc, uc):
        need = tuple(dict.fromkeys(M[a][1] + M[b][1]))
        for w in (.25, .5, .75): add(f"F{w:g}[{a}|{b}]", lambda F, a=get(a), b=get(b), w=w: w * a(F) + (1 - w) * b(F), *need)
        add(f"FC[{a}|{b}]", lambda F, a=get(a), b=get(b): (a(F) + F["curv"] * b(F)) / (1 + F["curv"]), *need); add(f"FZ[{a}|{b}]", ("z", (a, b)), *need)
    M["_A"] = (get("UX.ROWSP"), ("UX",)); add("Fz.A+B+C", ("z", ("UX.ROWSP", "UX.GL.HOY", "UU.selfshare")), "UX", "UU"); del M["_A"]
    for t in (("UX.RWGL", "UU.SELF.S0.01", "UX.PROF"), ("UX.RWGL", "UU.GL.S0.03", "JD.UX.eq"), ("UC.RWGL", "UU.SELF.S0.01", "JD.UC.eq"), ("UX.RWGL", "UX.COL0.S0.03", "UU.SELF.S0.01")): add(f"F3[{'|'.join(t)}]", lambda F, fs=[get(x) for x in t]: sum(f(F) for f in fs) / 3, *dict.fromkeys(sum((M[x][1] for x in t), ()))); add(f"FZ3[{'|'.join(t)}]", ("z", t), *dict.fromkeys(sum((M[x][1] for x in t), ())))
    return M


def core_registry():
    """Waves C, D, F, G: one compact registry shared by all estimators.
    loss = first-order simplicity + w * normal-curvature simplicity + v * ZI.     ZI = sum_i H(U_i) (marginal entropies of U = R V, nats), which equals
    the mutual information between the axes up to a constant.  Ids containing 'ZI' use the distribution of Z and are reported as a separate lane."""
    A = registry(); M = {}; zi = lambda F: (F["ZH"] + F["ZS"]).sum(-1); un = lambda F: tri(F["UN"] * (2 - np.eye(F["UN"].shape[-1])))
    X = {x: A[x] for x in ("UX.RWGL", "UX.GL.S0.03", "UX.GL.HOY", "UMX.RWGL", "UC.RWGL")}; N = {f"UN.GL.{g}": (lambda F, f=G[g]: f(nz(un(F)))) for g in ("S0.03", "HOY")}; N["UN.mixshare"] = lambda F: 1 - diag(uuq(F["UN"])).sum(-1); V = (0, .3, 1, 3, 10)
    def put(n, f, need):
        for v in V: M[n + (f"+{v:g}ZI" if v else "")] = ((lambda F, v=v: f(F) + v * zi(F)) if v else f, tuple(need) + (("ZH", "ZS") if v else ()))
    for x, (f, need) in X.items():
        put(x, f, need); fc = A.get(f"FC[{x}|UU.GL.S0.03]")
        if fc: put(f"FC[{x}|UU.GL.S0.03]", *fc)
        for n, g in N.items():
            for w in (.3, 1): put(f"{x}+{w:g}{n}", lambda F, f=f, g=g, w=w: f(F) + w * g(F), need + ("UN",))
    for n, g in N.items(): put(n, g, ("UN",))
    M["ZI"] = (zi, ("ZH", "ZS")); M["ZI.kurt"] = (lambda F: -(F["ZK"] ** 2).sum(-1), ("ZK",)); M["ZT.sum"] = (lambda F: (F["ZT"] ** 2 * (1 - np.eye(F["ZT"].shape[-1]))).sum((-1, -2)), ("ZT",))
    for n in ("UX.COL1.HOY", "JD.UX.eq", "SL0.UXUU.e0.03", "FC[UX.COL0.S0.03|UU.GL.S0.03]", "F0.75[UX.RWGL|UU.GL.S0.03]", "FC[UX.RWGL|UU.SELF.S0.01]", "UU.GL.S0.03", "UU.mixshare", "FC[UX.RWGL|UUm.SELF.S0.01]"): M[n] = A[n]
    jd = lambda F: (lambda e, d: 1 - d.sum(-1) / e.sum(-1))(*off(F["PD"])); M["PD.JD"] = (jd, ("PD",))
    for w in (.3, 1): put(f"UX.RWGL+0.3UN.GL.S0.03+{w:g}PD.JD", lambda F, w=w: X["UX.RWGL"][0](F) + .3 * N["UN.GL.S0.03"](F) + w * jd(F), ("UX", "UN", "PD"))
    return M


def pce_registry():
    """DM-E: value of the penalised prediction problem itself (predictive_complexity), alone and with ZI"""
    from .predictive_complexity import LAM
    M = {}; zi = lambda F: (F["ZH"] + F["ZS"]).sum(-1)
    for t in ("el", "gr"):
        for l in LAM:
            b = f"E{t}{l:g}"
            for v in (0, .03, .1, .3, 1): M[b + (f"+{v:g}ZI" if v else "")] = (lambda F, b=b, v=v: F[b] + (v * zi(F) if v else 0), (b,) + (("ZH", "ZS") if v else ()))
    return M


def adaptive_registry():
    """DM-G round 2: blind reliability weights, identical rule for every model.
    rho = squared cosine between the all-trial and the cross-half normal-curvature kernels (0: no reproducible normal curvature);
    rz  = range of the marginal-entropy function of Z over directions / 0.05 nats, capped at 1 (0: Gaussian Z, no distributional information)."""
    C = core_registry(); M = {}; zi = lambda F: (F["ZH"] + F["ZS"]).sum(-1); un = lambda f: (lambda F: f(nz(tri(F["UN"] * (2 - np.eye(F["UN"].shape[-1]))))))
    X = {"UX.RWGL": C["UX.RWGL"], "log(UX.RWGL)": (lambda F, f=C["UX.RWGL"][0]: np.log(f(F)), ("UX",)), "FC[UX.RWGL|UU.GL.S0.03]": C["FC[UX.RWGL|UU.GL.S0.03]"], "UX.GL.HOY": C["UX.GL.HOY"]}
    for (x, (f, d)), (n, g), a, b, w in itertools.product(X.items(), (("UN.GL.S0.03", un(G["S0.03"])), ("UN.GL.HOY", un(G["HOY"]))), (0, .3, 1), (0, .3, 1, 3), ("", "rz*")):
        if (a == 0 and n != "UN.GL.HOY") or (b == 0 and w): continue
        M[x + (f"+{a:g}rho*{n}" if a else "") + (f"+{b:g}{w}ZI" if b else "")] = (lambda F, f=f, g=g, a=a, b=b, w=w: f(F) + (a * F["rho"] * g(F) if a else 0) + (b * (F["rz"] if w else 1) * zi(F) if b else 0), d + (("UN",) if a else ()) + (("ZH", "ZS") if b else ()))
    return M


FROZEN = ("FC[UX.RWGL|UU.GL.S0.03]+1rho*UN.GL.S0.03+0.3ZI", "FC[UX.RWGL|UU.GL.S0.03]+0.3ZI", "FC[UX.RWGL|UU.GL.S0.03]+1rz*ZI", "FC[UX.RWGL|UU.GL.S0.03]")


def frozen_registry():
    """The DMG03 winner and its ablations, fixed before any subject resampling (no re-selection)."""
    A = adaptive_registry(); return {m: A[m] for m in FROZEN}


REG = {"frozen": frozen_registry, "adapt": adaptive_registry, "full": registry, "core": core_registry, "pce": pce_registry}


class Bound:
    """Registry bound to one State: resolves availability and the fixed 200-rotation Haar calibration of z-scored fusions."""
    def __init__(self, reg, feat, curv, haar, state=None):
        self.scal = {"rho": 1.} | {q: float(state[q]) for q in ("rho", "rz") if state is not None and q in state}
        self.state = state                                                                   # raw tensors: enables the incremental Givens search
        self.reg, self.feat, self.curv = reg, feat, curv; F = self.F(haar); self.ids = [m for m, (f, need) in reg.items() if all(b in F for b in need)]; self.z = {}
        for m in self.ids:
            f = reg[m][0]
            if isinstance(f, tuple):
                for c in f[1]:
                    if c not in self.z: v = reg[c][0](F); self.z[c] = (float(np.median(v)), float(v.std()))
        self.haar_vals = {m: self.eval(m, F) for m in self.ids}
    def F(self, R, need=None): F = self.feat(R, need); F["curv"] = self.curv; F["n"] = len(R); F.update(self.scal); return F
    def groups(self):
        """metric indices grouped by the blocks they need (so a candidate batch never computes unused blocks)"""
        g = {}
        for i, m in enumerate(self.ids): g.setdefault(tuple(sorted(self.reg[m][1])), []).append(i)
        return g
    def eval(self, m, F):
        f = self.reg[m][0]
        if not isinstance(f, tuple): return f(F)
        return sum((self.reg[c][0](F) - self.z[c][0]) / self.z[c][1] for c in f[1] if self.z[c][1] > 1e-9) + np.zeros(F["n"])
