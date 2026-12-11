"""Metric registry (README section 6).  Every loss is minimised; NaN = undefined.

One registry, one implementation and one fixed hyper-parameter set for all 30
models.  IDs are stable strings; the registry is generated from explicit
Cartesian products and written to registry.csv by run.py.
"""
import itertools
import numpy as np

TINY = 1e-300
REL = 1e-12          # a block is "zero" when its sum is below REL * V_lat


# ------------------------------------------------------------------ scalar recipes on q = e / sum(e)
def _q(e, scale):
    e = np.maximum(np.asarray(e, float).ravel(), 0.0); s = e.sum()
    if e.size == 0 or not np.isfinite(s) or s <= REL * max(scale, TINY):
        return None
    return e / s


# Recipes act along the LAST axis of q (rows of a normalised matrix, or a single 1-row block).
def S0(q, c): n = q.shape[-1]; return np.mean(q / (q + c / n), -1)
def S1(q, c): n = q.shape[-1]; return np.mean(1 - np.exp(-q / (c / n)), -1)
def S2(q, p): n = q.shape[-1]; return np.sum(q ** p, -1) / n ** (1 - p)
def S3(q):
    n = q.shape[-1]
    if n < 2: return np.full(q.shape[:-1], np.nan)
    return (1 / np.sqrt(np.sum(q * q, -1)) - 1) / (np.sqrt(n) - 1)
def S4(q):
    n = q.shape[-1]
    if n < 2: return np.full(q.shape[:-1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(q > 0, q * np.log(np.where(q > 0, q, 1.0)), 0.0)
    return -np.sum(t, -1) / np.log(n)
def S5(q, r):
    n = q.shape[-1]; r = int(r)
    if n <= r: return np.full(q.shape[:-1], np.nan)
    return np.sort(q, -1)[..., : n - r].sum(-1)
def S6(q, c): n = q.shape[-1]; return np.mean(np.log1p(q / (c / n)), -1) / np.log1p(1 / c)
C7 = np.logspace(np.log10(.003), np.log10(.3), 9)
def S7(q): return np.mean([S0(q, c) for c in C7], 0)
def S8(q, c): n = q.shape[-1]; return np.mean(q > c / n, -1)

RECIPES = {}
for c in (.003, .01, .03, .1, .3): RECIPES[f"S0c{c}"] = (lambda c: lambda q: S0(q, c))(c)
for c in (.01, .03, .1): RECIPES[f"S1c{c}"] = (lambda c: lambda q: S1(q, c))(c)
for p in (.1, .25, .5): RECIPES[f"S2p{p}"] = (lambda p: lambda q: S2(q, p))(p)
RECIPES["S3"] = S3; RECIPES["S4"] = S4
RECIPES["S5r1"] = lambda q: S5(q, 1)
RECIPES["S5r25"] = lambda q: S5(q, np.ceil(.25 * q.shape[-1]))
RECIPES["S5r50"] = lambda q: S5(q, np.ceil(.5 * q.shape[-1]))
for c in (.01, .1): RECIPES[f"S6c{c}"] = (lambda c: lambda q: S6(q, c))(c)
RECIPES["S7"] = S7
DIAG_RECIPES = {f"S8c{c}": (lambda c: lambda q: S8(q, c))(c) for c in (.01, .03, .1)}
ROWREC = ["S0c0.01", "S0c0.03", "S0c0.1", "S2p0.1", "S2p0.25", "S2p0.5", "S3", "S4", "S5r1"]
FUSEREC = ["S0c0.03", "S2p0.25", "S3"]


def scalar(e, recipe, scale):
    """Recipe on a block (any shape) normalised by its own sum; n = number of cells."""
    q = _q(e, scale)
    if q is None: return np.nan
    f = RECIPES.get(recipe) or DIAG_RECIPES[recipe]
    return float(f(q[None, :])[0])


def rowcol(M, recipe, a, axis, scale):
    """Row (axis=0: loop over rows) or column loss: sum_j mass_j^a sparse(e_j) / sum mass_j^a."""
    M = np.maximum(np.asarray(M, float), 0.0)
    if axis == 1: M = M.T
    mass = M.sum(1); tot = mass.sum()
    if M.shape[1] < 2 or tot <= REL * max(scale, TINY): return np.nan
    act = mass > REL * tot
    vals = RECIPES[recipe](M[act] / mass[act, None])
    w = mass[act] ** a
    if not np.all(np.isfinite(vals)): return np.nan
    return float(np.sum(w * vals) / np.sum(w))


def share(x, F):
    V = F["V_lat"]
    return np.nan if V <= TINY else float(np.sum(x) / V)


def soft_support(v, F, c):
    """Soft-L0 of a target vector normalised by the WHOLE latent energy (not renormalised)."""
    V = F["V_lat"]
    if V <= TINY: return np.nan
    v = np.asarray(v, float).ravel() / V; n = v.size
    return float(np.mean(v / (v + c / n)))


def offdiag(Ms):
    """Joint diagonalisation loss: sum squared off-diagonals / sum squared Frobenius."""
    num = den = 0.0
    for M in Ms:
        d = np.sum(M * M); num += d - np.sum(np.diag(M) ** 2); den += d
    return np.nan if den <= TINY else float(num / den)


# ------------------------------------------------------------------ registry
GLOBAL_BLOCKS = ["MAIN", "TOTAL", "UU2", "UUT", "UUU3", "UUUT", "FULL", "MALL", "XALL",
                 "CMAIN", "CTOTAL", "CUU2", "CUUT", "CFULL", "PCEALL", "CPCEALL",
                 "SELF", "NLM", "POWPAIR", "PROFILE", "COUPLING", "COUPLIN", "XCOUP", "MODROLE", "PART"]
MATRIX_BLOCKS = ["CMAIN", "CTOTAL", "CUU2", "CUUT", "CFULL", "COUPLING", "COUPLIN", "XCOUP", "PROFILE", "MODROLE"]


class Registry:
    def __init__(self):
        self.f = {}; self.meta = {}
        self._build()

    def add(self, mid, fn, family, **meta):
        assert mid not in self.f, mid
        self.f[mid] = fn; self.meta[mid] = dict(family=family, **meta)

    def _build(self):
        add = self.add
        for b in GLOBAL_BLOCKS:
            for r in list(RECIPES) + list(DIAG_RECIPES):
                add(f"S.GL.{b}.{r}", (lambda b, r: lambda F: scalar(F[b], r, F["V_lat"]))(b, r),
                    "S-global", block=b, recipe=r, diagnostic=r.startswith("S8"))
        for b in MATRIX_BLOCKS:
            for ax, nm in ((0, "ROW"), (1, "COL")):
                for a in (0, .5, 1):
                    for r in ROWREC:
                        add(f"S.{nm}.{b}.a{a}.{r}",
                            (lambda b, r, a, ax: lambda F: rowcol(F[b], r, a, ax, F["V_lat"]))(b, r, a, ax),
                            "S-rowcol", block=b, recipe=r, a=a, axis=nm)
        # ORDER (S) and share-type PCE metrics (P03-P07, P10)
        add("S.ORDER.ge2", lambda F: share(F["ORDER"][1:], F), "S-order")
        add("S.ORDER.ge3", lambda F: share(F["ORDER"][2:], F), "S-order")
        add("S.ORDER.mean", lambda F: share(F["ORDER"] * np.arange(1, len(F["ORDER"]) + 1), F), "S-order")
        for p in (1, 2):
            add(f"S.ORDER.excess.p{p}", (lambda p: lambda F: F["E_excess_order"][p] / F["V_lat"] if F["V_lat"] > TINY else np.nan)(p), "S-order")
            add(f"P07.excesspow.p{p}", (lambda p: lambda F: F["E_excess_power"][p] / F["V_lat"] if F["V_lat"] > TINY else np.nan)(p), "P07")
        for eta in (.5, 1., 2.):
            add(f"P13.cost.eta{eta}", (lambda eta: lambda F: F["E_cost"][(eta, 0)] / F["V_lat"] if F["V_lat"] > TINY else np.nan)(eta), "P13")
        add("P03.SELF.share", lambda F: share(F["SELF"], F), "P03")
        add("P03.NONMLIN.share", lambda F: share(F["NONMLIN"], F), "P03")
        add("P04.NLM.share", lambda F: share(F["NLM"], F), "P04")
        add("P06.MIX.share", lambda F: share(F["MIX"], F), "P06")
        add("P06.POWPAIR.share", lambda F: share(F["POWPAIR"], F), "P06")
        for c in (.003, .01, .03, .1):
            add(f"P03.SELF.soft.c{c}", (lambda c: lambda F: soft_support(F["SELF"], F, c))(c), "P03")
            add(f"P04.NLM.soft.c{c}", (lambda c: lambda F: soft_support(F["NLM"], F, c))(c), "P04")
            add(f"P05.NONMLIN.soft.c{c}", (lambda c: lambda F: soft_support(F["v_NONMLIN"], F, c))(c), "P05")
            add(f"P06.MIX.soft.c{c}", (lambda c: lambda F: soft_support(F["v_MIX"], F, c))(c), "P06")
        for d in (.001, .01, .1):
            add(f"P04.NLMrel.d{d}", (lambda d: lambda F: float(np.mean(F["NLM"] / (F["TOTAL"] + d * F["V_lat"]))))(d), "P04")
            add(f"P04.SELFrel.d{d}", (lambda d: lambda F: float(np.mean(F["SELF"] / (F["TOTAL"] + d * F["V_lat"]))))(d), "P04")
            add(f"P10.rel.main.d{d}", (lambda d: lambda F: float(np.mean(F["NLM"] / (F["LIN"] + F["NLM"] + d * F["V_lat"]))))(d), "P10")
            add(f"P10.rel.all.d{d}", (lambda d: lambda F: float(np.mean(F["SELF"] / (F["LIN"] + F["SELF"] + d * F["V_lat"]))))(d), "P10")
        for r in FUSEREC:
            add(f"P05.MLINinner.{r}", (lambda r: lambda F: scalar(F["v_MLIN"], r, F["V_lat"]))(r), "P05")
            add(f"P05.NONMLINinner.{r}", (lambda r: lambda F: scalar(F["v_NONMLIN"], r, F["V_lat"]))(r), "P05")
            add(f"P06.MIXinner.{r}", (lambda r: lambda F: scalar(F["v_MIX"], r, F["V_lat"]))(r), "P06")
        # C10 joint diagonalisation of signed linear coefficient functions
        def c10(F, which):
            L = F["coef_lin_x"]                 # k x na x m
            k, na, m = L.shape
            mean = L.mean(2); dev = L - mean[:, :, None]
            Mm = np.einsum("ia,ja->ij", mean, mean) / na
            Mc = np.einsum("iam,jam->ij", dev, dev) / (na * m)
            Mr = np.einsum("iam,jam->ij", L, L) / (na * m)
            return offdiag({"raw": [Mr], "mean": [Mm], "mod": [Mc], "joint": [Mm, Mc]}[which])
        for w in ("raw", "mean", "mod", "joint"):
            add(f"C10.lin.{w}", (lambda w: lambda F: c10(F, w))(w), "C10")
        # C05: interaction share per x, then mean / min
        add("C05.int.mean", lambda F: float(np.mean(1 - F["CMAIN"].sum(0) / np.maximum(F["V_lat_x"], TINY))), "C05")
        # C09 profile overlap (cosine) between axes on conditional main effects
        def c09(F, b, wmode):
            M = F[b]; mass = M.sum(1); act = mass > REL * mass.sum()
            if act.sum() < 2: return np.nan
            P = M[act] / np.linalg.norm(M[act], axis=1, keepdims=True); ms = mass[act]
            num = den = 0.0
            for i, j in itertools.combinations(range(len(P)), 2):
                w = 1.0 if wmode == "eq" else np.sqrt(ms[i] * ms[j]); num += w * float(P[i] @ P[j]); den += w
            return num / den
        for b in ("CMAIN", "CTOTAL", "COUPLING", "XCOUP"):
            for wm in ("eq", "sqrt"):
                add(f"C09.cos.{b}.{wm}", (lambda b, wm: lambda F: c09(F, b, wm))(b, wm), "C09")
        # C12 mean vs modulation role mixture
        for lam in (.25, .5, .75):
            add(f"C12.MX.lam{lam}", (lambda lam: lambda F: lam * scalar(F["MALL"], "S0c0.03", F["V_lat"]) +
                                     (1 - lam) * scalar(F["XALL"], "S0c0.03", F["V_lat"]))(lam), "C12")
        add("C12.MX.adaptive", lambda F: (lambda w: (1 - w) * scalar(F["MALL"], "S0c0.03", F["V_lat"]) +
                                          w * scalar(F["XALL"], "S0c0.03", F["V_lat"]))(F["XALL"].sum() / max(F["V_lat"], TINY)), "C12")
        # block fusions (S BLOCK-FUSE)
        pairs = [("CMAIN", "CUU2"), ("CTOTAL", "CUUT"), ("XALL", "MALL"), ("COUPLING", "SELF"),
                 ("CMAIN", "SELF"), ("FULL", "SELF"), ("MAIN", "UU2"), ("TOTAL", "UUT")]
        for b1, b2 in pairs:
            for w in (.25, .5, .75):
                for r in FUSEREC:
                    add(f"S.BF.{b1}+{b2}.w{w}.{r}",
                        (lambda b1, b2, w, r: lambda F: w * scalar(F[b1], r, F["V_lat"]) + (1 - w) * scalar(F[b2], r, F["V_lat"]))(b1, b2, w, r),
                        "S-blockfuse")
        self.atomic = list(self.f)
        # ------------------------------------------------ F-series: 14 cores
        self.CORES = ["S.GL.FULL.S0c0.03", "S.GL.COUPLING.S0c0.03", "S.GL.UUT.S0c0.03",
                      "S.ROW.CMAIN.a0.5.S0c0.03", "S.COL.CTOTAL.a0.S0c0.03", "S.COL.CMAIN.a0.S0c0.03",
                      "S.COL.CUUT.a0.S0c0.03", "C12.MX.lam0.5", "S.GL.PCEALL.S0c0.03", "P03.SELF.share",
                      "P03.SELF.soft.c0.01", "P03.NONMLIN.share", "S.ROW.COUPLING.a0.5.S0c0.03", "P10.rel.all.d0.01"]
        for c in self.CORES: assert c in self.f, c
        for a, b in itertools.combinations(self.CORES, 2):
            for lam in (.25, .5, .75):
                fa, fb = self.f[a], self.f[b]
                add(f"F.pair[{a}|{b}].l{lam}", (lambda fa, fb, lam: lambda F: lam * fa(F) + (1 - lam) * fb(F))(fa, fb, lam), "F-pair")
        groups = {"FULL+SELF+NONMLIN": ["S.GL.FULL.S0c0.03", "P03.SELF.share", "P03.NONMLIN.share"],
                  "CMAIN+CTOTAL+SELF": ["S.ROW.CMAIN.a0.5.S0c0.03", "S.COL.CTOTAL.a0.S0c0.03", "P03.SELF.share"],
                  "MALL+XALL+SELF": ["S.GL.MALL.S0c0.03", "S.GL.XALL.S0c0.03", "P03.SELF.share"],
                  "COUPLING+SELF+UUT": ["S.GL.COUPLING.S0c0.03", "P03.SELF.share", "S.GL.UUT.S0c0.03"],
                  "CMAIN+COUPLING+PCE+SELF": ["S.ROW.CMAIN.a0.5.S0c0.03", "S.GL.COUPLING.S0c0.03", "S.GL.PCEALL.S0c0.03", "P03.SELF.share"],
                  "MROLE+XROLE+SELF+MIX": ["S.ROW.MODROLE.a0.5.S0c0.03", "S.GL.XALL.S0c0.03", "P03.SELF.share", "P06.MIX.soft.c0.01"]}
        for g, ids in groups.items():
            fs = [self.f[i] for i in ids]
            add(f"F.multi[{g}].eq", (lambda fs: lambda F: float(np.mean([f(F) for f in fs])))(fs), "F-multi")
            if len(ids) == 3:
                for rot in range(3):
                    w = np.roll([.5, .25, .25], rot)
                    add(f"F.multi[{g}].w{rot}", (lambda fs, w: lambda F: float(np.dot(w, [f(F) for f in fs])))(fs, w), "F-multi")
        # adaptive (rotation-invariant blind weight): nonlinear-degree share under Gaussian PCE
        for s in (.1, 1., 10.):
            for role in ("S.ROW.CMAIN.a0.5.S0c0.03", "S.GL.COUPLING.S0c0.03", "S.GL.FULL.S0c0.03"):
                fr = self.f[role]
                def fn(F, fr=fr, s=s):
                    w = float(F["PCEDEG"][1:].sum() / max(F["V_lat"], TINY))
                    return (fr(F) + s * w * share(F["SELF"], F)) / (1 + s * w)
                add(f"F.adapt[{role}].s{s}", fn, "F-adapt")
        # Fz: Haar-standardised sums of cores (calibration attached per cache via calibrate())
        self.fz_ids = []
        for a, b in itertools.combinations(self.CORES, 2):
            mid = f"Fz.pair[{a}|{b}]"; self.fz_ids.append((mid, [a, b]))
            add(mid, None, "Fz")
        for g, ids in groups.items():
            mid = f"Fz.multi[{g}]"; self.fz_ids.append((mid, ids)); add(mid, None, "Fz")
        mid = "Fz.all14"; self.fz_ids.append((mid, list(self.CORES))); add(mid, None, "Fz")
        # ---- Batch B (W6B, 2026-12-11): total-interaction support family; equal weights, undefined parts ignored
        def navg(ids):
            fs = [self.f[i] for i in ids]
            def fn(F):
                v = [x for x in (f(F) for f in fs) if x is not None and np.isfinite(x)]
                return float(np.mean(v)) if v else np.nan
            return fn
        for c in ("0.01", "0.03"):
            add(f"B.INT.S1c{c}", navg([f"S.GL.TOTAL.S1c{c}", f"S.GL.UUT.S1c{c}", f"S.GL.UUUT.S1c{c}"]), "B-int")
            add(f"B.INT2.S1c{c}", navg([f"S.GL.UUT.S1c{c}", f"S.GL.UUUT.S1c{c}"]), "B-int")
            add(f"B.INT+CS.S1c{c}", navg([f"S.GL.TOTAL.S1c{c}", f"S.GL.UUT.S1c{c}", f"S.GL.UUUT.S1c{c}",
                                          "F.pair[S.GL.COUPLING.S0c0.03|P03.SELF.soft.c0.01].l0.5"]), "B-int")
        self.ids = list(self.f)

    # ---------------------------------------------------------------- evaluation
    def calibrate(self, Fs):
        """Fixed Haar null (median, SD) for all components used by Fz; flat components ignored."""
        need = sorted({c for _, ids in self.fz_ids for c in ids})
        cal = {}
        for c in need:
            v = np.array([self.f[c](F) for F in Fs], float)
            if not np.all(np.isfinite(v)): cal[c] = None; continue
            sd = float(np.std(v)); med = float(np.median(v))
            cal[c] = None if sd <= 1e-8 * max(1.0, abs(med)) else (med, sd)
        return cal

    def bind(self, cal):
        """Return id -> callable(F) with Fz bound to a fixed calibration."""
        out = dict(self.f)
        for mid, ids in self.fz_ids:
            parts = [(self.f[c], cal.get(c)) for c in ids]
            def fz(F, parts=parts):
                use = [(f, cz) for f, cz in parts if cz is not None]
                if not use: return np.nan
                return float(sum((f(F) - cz[0]) / cz[1] for f, cz in use) / len(use))
            out[mid] = fz
        return out

    def evaluate_all(self, F, bound, ids=None):
        ids = ids or self.ids
        r = np.empty(len(ids))
        with np.errstate(all="ignore"):
            for j, mid in enumerate(ids):
                try:
                    v = bound[mid](F)
                except (FloatingPointError, ZeroDivisionError):
                    v = np.nan
                r[j] = v if v is not None and np.isfinite(v) else np.nan
        return r
