"""Stimulus-specific first-order plus traceless second-order Riesz contrasts."""
import numpy as np

from .direct import riesz
from .direct.basis import StimulusBasis, invsqrt, monomials, outer, weights
from .direct.moments import cluster_reliability, energy, whiten
from .search import Objective


def assemble(obs, seed=31):
    permutation = np.random.default_rng([seed, 161]).permutation(obs.train)
    nuisance, a, b = np.split(permutation, (len(permutation) * 2 // 5, len(permutation) * 7 // 10))
    cap = 0 if obs.bank else 128
    v = obs.v[nuisance]
    center = v.mean(0)
    scale = float(np.sqrt(v.var(0).mean()))
    k = v.shape[1]
    x = obs.x if obs.bank else np.concatenate(
        [x[t > 0] for _, x, _, t in obs.batches(nuisance[:512], 16, seed)])
    basis = StimulusBasis.fit(x)
    u = (v - center) / scale
    xgram, _ = obs.design(nuisance, cap, seed, basis)
    phi = weights(u)[0]
    j, l = xgram.shape[-1], phi.shape[-1]
    moment_basis = j * l
    gram = np.einsum("nxy,nvw->xvyw", xgram, outer(phi, phi), optimize=True).reshape(
        moment_basis, moment_basis) / len(u)
    w, rank, condition = invsqrt(gram)
    xw, _, _ = invsqrt(xgram.mean(0))
    coefficient, balance = riesz.fit(u, xgram, degree=3)
    def subjects(ids):
        _, xy = obs.design(ids, cap, seed, basis)
        t = monomials((obs.v[ids] - center) / scale, 3)[0]
        p = (xy[:, :, None] * t[:, None]).reshape(len(ids), -1) @ coefficient
        out_h = p[:, :moment_basis * k * k].reshape(len(ids), moment_basis, k, k) / scale**2
        out_g = p[:, moment_basis * k * k:].reshape(len(ids), j, l, k) / scale
        return out_h, out_g
    left, lg = subjects(a)
    right, rg = subjects(b)
    rng = np.random.default_rng([seed, 162])
    square, cross, reliability = cluster_reliability(left, right, w, rng, rounds=99)
    def moments(h, g):
        hs = whiten(w, h.mean(0))
        # Constant V weight retains stimulus-specific first-derivative contrasts.
        gs = xw @ g.mean(0)[:, 0]
        return hs, gs
    th, tg = moments(np.concatenate((left, right)), np.concatenate((lg, rg)))
    ah, ag = moments(*subjects(obs.val_a))
    dh, dg = moments(*subjects(obs.val_d))
    def block(h, g, cross_m=None):
        traceless = h - (np.trace(h, axis1=-2, axis2=-1) / k)[:, None, None] * np.eye(k)
        matrix = energy(h)
        decomp = energy(traceless)
        def sparsity(rotation):
            normalized = (g @ np.swapaxes(rotation, -1, -2))**2 / max(float(np.sum(g * g)), 1e-20)
            return -np.expm1(-normalized / .03).sum(axis=(-1, -2)) / (j * k)
        def create(mode):
            def loss(metric):
                if mode == "H":
                    return Objective(matrix, metric)
                if mode == "H_traceless":
                    return Objective(decomp, metric)
                if mode == "H_cross":
                    return Objective(cross_m if cross_m is not None else matrix, metric)
                if mode == "G_stimulus":
                    return sparsity
                hobj = Objective(decomp, "sl0")
                return lambda r: .5 * (hobj(r) / k**2 + sparsity(r))
            return loss
        return {m: create(m) for m in ("H", "H_traceless", "H_cross", "G_stimulus", "HG_equal")}
    def cv_cross(ids):
        p, q = np.array_split(ids, 2)
        ph, qh = (subjects(p)[0], subjects(q)[0])
        return energy(whiten(w, ph.mean(0)), whiten(w, qh.mean(0)))
    diag = dict(basis_rank=rank, basis_condition=condition, nuisance_subjects=len(nuisance),
                train_a=len(a), train_b=len(b), trials_cap=cap, bank_all=obs.bank, **balance, **reliability)
    raw = dict(train_h=th, train_g=tg, val_a_h=ah, val_a_g=ag, val_d_h=dh, val_d_g=dg,
               square= square, cross=cross, stimulus_gram=xgram.mean(0))
    return block(th, tg, cross), block(ah, ag, cv_cross(obs.val_a)), block(dh, dg, cv_cross(obs.val_d)), diag, raw
