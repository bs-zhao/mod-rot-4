"""DSC-C mixed derivative and discrete-stimulus gradient contrast extension."""
import numpy as np

from .direct.moments import energy
from .search import Objective
from .support import actual_x, grid


def field_blocks(decoder, obs, split, anchors=12):
    k = obs.v.shape[1]
    bank = None
    if obs.bank:
        rng = np.random.default_rng(150381)
        bank = np.sort(rng.choice(len(obs.x), size=16, replace=False))
    container = {}
    records = []
    for a, pos, x, candidates in grid(obs, split, anchors):
        v = obs.v[a]
        valid = [(s, p, st, info) for s, p, st, info in candidates if info["strict"]]
        row = dict(split=split, anchor=int(obs.subject_ids[a]),
                   interaction="fixed_bank_discrete_gradient_contrasts" if obs.bank else "observed_continuous_UX",
                   support="valid" if valid else "invalid")
        records.append(row)
        if obs.bank:
            stimuli = obs.x[bank]
            raw_g, raw_h = decoder.derivatives(np.repeat(v[None], len(bank), axis=0), stimuli)
            grad = raw_g[:, :k]
            contrast = (grad - grad.mean(0)).T[None]
            true = (grad, contrast, raw_h[:, :k, :k])
        else:
            raw_g, raw_h = decoder.derivatives(v[None], x[None])
            true = (raw_g[:, :k], raw_h[:, :k, k:], raw_h[:, :k, :k])
        container.setdefault("AD", []).append(true)
        if not valid:
            continue
        ids, trials, stencil, detail = valid[0]
        container.setdefault("AD_matched", []).append(true)
        if obs.bank:
            rep = np.repeat(obs.v[ids], len(bank), axis=0)
            bank_values = decoder.values(rep, np.tile(stimuli, (len(ids), 1))).reshape(len(ids), len(bank))
            d = bank_values.T @ stencil
            g = d[:, :k]
            hh = d[:, k:].reshape(len(bank), k, k)
            mx = (g - g.mean(0)).T[None]
        else:
            all_values = decoder.values(obs.v[ids], actual_x(obs, ids, trials))
            d = all_values @ stencil
            dim = k + len(x)
            g = d[None, :k]
            h = d[None, dim:].reshape(1, dim, dim)
            mx, hh = h[:, :k, k:], h[:, :k, :k]
        container.setdefault("mesh", []).append((g, mx, hh))
        row.update(k_neighbors=detail["k_neighbors"], mixed_discrepancy=float(
            np.linalg.norm(mx - true[1]) / max(np.linalg.norm(true[1]), 1e-12)))
    return {method: tuple(np.concatenate(field) for field in zip(*v)) for method, v in container.items()}, records


def as_objective(blocks):
    g, ux, h = blocks
    k, p = ux.shape[1:]
    hermitian = energy(h)
    x_gram = np.einsum("nax,nbx->xab", ux, ux, optimize=True)
    gnorm = max(float(np.sum(g * g)), 1e-20)
    cnorm = max(float(np.trace(x_gram, axis1=-2, axis2=-1).sum()), 1e-20)
    def loss_g(r):
        # Subject-anchored first derivative scores are kept signed until rotation.
        projection = g @ r.swapaxes(-1, -2)
        if gnorm == 1e-20:
            return np.full(r.shape[:-2], np.nan)
        e = projection**2 * len(g) / gnorm
        return -np.expm1(-e / .03).sum(axis=(-2, -1)) / (len(g) * k)
    def loss_x(r):
        if cnorm == 1e-20:
            return np.full(r.shape[:-2], np.nan)
        e = np.einsum("...ia,xab,...ib->...xi", r, x_gram, r, optimize=True) / cnorm
        return -np.expm1(-np.maximum(e, 0) / .03).sum(axis=(-2, -1)) / (p * k)
    loss_h = Objective(hermitian, "sl0")
    def build(metric):
        if metric == "G":
            return loss_g
        if metric == "UX":
            return loss_x
        if metric == "UU":
            return loss_h
        return lambda r: (loss_g(r) + loss_x(r) + loss_h(r) / (k * k)) / 3
    return build
