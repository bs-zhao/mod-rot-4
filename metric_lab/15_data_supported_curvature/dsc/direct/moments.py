"""Direct re-estimation of identical test functionals on held-out subjects."""
from dataclasses import dataclass

import numpy as np

from . import riesz
from .basis import CompactBasis, StimulusBasis, invsqrt, monomials, outer, weights
from .scores import Mixture, stein_weights


ESTIMATORS = ("raw", "phd", "phd_x", "stein", "gmm", "compact", "riesz")


def sample_density(obs, ids, cap, seed, uv, basis=None, limit=12):
    samples_v, samples_x = [], []
    for v, x, _, trial in obs.batches(ids, min(cap or limit, limit), seed):
        mask = trial > 0
        samples_v.append(np.broadcast_to(uv(v)[:, None, :], (*trial.shape, v.shape[-1]))[mask])
        samples_x.append(x[mask])
    u, x = np.concatenate(samples_v), np.concatenate(samples_x)
    return u, x if basis is None else basis.transform(x)


@dataclass
class State:
    center: np.ndarray
    scale: float
    x_basis: StimulusBasis
    marginal: Mixture
    gaussian: Mixture
    mixture: Mixture
    compact: CompactBasis
    inverse: dict
    compact_gram: np.ndarray
    riesz_coefficients: np.ndarray
    diagnostics: dict

    def frame(self, v):
        return (v - self.center) / self.scale

    @classmethod
    def fit(cls, obs, subjects, cap, seed, centers, degree):
        v = obs.v[subjects]
        center = v.mean(axis=0)
        scale = float(np.sqrt(np.mean(v.var(axis=0))))
        if scale <= 1e-12:
            raise ValueError("Subject coordinates are flat")
        def uv(v):
            return (v - center) / scale
        u = uv(v)
        seed_seq = np.random.default_rng([seed, 151])
        _, x = sample_density(obs, subjects, cap, seed, uv)
        x_basis = StimulusBasis.fit(obs.x if obs.bank else x)
        joint_v, joint_x = sample_density(obs, subjects, cap, seed, uv, x_basis)
        marginal = Mixture.fit(u, None, 1, seed_seq)
        gaussian = marginal if obs.bank else Mixture.fit(joint_v, joint_x, 1, seed_seq)
        mixture = Mixture.fit(u, None, 4, seed_seq) if obs.bank else Mixture.fit(joint_v, joint_x, 4, seed_seq)
        compact = CompactBasis.fit(u, seed_seq, centers, max(64, len(subjects) // 5))
        xgram, _ = obs.design(subjects, cap, seed, x_basis)
        phi = weights(u)[0]
        x_avg = xgram.mean(axis=0)
        wgram = np.einsum("nxy,nvw->xvyw", xgram, outer(phi, phi), optimize=True).reshape(
            x_avg.shape[0] * phi.shape[1], -1) / len(u)
        groups = np.zeros((4, 4))
        for _, xarr, _, tw in obs.batches(subjects, cap, seed):
            gx = x_basis.groups(xarr)
            groups += np.einsum("nt,ntx,nty->xy", tw, gx, gx, optimize=True) / len(subjects)
        compact_gram = np.kron(groups, compact.gram(seed_seq))
        grams = dict(phd_x=x_avg, stein=wgram, gmm=wgram, riesz=wgram, compact=compact_gram,
                     raw=np.ones((1, 1)), phd=np.ones((1, 1)))
        inverse, diagnostics = {}, {}
        for family, gram in grams.items():
            inverse[family], rank, cond = invsqrt(gram)
            diagnostics[family] = dict(gram_rank=rank, gram_condition=cond)
        coeffs, info = riesz.fit(u, xgram, degree=degree)
        diagnostics["riesz"].update(info)
        diagnostics["compact"]["minimum_normalized_radius"] = float(compact.radii.min())
        diagnostics["compact"]["target"] = "mean_normalized_bumps_x_observed_stimulus_marginal"
        return cls(center, scale, x_basis, marginal, gaussian, mixture, compact, inverse, compact_gram,
                   coeffs, diagnostics)


@dataclass
class Contributions:
    h: dict
    g: dict
    diagnostics: dict


def estimate(state, obs, subjects, cap, seed, degree):
    h = {name: [] for name in ESTIMATORS}
    g = {name: [] for name in ("stein", "gmm", "compact", "riesz")}
    probe_diagnostics = {name: [] for name in ("stein", "gmm")}
    density = {name: [] for name in ("stein", "gmm")}
    compact_drop = []
    for v, x, y, t in obs.batches(subjects, cap, seed):
        u = state.frame(v)
        xb = state.x_basis.evaluate(x)
        gxb = state.x_basis.groups(x)
        xs = state.x_basis.transform(x)
        xy = np.einsum("nt,ntx->nx", y * t, xb, optimize=True)
        k = u.shape[-1]
        n, width = t.shape
        ph, d, hphi = weights(u)
        _, _, phs = state.marginal.evaluate(u)
        h["raw"].append((xy[:, 0, None, None] * outer(u, u))[:, None] * state.scale**2)
        h["phd"].append((xy[:, 0, None, None] * phs)[:, None])
        _, _, phs_x = (state.gaussian.evaluate(np.broadcast_to(u[:, None], (n, width, k)), xs)
                       if not obs.bank else (None, None, phs[:, None]))
        h["phd_x"].append(np.einsum("ntx,ntab,nt->nxab", xb, phs_x, t * y, optimize=True))
        for family, model in (("stein", state.gaussian), ("gmm", state.mixture)):
            if obs.bank:
                logq, s, s2 = model.evaluate(u)
                w = stein_weights(ph, d, hphi, s[:, None], s2[:, None])
                wg = -(d + ph[..., None] * s[:, None])
                block = (xy[:, :, None, None, None] * w[:, None]).reshape(n, -1, k, k)
                grad = (xy[:, :, None, None] * wg[:, None]).reshape(n, -1, k)
                probe = s2 * u[:, :1, None]**2
                density[family].append(logq)
            else:
                logq, s, s2 = model.evaluate(np.broadcast_to(u[:, None], (n, width, k)), xs)
                w = stein_weights(ph[:, None, :], d[:, None], hphi[:, None], s[:, :, None], s2[:, :, None])
                wg = -(d[:, None] + ph[:, None, :, None] * s[:, :, None])
                block = np.einsum("ntvab,ntx,nt->nxvab", w, xb, t * y, optimize=True).reshape(n, -1, k, k)
                grad = np.einsum("ntva,ntx,nt->nxva", wg, xb, t * y, optimize=True).reshape(n, -1, k)
                probe = np.einsum("ntab,nt->nab", s2, t, optimize=True) * u[:, :1, None]**2
                density[family].append(np.sum(logq * t, axis=1))
            h[family].append(block)
            g[family].append(grad)
            probe_diagnostics[family].append(probe)
        logqc = state.mixture.evaluate(u, derivatives=False) if obs.bank else logq
        # Registered density-floor sensitivity. Record excluded mass and cap inverse weights.
        floor = -18.
        bounded = np.exp(-np.maximum(logqc, floor))
        qc = np.broadcast_to(bounded[:, None], t.shape) if obs.bank else bounded
        excluded = np.broadcast_to((logqc < floor)[:, None], t.shape) if obs.bank else logqc < floor
        compact_drop.append(np.sum(t * excluded, axis=1))
        group_mom = np.einsum("ntx,nt->nx", gxb, qc * t * y)
        _, bump_grad, bump_hess = state.compact.derivatives(u)
        h["compact"].append((group_mom[:, :, None, None, None] * bump_hess[:, None]).reshape(n, -1, k, k))
        g["compact"].append((-group_mom[:, :, None, None] * bump_grad[:, None]).reshape(n, -1, k))
        poly = monomials(u, degree)[0]
        r = (xy[:, :, None] * poly[:, None]).reshape(n, -1) @ state.riesz_coefficients
        b = xy.shape[1] * ph.shape[1]
        h["riesz"].append(r[:, :b * k * k].reshape(n, b, k, k))
        g["riesz"].append(r[:, b * k * k:].reshape(n, b, k))
    second = {key: np.concatenate(parts) / state.scale**2 for key, parts in h.items()}
    first = {key: np.concatenate(parts) / state.scale for key, parts in g.items()}
    truth_probe = np.zeros((k, k))
    truth_probe[0, 0] = 2
    diag = {name: dict(stein_probe_residual=float(np.linalg.norm(np.concatenate(vals).mean(0) - truth_probe)),
                       conditional_density_nll=float(-np.concatenate(density[name]).mean()))
            for name, vals in probe_diagnostics.items()}
    diag["compact"] = dict(density_floor_mass=float(np.concatenate(compact_drop).mean()))
    return Contributions(second, first, diag)


def whiten(inverse, m):
    return np.tensordot(inverse, m, axes=(1, 0))


def energy(a, b=None):
    x = a.reshape(len(a), -1)
    y = x if b is None else b.reshape(len(a), -1)
    gram = x.T @ y
    return (gram + gram.T) / 2


def cluster_reliability(a, b, inverse, rng, rounds=99):
    na, nb = len(a), len(b)
    ma, mb = whiten(inverse, a.mean(axis=0)), whiten(inverse, b.mean(axis=0))
    raw = energy((ma * na + mb * nb) / (na + nb))
    cross = energy(ma, mb)
    all_clusters = np.concatenate((a, b))
    shape = a.shape[1:]
    def resample(c):
        counts = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=rounds)
        vals = (counts @ c.reshape(len(c), -1)).reshape(rounds, *shape) / len(c)
        return np.einsum("ij,rj...->ri...", inverse, vals, optimize=True)
    ma_draw, mb_draw = resample(a), resample(b)
    signed_energy = np.sum((ma_draw * mb_draw).reshape(rounds, -1), axis=1)
    flat = all_clusters.reshape(len(all_clusters), -1)
    norms = np.linalg.norm(flat, axis=1)
    se = np.linalg.norm(flat.std(axis=0, ddof=1)) / np.sqrt(len(flat))
    den = np.linalg.norm(ma) * np.linalg.norm(mb)
    diag = dict(subjects=na + nb, norm_effective_subjects=float(norms.sum()**2 / max(norms @ norms, 1e-30)),
                cluster_norm_max=float(norms.max()), cluster_se=float(se),
                signed_snr=float(np.linalg.norm(flat.mean(axis=0)) / max(se, 1e-30)),
                naive_energy=float(np.trace(raw)), corrected_energy=float(np.trace(cross)),
                negative_spectral_mass=float(-np.minimum(np.linalg.eigvalsh(cross), 0).sum()),
                cross_ci90_low=float(np.quantile(signed_energy, .05)), cross_ci90_high=float(np.quantile(signed_energy, .95)),
                cross_agreement=float(np.sum(ma * mb) / max(den, 1e-30)))
    return raw, cross, diag
