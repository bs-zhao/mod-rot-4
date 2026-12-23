"""Frozen-decoder automatic differentiation on auditable observed rows."""
from dataclasses import dataclass

import torch

from common import np
from modrot4_nn.net.discrete import DiscreteNPConfig, _make_decoder
from wave4_2.measures import col_mask


KEYS = {"z", "x", "y", "counts", "starts", "subject_ids", "trial_ids", "train", "val_a", "val_d",
        "center", "scale", "response_kind", "fixed_bank"}


@dataclass
class Sample:
    subject: np.ndarray
    donor: np.ndarray
    trial: np.ndarray
    weight: np.ndarray
    v: np.ndarray
    x: np.ndarray
    trial_id: np.ndarray


def materialize(d, subject, donor, rel, weight, paired):
    if not (len(subject) == len(donor) == len(rel) == len(weight)):
        raise ValueError("Inconsistent observed row addresses")
    if paired and not np.array_equal(subject, donor):
        raise ValueError("Paired row does not belong to the latent subject")
    if (rel < 0).any() or (rel >= d["counts"][donor]).any():
        raise ValueError("Observed trial does not exist")
    absolute = d["starts"][donor] + rel
    ix = rel if bool(d["fixed_bank"]) else absolute
    return Sample(subject, donor, rel, weight, d["z"][subject], d["x"][ix], d["trial_ids"][absolute])


def draw(d, ids, cap, seed):
    n = np.minimum(d["counts"][ids], cap)
    owners = np.repeat(ids, n)
    w = np.repeat(1 / (len(ids) * n), n)
    if d["fixed_bank"]:
        rng = np.random.default_rng([seed, 1818])
        common = rng.permutation(len(d["x"]))[:int(n[0])]
        rel = np.tile(common, len(ids))
        sample = materialize(d, owners, owners, rel, w, True)
        assert (n == n[0]).all()
        return {"paired": sample, "cartesian": sample}
    rel = np.concatenate([np.random.default_rng([seed, int(d["subject_ids"][s]), 1819]).
                          permutation(int(d["counts"][s]))[:count] for s, count in zip(ids, n)])
    paired = materialize(d, owners, owners, rel, w, True)
    # One independent empirical donor panel of complete rows, reused for all anchors.
    rng = np.random.default_rng([seed, 1820])
    donors = rng.choice(ids, int(n.max()), replace=True)
    stim = rng.integers(d["counts"][donors])
    return {"paired": paired, "cartesian": materialize(
        d, owners, np.concatenate([donors[:count] for count in n]),
        np.concatenate([stim[:count] for count in n]), w, False)}


class Decoder:
    def __init__(self, path, data, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = DiscreteNPConfig(**state["config"])
        self.k = cfg.latent_dim
        self.net = _make_decoder([cfg.x_dim + self.k, *cfg.decoder_hidden_dims, cfg.num_choices])
        self.net.load_state_dict(state["state"], strict=True)
        self.net.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
        self.device = device
        self.x_mean = np.asarray(state["x_mean"])
        self.x_std = np.asarray(state["x_std"])
        self.y_mean, self.y_std = state["y_mean"], state["y_std"]
        self.continuous = cfg.num_choices == 1
        if (str(data["response_kind"]) == "continuous") != self.continuous:
            raise ValueError("Wrong response channel")
        if not (np.array_equal(state["z_mean"], data["center"]) and
                np.array_equal(state["z_std"], data["scale"])):
            raise ValueError("Wrong latent scaler")

    def f(self, z, xs):
        y = self.net(torch.cat((xs, z)))
        return y[0] * self.y_std + self.y_mean if self.continuous else y[1] - y[0]

    def derive(self, sample, legal, chunk):
        # Differentiate only the Z coordinates and the legal stimulus directions.
        x = (sample.x - self.x_mean) / self.x_std
        groups, labels = np.unique(legal, axis=0, return_inverse=True)
        k, p, n = self.k, x.shape[1], len(x)
        g = np.empty((n, k))
        h = np.empty((n, k, k))
        mixed = np.full((n, p, k), np.nan)
        for group, flag in enumerate(groups):
            rows = np.flatnonzero(labels == group)
            cols = np.flatnonzero(flag)
            index = torch.as_tensor(cols, device=self.device)
            def function(u, xs):
                return self.f(u[:k], xs.index_copy(0, index, u[k:]))
            grad = torch.func.grad(function, argnums=0)
            def grad_with_aux(u, xs):
                a = grad(u, xs)[:k]
                return a, a
            jets = torch.func.vmap(torch.func.jacfwd(grad_with_aux, argnums=0, has_aux=True))
            for start in range(0, len(rows), chunk):
                block = rows[start:start + chunk]
                xs = torch.as_tensor(x[block], dtype=torch.float64, device=self.device)
                u = torch.as_tensor(np.column_stack((sample.v[block], x[block][:, cols])),
                                    dtype=torch.float64, device=self.device)
                hh, gg = jets(u, xs)
                hh = hh.detach().cpu().numpy()
                g[block] = gg.detach().cpu().numpy()
                h[block] = hh[:, :, :k]
                mixed[block[:, None], cols] = hh[:, :, k:].transpose(0, 2, 1)
        if not (np.isfinite(g).all() and np.isfinite(h).all() and np.isfinite(mixed[legal]).all()):
            raise FloatingPointError("Nonfinite AD block")
        return g, h, mixed


def covariance(rows, w):
    w = np.asarray(w, dtype=np.float64)
    return (rows.T * w) @ rows / w.sum()


def tail_share(a, w):
    power = (a.reshape(len(a), -1)**2).sum(1) * w
    size = max(1, int(np.ceil(.01 * len(a))))
    return float(np.sort(power)[-size:].sum() / max(power.sum(), 1e-300))


def moments(g, h, ux, legal, w):
    k, p = g.shape[1], ux.shape[1]
    h = h.reshape(len(h), k * k)
    inside = legal.all(1)
    available = legal.any(0)
    blocks = {"G": covariance(g, w)[None], "UU": covariance(h, w)[None]}
    if inside.any():
        blocks["UU_IN"] = covariance(h[inside], w[inside])[None]
        blocks["UX_COMMON"] = np.stack([covariance(ux[inside, j], w[inside]) for j in range(p)])
    if available.any():
        blocks["UX"] = np.stack([covariance(ux[flag, j], w[flag]) for j, flag in enumerate(legal.T) if flag.any()])
    energy = {name: float(np.trace(b, axis1=-2, axis2=-1).sum()) for name, b in blocks.items()}
    info = dict(traces=energy, weights=legal.T @ w, common_weight=float(inside @ w),
                ux_columns=np.flatnonzero(available).tolist(), top1_G=tail_share(g, w), top1_UU=tail_share(h, w),
                top1_UX=[tail_share(ux[flag, j], w[flag]) if flag.any() else None
                         for j, flag in enumerate(legal.T)],
                near_zero=[name for name, e in energy.items() if e <= 1e-14], nan=0)
    info["weights"] = info["weights"].tolist()
    return blocks, info


def collect(decoder, sample, domain, chunk):
    mask = col_mask(sample.x, domain)
    g, h, ux = decoder.derive(sample, mask, chunk)
    return moments(g, h, ux, mask, sample.weight)


def trace_rows(d, sample):
    return dict(sid=d["subject_ids"][sample.subject], x_sid=d["subject_ids"][sample.donor],
                tid=sample.trial_id, relative=sample.trial, weights=sample.weight)


def cohorts(d, seed, cap, wave):
    result = {}
    for i, split in enumerate(("train", "val_a", "val_d")):
        pool = np.random.default_rng([31, 1821, i]).permutation(np.sort(d[split]))
        if wave == "POH02":
            if split == "train":
                offset = 512 if seed == 73 else 1024
                ids = pool[offset:offset + cap]
            else:
                half = (len(pool) - 128) // 2
                offset = 128 if seed == 73 else 128 + half
                ids = pool[offset:offset + min(half, cap)]
        else:
            ids = pool[:cap]
        if not len(ids):
            raise ValueError(f"Empty cohort {split} {seed}")
        result[split] = ids
    return result
