"""Frozen Decoder tensor moments, with no oracle paths or axis labels."""
import numpy as np

from geometry17 import powers, pull
from score17 import corrected, energies, moment, standardized_shapes


METHODS = ("historical", "ux_shape", "dimensionless", "inverse_covariance",
           "gradient_metric", "fisher_metric", "local_fisher_metric")


def normalized_metric(g):
    v, q = np.linalg.eigh((g + g.T) / 2)
    average = max(float(np.mean(v)), 1e-20)
    return (q * np.maximum(v / average, 1e-3)) @ q.T


def legacy_primary(mat, rotations):
    g, h, ux = energies(mat, rotations)
    ux = ux / np.maximum(ux.sum((1, 2), keepdims=True), 1e-300)
    uu = h / np.maximum(h.sum((1, 2), keepdims=True), 1e-300)
    dx = (ux / (ux + .03 / (ux.shape[1] * ux.shape[2]))).mean((1, 2))
    du = np.diagonal(uu, axis1=-2, axis2=-1)
    du = (du / (du + .01 / (h.shape[1] * h.shape[2]))).mean(axis=1)
    w = h.sum((1, 2)) / (h.sum((1, 2)) + .1 * g.sum(1) + 1e-300)
    return (dx + w * du) / (1 + w)


def behavioral_scores(parts):
    fields, eta, subject, binary = parts
    g, h, x = fields
    flat = g.reshape(-1, g.shape[-1])
    select = np.eye(g.shape[-1])
    w = 1 / (2. + 2. * np.cosh(np.clip(eta, -60., 60.))) if binary else np.ones_like(eta)
    grad_gram = flat.T @ flat / len(flat)
    by_subject = np.einsum("nt,nti,ntj->nij", w, g, g) / w.shape[1]
    total_fisher = by_subject.mean(0)
    cov = np.cov(subject.T, ddof=0)
    mats = dict(historical=moment(fields))
    matrices = {"inverse_covariance": np.linalg.inv(normalized_metric(cov)),
                "gradient_metric": normalized_metric(grad_gram),
                "fisher_metric": normalized_metric(total_fisher)}
    mats.update({name: corrected(mats["historical"], value) for name, value in matrices.items()})
    us = np.stack([powers(normalized_metric(.5 * value + .5 * total_fisher), -.5) for value in by_subject])
    mats["local_fisher_metric"] = moment(pull(fields, us))
    out = {key: (lambda r, val=val: legacy_primary(val, r)) for key, val in mats.items()}
    out["ux_shape"] = lambda r: standardized_shapes(mats["historical"], r)[:, 0]
    out["dimensionless"] = lambda r: standardized_shapes(mats["historical"], r)[:, 2]
    details = {name: float(np.linalg.cond(value)) for name, value in matrices.items()}
    details["local_fisher_metric_median_condition"] = float(np.median(np.linalg.cond(us)**2))
    return out, mats, details


def sample(observer, ids, decoder, seed):
    import torch
    k = observer.v.shape[-1]
    torch.set_num_threads(1)
    payload = []
    for v, x, _, w in observer.batches(ids, 6, seed):
        if not np.all(w > 0):
            raise ValueError("Insufficient unique trials in frozen input")
        z = np.broadcast_to(v[:, None], (*w.shape, k))
        values = torch.as_tensor(np.column_stack((z.reshape(-1,k), x.reshape(-1,x.shape[-1]))), dtype=torch.float64)
        def fn(a):
            return decoder._tree(a)
        gradfun = torch.func.vmap(torch.func.grad(fn))
        hessfun = torch.func.vmap(torch.func.hessian(fn))
        energy = fn(values).detach().numpy().reshape(w.shape)
        grad = np.concatenate([gradfun(sub).detach().numpy() for sub in values.split(48)])
        h = np.concatenate([hessfun(sub).detach().numpy() for sub in values.split(48)])
        d = (grad[:, :k].reshape(*w.shape,k), h[:, :k, :k].reshape(*w.shape,k,k),
             (h[:, :k, k:] * decoder.x_scale).reshape(*w.shape,k,x.shape[-1]))
        payload.append((d, energy, v))
    fields = tuple(np.concatenate([part[0][j] for part in payload]) for j in range(3))
    return fields, np.concatenate([d[1] for d in payload]), np.concatenate([d[2] for d in payload])


def convert(part, scale):
    d, eta, v = part
    v = v / scale
    return pull(d, np.diag(scale)), eta, v
