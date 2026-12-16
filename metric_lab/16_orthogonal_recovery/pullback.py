"""Oracle-only matched-panel Jacobian and Hessian pullback decomposition."""
from evidence import (
    OUT, LAB, REPO, PANEL, Registry, Features, REG, SOURCE_OUTPUT, aligned, Moments,
    checked_train_lock, compare, csv_save, get, json_save, library, load_json, pack, sha, summarize_rank,
)
from run import locations
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(REPO / "metric_lab/15_data_supported_curvature"))
from oracle_bridge import bridges
from dsc.frozen_decoder import FrozenDecoder
from oracle_surface import oracle


def fields(surface, v, x):
    """All arms use the same actual stimulus columns in the same S3 units."""
    k = v.shape[1]
    gfun = torch.func.vmap(torch.func.grad(surface))
    hfun = torch.func.vmap(torch.func.hessian(surface))
    w = torch.as_tensor(np.column_stack((np.repeat(v, len(x), axis=0), np.tile(x, (len(v), 1)))),
                        dtype=torch.float64)
    g = np.concatenate([gfun(chunk).detach().numpy() for chunk in w.split(64)])
    h = np.concatenate([hfun(chunk).detach().numpy() for chunk in w.split(64)])
    if not np.isfinite(g).all() or not np.isfinite(h).all():
        raise ValueError("Nonfinite matched-panel derivative")
    return (g[:, :k].reshape(len(v), len(x), k),
            h[:, :k, :k].reshape(len(v), len(x), k, k),
            h[:, :k, k:].reshape(len(v), len(x), k, x.shape[-1]))


def pull(fields0, jac, hessian=None):
    g, h, ux = fields0
    grad = np.einsum("nxi,nia->nxa", g, jac)
    second = np.einsum("nia,nxij,njb->nxab", jac, h, jac, optimize=True)
    if hessian is not None:
        second += np.einsum("nxi,niab->nxab", g, hessian)
    return grad, second, np.einsum("nxip,nia->nxap", ux, jac)


def moments(derivatives):
    g, h, ux = derivatives
    k, p = g.shape[-1], ux.shape[-1]
    gg = g.reshape(-1, k)
    hh = h.reshape(-1, k*k)
    mix = ux.reshape(-1, k, p)
    gram = (hh.T @ hh / len(hh))[None]
    return dict(G=(gg.T @ gg / len(gg))[None], UU=gram, UU_IN=gram,
                UX=np.einsum("nap,nbp->pab", mix, mix) / len(mix))


def score(block, arm_probes, metrics):
    reg = Registry(block)
    fs = [Features(block, r) for r in arm_probes]
    return {m: np.array([f.score(m) for f in fs]) if m in REG else
            np.array([reg.objective(m)(r) for r in arm_probes]) for m in metrics}


def setup(prior, model, manifest):
    info = manifest["models"][model]
    tr, va = [get(prior, model, split, manifest) for split in ("train", "validation")]
    source, _ = locations(Path("D:/Projects/rotation/mod-rot-4/outputs"), model)
    if sha(source) != info["source_sha"]:
        raise ValueError("Frozen stimulus source SHA mismatch")
    rng = np.random.default_rng([16, 4])
    idx = rng.choice(len(tr["T"]), 12, replace=False)
    with np.load(source, allow_pickle=False) as f:
        xm, xs = f["x_mean"], f["x_std"]
        if "fixed_bank" in f:
            bank = f["fixed_bank"]
            if model.removesuffix("L") in {"CR3", "CR5"}:
                interior = (bank[:, [0, 1, 3, 4]] > 0).all(axis=1)
                p = bank[:, [2, 5]]
                bank = bank[interior & ((p > 0) & (p < 1)).all(axis=1)]
            x = bank[rng.choice(len(bank), 16, replace=False)]
        else:
            rawx = f["x"]
            sid = rng.choice(tr["subjects"], 16, replace=False)
            starts, counts = f["starts"], f["counts"]
            rid = starts[sid] + np.array([rng.integers(counts[i]) for i in sid])
            x = rawx[rid]
    tz = tr["T"]
    mean, sd = tz.mean(axis=0), tz.std(axis=0)
    t = (np.concatenate((tz, va["T"])) - mean) / sd
    v = np.concatenate((tr["z"], va["z"]))
    fit, transfer = bridges(v, t, np.arange(len(tz)), np.arange(len(tz), len(t)))
    from types import SimpleNamespace
    oracle_fn = oracle(model, SimpleNamespace(x_mean=xm, x_std=xs), mean, sd, tz[idx[:4]], x[:8])
    staged = SOURCE_OUTPUT / "frozen_inputs/frozen_decoder" / (model + ".pt")
    decoder = FrozenDecoder(staged, "s9")
    xstd = (x - xm) / xs
    def dec_fn(w):
        xx = w[len(mean):] * torch.as_tensor(xs) + torch.as_tensor(xm)
        return decoder._tree(torch.cat((w[:len(mean)], xx)))
    arms = {}
    ft = fields(oracle_fn, t[idx], xstd)
    arms["T"] = ft
    arms["affine_jacobian"] = pull(ft, fit[1][1][idx])
    arms["cubic_jacobian"] = pull(ft, fit[3][1][idx])
    arms["cubic_full"] = pull(ft, fit[3][1][idx], fit[3][2][idx])
    arms["decoder"] = fields(dec_fn, v[idx], xstd)
    q = library(len(mean))
    star = aligned(Moments.from_data(t[:len(tz)], v[:len(tz)]), tr["s9_star"])
    meta = dict(stimulus_sha=info["source_sha"], decoder_sha=sha(staged), subjects=tr["subjects"][idx].tolist(),
                affine_validation_mse=transfer[1][0], cubic_validation_mse=transfer[3][0])
    return arms, q, star, meta


def main():
    torch.set_num_threads(1)
    historical = Path("D:/Projects/rotation/mod-rot-4/outputs/metric_lab/12_functional_structure")
    _, full = summarize_rank(historical)
    components = ("UU.self.soft.0.01", "UX.col.a0.soft.0.03", "UX.global.soft.0.03")
    metrics = full + list(components)
    prior = OUT / "ORTHO01"
    checked_train_lock(prior)
    manifest = load_json(prior / "source_manifest.json")
    dest = OUT / "O04"
    dest.mkdir(exist_ok=False)
    output, manifest_out = [], {}
    for model in PANEL:
        try:
            arms, q, star, meta = setup(prior, model, manifest)
            manifest_out[model] = meta
            ideal = score(moments(arms["T"]), q, metrics)
            for name in ("affine_jacobian", "cubic_jacobian", "cubic_full", "decoder"):
                xd = score(moments(arms[name]), q @ star, metrics)
                for m in metrics:
                    stat = compare(ideal[m], xd[m], len(star))
                    arm, original = arms[name], arms["T"]
                    for j, tag in enumerate(("G", "UU", "UX")):
                        stat[tag + "_norm"] = float(np.linalg.norm(arm[j]))
                        stat[tag + "_oracle_norm"] = float(np.linalg.norm(original[j]))
                    output.append(dict(model=model, status="ok", metric=m, arm=name, **stat))
        except (OSError, ValueError, RuntimeError) as exc:
            output.append(dict(model=model, status="error", error=str(exc)))
        print(model, output[-1]["status"], flush=True)
    csv_save(dest / "pullback_probes.csv", output)
    summary = []
    for m in metrics:
        for arm in ("affine_jacobian", "cubic_jacobian", "cubic_full", "decoder"):
            rows = [r for r in output if r.get("arm") == arm and r.get("metric") == m]
            summary.append(dict(metric=m, arm=arm, n=len(rows),
                   n_haar_ideal_better_grid=sum(r["oracle_lower_haar"] > 0 for r in rows),
                   n_haar_arm_better_grid=sum(r["decoder_lower_haar"] > 0 for r in rows),
                   n_10deg_arm_better_grid=sum(r["decoder_lower_10deg"] > 0 for r in rows),
                   n_20deg_arm_better_grid=sum(r["decoder_lower_20deg"] > 0 for r in rows)))
    csv_save(dest / "pullback_summary.csv", summary)
    json_save(dest / "manifest.json", manifest_out)
    z = pack(OUT, dest, sorted(dest.iterdir()))
    report = LAB / "reports/O04"
    report.mkdir(parents=True, exist_ok=True)
    (report / "pullback_summary.csv").write_bytes((dest / "pullback_summary.csv").read_bytes())
    json_save(report / "archive.json", dict(name=z.name, sha256=sha(z)))
    print(z)


if __name__ == "__main__":
    main()
