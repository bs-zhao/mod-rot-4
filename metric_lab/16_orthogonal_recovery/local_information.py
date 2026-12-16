"""Oracle-only local likelihood information on observed subject-specific stimuli."""
from pathlib import Path
from types import SimpleNamespace

from evidence import LAB, OUT, PANEL, REPO, csv_save, get, json_save, load_json, pack, sha
from run import checked_train_lock, locations
from oracle_surface import oracle

import numpy as np
from scipy.special import expit
import torch


def one_model(model, prior, manifest):
    source, _ = locations(Path("D:/Projects/rotation/mod-rot-4/outputs"), model)
    if sha(source) != manifest["models"][model]["source_sha"]:
        raise ValueError("Frozen stimulus input digest changed")
    with np.load(source, allow_pickle=False) as f:
        x, xm, xs, starts, counts = (f[k] for k in ("x", "x_mean", "x_std", "starts", "counts"))
    train = get(prior, model, "train", manifest)
    mean, scale = train["T"].mean(0), train["T"].std(0)
    k = len(mean)
    rng = np.random.default_rng([16, 6])
    ref = rng.choice(len(x), size=8, replace=False)
    eval_eta = oracle(model, SimpleNamespace(x_mean=xm, x_std=xs), mean, scale, train["T"][:4], x[ref])
    eta_map = torch.func.vmap(eval_eta)
    jac_map = torch.func.vmap(torch.func.grad(eval_eta))
    rows = []
    for split in ("train", "validation"):
        cohort = get(prior, model, split, manifest)
        ids = rng.choice(len(cohort["T"]), size=24, replace=False)
        absolute = cohort["subjects"][ids]
        xt = np.stack([x[starts[s] + rng.choice(counts[s], size=64, replace=False)] for s in absolute])
        t = (cohort["T"][ids] - mean) / scale
        z = np.column_stack((np.repeat(t, 64, axis=0), (xt.reshape(-1, x.shape[-1])-xm)/xs))
        z = torch.from_numpy(z)
        jac = np.concatenate([jac_map(w).detach().numpy()[:, :k] for w in z.split(128)]).reshape(len(t), 64, k)
        eta = np.concatenate([eta_map(w).detach().numpy() for w in z.split(128)]).reshape(len(t), 64)
        weight = np.ones_like(eta) if model.endswith("L") else expit(eta) * expit(-eta)
        raw = np.linalg.svd(jac, compute_uv=False)
        info = np.linalg.svd(jac * np.sqrt(weight)[:, :, None], compute_uv=False)
        for s, j, weighted in zip(absolute, raw, info):
            ratios = j / max(j[0], 1e-300)
            relative = weighted / max(weighted[0], 1e-300)
            rows.append(dict(model=model, cohort=split, subject=int(s), k=k, trials=64,
                             raw_ratio=float(ratios[-1]), weighted_ratio=float(relative[-1]),
                             raw_full_rank_1e6=bool(ratios[-1] > 1e-6),
                             weighted_full_rank_1e6=bool(relative[-1] > 1e-6),
                             weighted_full_rank_1e3=bool(relative[-1] > 1e-3),
                             weighted_full_rank_1e2=bool(relative[-1] > 1e-2)))
    return rows


def main():
    torch.set_num_threads(1)
    prior = OUT / "ORTHO01"
    checked_train_lock(prior)
    manifest = load_json(prior / "source_manifest.json")
    root = OUT / "O06"
    root.mkdir(exist_ok=False)
    detail, fail = [], []
    for model in PANEL:
        try:
            detail.extend(one_model(model, prior, manifest))
        except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as err:
            fail.append(dict(model=model, error=str(err)))
    csv_save(root / "subject_information.csv", detail)
    csv_save(root / "failures.csv", fail)
    overall = []
    for split in ("train", "validation"):
        for model in PANEL:
            r = [x for x in detail if x["model"] == model and x["cohort"] == split]
            overall.append(dict(model=model, cohort=split, expected=24, observed=len(r),
               raw_full_rank_1e6=sum(x["raw_full_rank_1e6"] for x in r),
               weighted_full_rank_1e6=sum(x["weighted_full_rank_1e6"] for x in r),
               weighted_full_rank_1e3=sum(x["weighted_full_rank_1e3"] for x in r),
               weighted_full_rank_1e2=sum(x["weighted_full_rank_1e2"] for x in r),
               median_weighted_ratio=float(np.median([x["weighted_ratio"] for x in r])) if r else None))
    csv_save(root / "summary.csv", overall)
    json_save(root / "manifest.json", dict(O01_inputs_sha=sha(prior / "source_manifest.json"),
              expected_subjects=1440, completed_subjects=len(detail), preregistration_sha=sha(LAB / "O06_PREREG.md")))
    zipfile = pack(OUT, root, sorted(root.iterdir()))
    report = LAB / "reports/O06"
    report.mkdir(parents=True, exist_ok=True)
    (report / "summary.csv").write_bytes((root / "summary.csv").read_bytes())
    json_save(report / "archive.json", dict(name=zipfile.name, sha256=sha(zipfile)))
    print("subjects completed", len(detail), "model failures", fail)


if __name__ == "__main__":
    main()
