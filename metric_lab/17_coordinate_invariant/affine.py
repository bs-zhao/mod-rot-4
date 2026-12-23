"""Matched function-site affine and nonlinear oracle diagnostics."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

from common17 import (
    FRAMES, LAB16, OUT, PANEL, historical_metrics, csv_save, json_save, load_json, np,
    npz_save, sha, summarize_archive, truth_inputs,
)
from geometry17 import affine_conditions, decoder_chain, jets, pull
from score17 import EXTRA, corrected, dual_rotation, historical, moment, standardized_shapes
import sys
from common17 import ROOT
sys.path.insert(0, str(ROOT / "metric_lab/16_orthogonal_recovery"))
from pullback import setup
from oracle_bridge import bridges
import torch

PATH = np.linspace(0., 1., 21)


def probes(k):
    rng = np.random.default_rng([17, 1, k])
    q, r = np.linalg.qr(rng.normal(size=(64, k, k)))
    q *= np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None, :]
    near = []
    for angle in (10, 20):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        for i, j in combinations(range(k), 2):
            mat = np.eye(k)
            mat[i, i] = mat[j, j] = c
            mat[j, i] = s
            mat[i, j] = -s
            near.extend((mat, mat.T))
    return np.concatenate((np.eye(k)[None], q, near))


def challenger(loss, n=65):
    base = loss[0]
    tol = 1e-9 * np.maximum(1., np.abs(base))
    return (np.min(loss[1:n] - base, axis=0) < -tol,
            np.min(loss[1:] - base, axis=0) < -tol,
            np.median(loss[1:n] - base, axis=0))


def run_model(model, ids, root, old):
    dataset, _ = truth_inputs(model)
    tr, va = dataset["train"], dataset["validation"]
    truth = tr["T"]
    t = (np.concatenate((truth, va["T"])) - truth.mean(0)) / truth.std(0)
    train = np.arange(len(truth))
    val = np.arange(len(truth), len(t))
    hf, _, star, old_meta = setup(old, model, load_json(old / "source_manifest.json"))

    idx = np.array([np.flatnonzero(tr["subjects"] == subj)[0] for subj in old_meta["subjects"]])
    k = t.shape[-1]
    qlib = probes(k)
    rq = dual_rotation(qlib)
    layers = {}
    rows = []
    baseline = historical(moment(hf["T"]), qlib, ids, rq)
    baseline_floor = historical(moment(hf["T"]), qlib, ids, rq, zero_roundoff=True)
    for frame in FRAMES:
        key = "z" if frame == "s9" else "scaled"
        v = np.concatenate((tr[key], va[key]))
        v_scale = np.ones(k) if frame == "s9" else tr["z"].std(0) / tr["scaled"].std(0)
        fit, _ = bridges(v, t, train, val)
        a = fit[1][1][0]
        q, b, matrices = affine_conditions(a, PATH)
        hc, jc = fit[3][2][idx], fit[3][1][idx]
        drift = jets(q, b, jc, hc)
        drift["decoder_polar"] = None
        cases = {name: pull(hf["T"], B) for name, B in matrices.items()}
        cases.update({name: pull(hf["T"], *jet) if jet is not None else decoder_chain(hf["decoder"], q, v_scale)
                      for name, jet in drift.items()})
        # Check the actual unaligned orthogonal chart, not just its aligned identity.
        pure = historical(moment(pull(hf["T"], q)), qlib @ q, ids, dual_rotation(qlib @ q))
        floor_pure = historical(moment(pull(hf["T"], q)), qlib @ q, ids, zero_roundoff=True)
        if not np.allclose(floor_pure, baseline_floor, atol=2e-8, rtol=1e-8):
            raise ValueError(f"Orthogonal gain changed in {model}, {frame}")
        full_raw = pull(hf["T"], a)
        exact = historical(corrected(moment(full_raw), a.T @ a), qlib @ q, ids, dual_rotation(qlib @ q))
        floor_exact = historical(corrected(moment(full_raw), a.T @ a), qlib @ q, ids, zero_roundoff=True)
        if not np.allclose(floor_exact, baseline_floor, atol=2e-8, rtol=1e-8):
            raise ValueError(f"Oracle metric whitening identity failed in {model}, {frame}")
        layers[frame + "|A"] = a
        layers[frame + "|Q"] = q
        layers[frame + "|B"] = b
        for name, array in cases.items():
            grams = moment(array)
            loss = historical(grams, qlib, ids, rq)
            third = standardized_shapes(grams, qlib)
            layers[frame + "|" + name] = loss
            hh, allq, med = challenger(loss)
            for j, mid in enumerate(ids):
                rows.append(dict(model=model, frame=frame, metric=mid, condition=name,
                                 haar_challenger=bool(hh[j]), any_challenger=bool(allq[j]),
                                 score_at_reference=float(loss[0,j]), median_haar_delta=float(med[j]),
                                 affine_condition=float(np.linalg.cond(a)),
                                 last_axis_distortion=float(np.linalg.norm(b - np.diag(np.diag(b))))))
            for j, mid in enumerate(("column_normalized_UX", "dimensionless_H", "normalized_consensus")):
                z, az, cc = challenger(third[:, j:j+1])
                rows.append(dict(model=model, frame=frame, metric=mid, condition=name,
                                 haar_challenger=bool(z[0]), any_challenger=bool(az[0]),
                                 score_at_reference=float(third[0,j]), median_haar_delta=float(cc[0]),
                                 affine_condition=float(np.linalg.cond(a))))
        layers[frame + "|oracle_metric_exact"] = exact
        layers[frame + "|pure_raw_drift"] = np.max(np.abs(pure - baseline), axis=0)
        layers[frame + "|oracle_metric_raw_drift"] = np.max(np.abs(exact - baseline), axis=0)
    npz_save(root / "losses" / (model + ".npz"), compress=True, **layers)
    json_save(root / "jobs" / (model + ".json"), rows)
    return rows, old_meta


def main():
    torch.set_num_threads(1)
    root = OUT / "CI_A"
    root.mkdir(parents=True, exist_ok=False)
    old = LAB16 / "ORTHO01"
    ids = historical_metrics() + list(EXTRA)
    rows, source = [], {}
    for model in PANEL:
        r, meta = run_model(model, ids, root, old)
        rows.extend(r)
        source[model] = meta
        print(root.name, model, len(r), flush=True)
    json_save(root / "manifest.json", dict(metrics=ids, step=.05, panel=source, qa_controls="orthogonal and exact A^T A passed under roundoff-only sensitivity floor; native drift separately retained"))
    csv_save(root / "condition_results.csv", rows)
    from collections import defaultdict
    accum = defaultdict(list)
    for row in rows:
        accum[row["frame"], row["metric"], row["condition"]].append(row)
    coverage = [dict(frame=f, metric=m, condition=c, n=len(rr), haar=sum(r["haar_challenger"] for r in rr),
                     any=sum(r["any_challenger"] for r in rr))
                for (f, m, c), rr in sorted(accum.items())]
    csv_save(root / "coverage.csv", coverage)
    paths = defaultdict(list)
    for r in rows:
        if r["condition"].startswith("path_"):
            paths[r["model"],r["frame"],r["metric"]].append(r)
    flips = []
    for (m,f,i), rr in sorted(paths.items()):
        rr.sort(key=lambda a: a["condition"])
        flags = [a["haar_challenger"] for a in rr]
        when = next((t for t,a in zip(PATH,flags) if a), None)
        flips.append(dict(model=m,frame=f,metric=i,first_grid_t=when,
                          recovered_after_first=bool(when is not None and any(not s for s in flags[flags.index(True):])),
                          at_full=bool(flags[-1])))
    csv_save(root / "first_flip.csv", flips)
    summarize_archive(root.name, [f for f in root.rglob("*") if f.is_file()],
                      [root / "coverage.csv", root / "first_flip.csv"])


if __name__ == "__main__":
    main()
