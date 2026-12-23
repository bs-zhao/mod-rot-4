"""Recheck the historical rotations, then rerun Lab 12's exact P solver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

from common17 import (
    FRAMES, OUT, PANEL, W5, aligned_distance, csv_save, historical_metrics, json_save,
    match, np, npz_save, ok, records, sha, summarize_archive, truth_inputs,
)
from io_adapter import code_digest, load_cache
from registry import Registry
from search import solve


def measure(t, study, frame, q, leakage):
    v = study["z"] if frame == "s9" else study["scaled"]
    star = study[frame + "_star"]
    original, _ = ok(t, v, star, q @ star, leakage)
    actual = match(t, v @ star.T @ q.T)[0]
    return original, actual["MCC"], actual["leak_max"]


def job(model, ids, root, fresh, reference):
    cohort, threshold = truth_inputs(model)
    tr, te = cohort["train"], cohort["test"]
    t = te["T"]
    stdt = (t - tr["T"].mean(0)) / tr["T"].std(0)
    payload = W5 / "oracle_search" / model / "i31_s31_P.npz"
    cache = W5 / "cache/O" / model / "i31.npz"
    arm, _ = load_cache(W5, model, "O", 31, "s9")
    r = Registry(arm)
    summary, rotations = [], {}
    with np.load(payload, allow_pickle=False) as f:
        setup = json.loads(str(f["settings"]))
        if (setup["code"], setup["cache_sha256"], setup["sseed"], setup["budget"]) != (
                code_digest(), sha(cache), 31, "P"):
            raise ValueError("W5col provenance mismatch")
        stored = {(d["metric"], d["variant"]): d["tag"] for d in json.loads(str(f["rows"]))}
        for invariant in ids:
            objective = r.objective(invariant)
            result = solve(objective, t.shape[1], 31, "P") if fresh else None
            for frame in FRAMES:
                old = reference[model, frame, invariant]
                saved = f[stored[invariant, frame] + "|R"]
                q = result["R"] if fresh else saved
                if q is None:
                    summary.append(dict(model=model, frame=frame, metric=invariant, status=result["status"], passed=False))
                    continue
                original, tm, tl = measure(t, te, frame, q, threshold)
                oracle = match(t, stdt @ q.T)[0]
                passed = original and oracle["MCC"] >= .95 and oracle["leak_max"] < .2
                rm = float(objective(q))
                d1 = rm - float(old["L_hat"])
                close = abs(d1) <= 2e-10
                if not fresh:
                    if not close or abs(float(objective(np.eye(len(q)))) - float(old["L_identity"])) > 2e-10:
                        raise ValueError("Saved historical metric reevaluation disagrees")
                    for field, val in (("ideal_MCC", oracle["MCC"]), ("ideal_leak", oracle["leak_max"]),
                                       ("transfer_MCC", tm), ("transfer_leak", tl)):
                        if abs(float(old[field]) - val) > 2e-10:
                            raise ValueError(f"Saved recovery column mismatch: {field}")
                summary.append(dict(model=model, frame=frame, metric=invariant, status="ok", passed=passed,
                   historical_pass=old["practical"] == "True", same_loss=close, loss_difference=d1,
                   signed_permutation_distance=aligned_distance(q, saved), ideal_mcc=oracle["MCC"],
                   ideal_leakage=oracle["leak_max"], transfer_mcc=tm, transfer_leakage=tl,
                   orth_error=float(np.linalg.norm(q @ q.T - np.eye(len(q))))))
                if fresh:
                    rotations[f"{frame}|{invariant}"] = q
    if fresh:
        npz_save(root / "rotations" / f"{model}.npz", compress=True, **rotations)
    json_save(root / "jobs" / f"{model}.json", summary)
    print(root.name, model, len(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    ids = historical_metrics()
    if len(ids) != 8:
        raise ValueError("Expected eight full-panel historical W5col metrics")
    source = W5 / "results/oracle_recovery.csv"
    reference = {(x["toy"], x["variant"], x["metric"]): x for x in records(source)}
    root = OUT / ("CI00_fresh" if args.fresh else "CI00")
    root.mkdir(parents=True, exist_ok=False)
    json_save(root / "manifest.json", dict(cache_code=code_digest(), metrics=ids, original_results_sha=sha(source),
              search_mode="fresh_same_budget" if args.fresh else "archived_rotations_verified", models=PANEL,
              search_inputs={m: sha(W5/"oracle_search"/m/"i31_s31_P.npz") for m in PANEL}))
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [r for seq in pool.map(lambda m: job(m, ids, root, args.fresh, reference), PANEL) for r in seq]
    csv_save(root / "results.csv", rows)
    summary = []
    for mid in ids:
        for frame in FRAMES:
            matching = [a for a in rows if a["metric"] == mid and a["frame"] == frame]
            summary.append(dict(metric=mid, frame=frame, n=len(matching), practical=sum(r["passed"] for r in matching),
                 losses_reproduced=sum(r.get("same_loss", False) for r in matching),
                 max_orth_error=max(r.get("orth_error", 0) for r in matching)))
    csv_save(root / "coverage.csv", summary)
    summarize_archive(root.name, [f for f in root.rglob("*") if f.is_file()], [root / "coverage.csv"])


if __name__ == "__main__":
    main()
