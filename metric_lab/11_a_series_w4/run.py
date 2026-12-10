"""Lab 11: the locked wave-4 rule (W4-Q05-v1) and its two controls on the 18 A-series NP runs.

The search, moment caches, deployment ranking and evaluation are the Lab 10 functions, called unchanged; this module only points
their input / output paths at this lab and declares the two things Lab 10 does not define for A models (below).  Nothing in
Lab 01-10 is written.

usage (from the repository root, py11)
  python metric_lab/11_a_series_w4/run.py payload                 blind payloads + separate eval files of the 18 frozen runs
  python metric_lab/11_a_series_w4/run.py blind --model A6        locked rule + controls of one model (truth-free)
  python metric_lab/11_a_series_w4/run.py evaluate                hash every blind file, THEN open T / R*
  python metric_lab/11_a_series_w4/run.py all --jobs 10           lock check, payload, every blind run, evaluate (logs in OUT/logs)
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
LAB10 = ROOT / "metric_lab" / "10_wave4_2_fourth_wave"
OUT = ROOT / "outputs" / "metric_lab" / "11_a_series_w4" / "A18r1"
RES = LAB / "results"
sys.path.insert(0, str(LAB10))

MODELS = ["A1", "A2", "A3", "A6", "A7", "A8", "A9", "A10", "A11"]
MODELS = MODELS + [m + "L" for m in MODELS]
LINEAR_IN_T = ("A2", "A6", "A9")          # same grouping as the A-series S7 gate
BUDGET_K2 = (400, 8)                      # Lab 08 S0 defines k = 3, 4, 6; k = 2 gets the k = 3, 4 budget


def leak_threshold(model):
    return 0.2 if model.rstrip("L") in LINEAR_IN_T else 0.3


def frozen_runs():
    return json.loads((ROOT / "outputs/a_series_stage_a/selected_runs.json").read_text(encoding="utf-8"))


def lab10():
    """import Lab 10 and redirect its writable paths to this lab"""
    from wave4 import common, moments, search, confirmation
    from wave2 import optimizers
    optimizers.BUDGET["S0"][2] = BUDGET_K2
    moments.CACHE = OUT / "moment_cache"
    search.BLIND = OUT / "blind"
    confirmation.PAY = OUT / "payload"
    confirmation.EV = OUT / "eval_only"
    lock = json.loads((LAB10 / "results" / "algorithm_lock_W4.json").read_text(encoding="utf-8"))
    confirmation.lock_rule = lambda: lock
    return confirmation


def runs():
    out = []
    for model in MODELS:
        out.append(dict(run_id=model, toy=model, model=model, cls="C" if model.endswith("L") else "B",
                        family=model.rstrip("L"), data_seed=20261006, train_seed=31))
    return out


def payload():
    """orchestrator: reads the S1 dataset (sees T), writes a truth-free payload and a separate eval file per run"""
    import numpy as np, torch
    from wave2.blind_inputs import _detect_bank
    from wave2.common import sha256
    frozen = frozen_runs()
    for r in runs():
        model = r["toy"]; out = OUT / "payload" / f"{model}.npz"
        if out.is_file():
            continue
        s = frozen[model]; ck = ROOT / s["checkpoint"]; lt = ROOT / s["latent"]; rd = ck.parents[1]
        ds = ROOT / "outputs" / "models" / "generate" / model / "s1_generate__dataset.npz"
        assert sha256(ds) == s["dataset_sha256"] and sha256(ck) == s["checkpoint_sha256"] and sha256(lt) == s["latent_sha256"], model
        with np.load(ds) as a:
            T = np.asarray(a["parameters"], float); x = np.asarray(a["x"], float)
            sid = np.asarray(a["subject_index"], int); counts = np.asarray(a["trial_counts"], int)
            y = np.asarray(a["y"] if "y" in a.files else a["choice"], float)
        with np.load(lt) as a:
            z = np.asarray(a["z"], float); splits = {k: np.asarray(a[k + "_ids"], int) for k in ("train", "validation", "test")}
            assert str(a["dataset_sha256"]) == sha256(ds) and str(a["checkpoint_sha256"]) == sha256(ck)
        st = torch.load(ck, map_location="cpu", weights_only=True)["extra_state"]["input_standardization"]
        if r["cls"] == "C":
            assert "y_mean" in st and "y_std" in st, model
        assert _detect_bank(x, counts) is None, "A-series designs are random X"
        meta = dict(toy=model, cls=r["cls"], checkpoint_file=str(ck), y_mean=float(st.get("y_mean", 0.0)),
                    y_std=float(st.get("y_std", 1.0)), x_domain=None,
                    hashes=dict(dataset=sha256(ds), checkpoint=sha256(ck), latent=sha256(lt)))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, z=z, x=x, y=y, subject_index=sid, counts=counts, starts=np.r_[0, np.cumsum(counts[:-1])],
                 split_train=splits["train"], split_validation=splits["validation"], split_test=splits["test"],
                 x_mean=np.asarray(st["x_mean"], float), x_std=np.asarray(st["x_std"], float), meta=np.array(json.dumps(meta)))
        ev = dict(T=T, test=splits["test"], meta=np.array(json.dumps(dict(toy=model, family=r["family"], variants=["s9", "s9_2"]))))
        k = z.shape[1]
        for v, stage in (("s9", "s8_supervised_rotation"), ("s9_2", "s8_2_supervised_rotation")):
            with np.load(rd / stage / "rotation.npz") as f:
                assert str(f["latent_sha256"]) == sha256(lt), (model, stage)
                ev.update({f"{v}|R_star": f["R_star"], f"{v}|z_center": f["z_train_mean"], f"{v}|t_mean": f["t_train_mean"],
                           f"{v}|t_std": f["t_train_std"], f"{v}|z_mean": f["global_z_mean"] if v == "s9_2" else np.zeros(k),
                           f"{v}|z_std": f["global_z_std"] if v == "s9_2" else np.ones(k)})
        (OUT / "eval_only").mkdir(parents=True, exist_ok=True)
        np.savez(OUT / "eval_only" / f"{model}.npz", **ev)
        print("payload", model, "k", k, "p", x.shape[1], flush=True)


def evaluate():
    """Lab 10 confirmation.evaluate with two additions: an undefined objective (no rotation) is kept as a failed run instead of
    raising, and L(R*) on the identical TRAIN objective gives the Lab 10 failure category."""
    import numpy as np, pandas as pd
    CF = lab10()
    from wave4 import search as SE
    from wave4.common import CAND, E02, sha256
    from wave4.eval_only.recovery import category
    from wave2.evaluate_recovery import matched
    from wave2.blind_inputs import to_v
    from wave2.optimizers import rel_dist
    RES.mkdir(exist_ok=True)
    files = [f for f in sorted(SE.BLIND.glob("CONF-A*/*/*.npz")) if ".tmp" not in f.name] + sorted(SE.BLIND.glob("CONF-A/*/deployment.json"))
    pd.DataFrame([dict(file=f.relative_to(OUT).as_posix(), sha256=sha256(f), bytes=f.stat().st_size) for f in files]).to_csv(RES / "locks.csv", index=False)
    print("locked", len(files), "blind files (truth opened only now)", flush=True)
    rows, per_run = [], []
    for r in runs():
        t = r["toy"]; pl = CF.load_conf_payload(t); ed = CF.ConfEval(t); thr = leak_threshold(t); sa = CF.stage_a(pl, ed)
        base = dict(toy=t, cls=r["cls"], family=r["family"], k=pl.k, p=pl.p, leak_threshold=thr)
        sup = {v: matched(ed.T[ed.test], (to_v(pl, v, pl.z[ed.test]) - ed.refs[v]["z_center"]) @ ed.refs[v]["R_star"].T) for v in ed.refs}
        dep = json.loads((SE.BLIND / "CONF-A" / t / "deployment.json").read_text())
        objectives = {}
        for batch, cid, M in (("CONF-A", CAND, "Q05"), ("CONF-A-D", CAND, "Q05"), ("CONF-A-CTRL", CAND, "Q01"), ("CONF-A-CTRL", E02, "Q01")):
            z = np.load(SE.job_path(batch, t, cid, M)); diag = json.loads(str(z["diag"]))
            for key, d in diag.items():
                v = d["variant"]; R = z[f"{key}|R"]
                row = dict(base, batch=batch, cid=cid, Q=M, key=key, variant=v, iseed=d["iseed"], sseed=d["sseed"], L_hat=d["f"],
                           supervised_MCC=sup[v]["MCC"], supervised_leak_max=sup[v]["leak_max"],
                           deploy_D=bool(batch == "CONF-A" and key == dep[v]["D_ranked"]),
                           deploy_fixed=bool(batch == "CONF-A" and key == dep[v]["fixed_pair"]))
                if R.shape != (pl.k, pl.k) or not np.all(np.isfinite(R)):
                    rows.append(dict(row, pass_lab05=False, pass_leak20=False, pass_leak30=False, category="undefined objective")); continue
                m = matched(ed.T[ed.test], to_v(pl, v, pl.z[ed.test]) @ R.T); gap = sup[v]["MCC"] - m["MCC"]
                ck = (cid, M, d["fidelity"], d["iseed"], d["mask"], v)
                if ck not in objectives:
                    objectives[ck] = float(SE.objective(pl, cid, M, d["fidelity"], d["iseed"], d["mask"], v)[0](ed.refs[v]["R_star"]))
                passed = bool(gap <= .05 and m["leak_max"] < thr)
                rows.append(dict(row, MCC=m["MCC"], MCC_min=m["min"], leak_max=m["leak_max"], leak_mean=m["leak_mean"], MCC_gap=gap,
                                 L_Rstar=objectives[ck], dist_to_Rstar=rel_dist(R, ed.refs[v]["R_star"]), pass_lab05=passed,
                                 pass_leak20=bool(gap <= .05 and m["leak_max"] < .2), pass_leak30=bool(gap <= .05 and m["leak_max"] < .3),
                                 abs_good=bool(m["MCC"] >= .9 and m["leak_max"] < thr),
                                 category=category(passed, d["f"], objectives[ck], .01 * (d["start_p95"] - d["start_min"]))))
        per_run.append(dict(base, stageA_R2_mean=float(sa.mean()), stageA_R2_min=float(sa.min()),
                            sup_MCC_s9=sup["s9"]["MCC"], sup_leak_s9=sup["s9"]["leak_max"], sup_MCC_s9_2=sup["s9_2"]["MCC"]))
        print("  evaluated", t, flush=True)
    pd.DataFrame(rows).to_csv(RES / "recovery.csv", index=False)
    pd.DataFrame(per_run).to_csv(RES / "runs.csv", index=False)


def run_all(jobs):
    logs = OUT / "logs"; logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", KMP_DUPLICATE_LIB_OK="TRUE",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def step(log, cmd, cwd=ROOT):
        t0 = time.time()
        with (logs / log).open("a", encoding="utf-8") as handle:
            handle.write(f"$ {' '.join(map(str, cmd[1:]))}   [{time.strftime('%Y-%m-%d %H:%M:%S')}]\n"); handle.flush()
            code = subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
            handle.write(f"exit={code} seconds={time.time() - t0:.0f}\n")
        print(f"{log}: exit={code} [{time.time() - t0:.0f}s] {time.strftime('%H:%M:%S')}", flush=True)
        return code

    me = str(Path(__file__).resolve())
    if step("00_lock_verify.log", [sys.executable, "freeze_algorithm.py", "--verify"], cwd=LAB10):
        raise SystemExit("W4 lock does not verify: nothing run")
    if step("01_payload.log", [sys.executable, me, "payload"]):
        raise SystemExit("payload failed")
    with ThreadPoolExecutor(jobs) as pool:           # largest searches first
        order = sorted(MODELS, key=lambda m: -len(frozen_runs()[m]["parameters"]))
        codes = list(pool.map(lambda m: step(f"blind_{m}.log", [sys.executable, me, "blind", "--model", m]), order))
    if any(codes):
        raise SystemExit(f"blind failures: {[m for m, c in zip(order, codes) if c]}; not evaluating")
    if step("02_evaluate.log", [sys.executable, me, "evaluate"]):
        raise SystemExit("evaluate failed")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("payload", "blind", "evaluate", "all"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    if a.step == "payload":
        lab10(); payload()
    elif a.step == "blind":
        lab10().blind(a.model)
    elif a.step == "evaluate":
        evaluate()
    else:
        run_all(a.jobs)
