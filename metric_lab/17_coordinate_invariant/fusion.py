"""Blind CI-D over pre-locked proposal pools from behavior and distribution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from common17 import FRAMES, LAB, LAB15, OUT, PANEL, aligned_distance, csv_save, json_save, load_json, np, npz_save, sha
from blind17 import evaluate, lock_stage, split_draws, verify
from dsc.firewall import guard
from dsc.search import haar
from joint17 import METHODS, parts


def choose_parent(root):
    lock = verify(root)
    pools = {}
    for model in PANEL:
        if model not in lock["jobs"]:
            continue
        blind = load_json(root / "jobs" / model / "blind.json")
        for d in blind["results"]:
            if "val_a_blind_gain" in d:
                pools.setdefault((d["frame"], d["config"]), []).append(d["val_a_blind_gain"])
    chosen = {}
    for frame in FRAMES:
        candidates = [(sum(v)/len(v), config) for (f,config),v in pools.items() if f == frame and len(v)==30]
        if not candidates:
            raise ValueError(f"Missing complete blind parent objective for {frame}")
        chosen[frame] = sorted(candidates,key=lambda x:(-x[0],x[1]))[0][1]
    return chosen


def worker(args):
    job = Path(args.job)
    pp = [Path(p) for p in (args.payload, args.moments, args.b_rots, args.c_rots, args.config)]
    guard(pp, job, [Path(sys.base_prefix), LAB, Path(np.__file__).parents[1]])
    options = load_json(pp[-1])
    configuration = options["components"]
    expected = args.digest
    if sha(pp[0]) != expected:
        raise ValueError("Frozen Z file changed")
    with np.load(pp[0], allow_pickle=False) as f:
        z = f["z"]
        scale = f["scale"]
        v = [z, (z-f["center"])/scale]
        usage = split_draws((f["train"], f["val_a"], f["val_d"]), (1024,512,512), options["seed"])
    k = z.shape[1]
    q = np.concatenate((np.eye(k)[None], haar(k, 64 if k <= 4 else 128, options["search_seed"])))
    vv = {frame: [value[ids] for ids in usage] for frame,value in zip(FRAMES,v)}
    row, arrays = [], {}
    with np.load(pp[1], allow_pickle=False) as stats, np.load(pp[2], allow_pickle=False) as b, np.load(pp[3], allow_pickle=False) as c:
        obj = parts(vv,stats,configuration,q)
        for frame in FRAMES:
            bm, cm = configuration[frame]
            proposal = np.concatenate((q,b[f"{frame}|{bm}|finalists"],c[f"{frame}|{cm}|finalists"]))
            t,a,d = obj[frame]
            for m in METHODS:
                values = t[m](proposal)
                idx = np.argsort(values,kind="stable")
                finalists = []
                for i in idx:
                    r = proposal[i]
                    if all(aligned_distance(r, p) > .035 for p in finalists):
                        finalists.append(r)
                    if len(finalists) >= 4:
                        break
                fs = np.asarray(finalists)
                f = f"{frame}|{m}|"
                arrays[f+"R"] = fs[0]
                arrays[f+"finalists"] = fs
                val_scores = d[m](fs)
                ia = int(np.argmin(val_scores))
                arrays[f+"DEP"] = fs[ia]
                va_scores = a[m](q)
                gain = (np.median(va_scores) - a[m](fs[:1])[0]) / max(float(np.ptp(va_scores)),1e-10)
                row.append(dict(frame=frame,config=m,status="ok",val_a_blind_gain=float(gain),
                                val_d_best=ia, proposals=len(proposal), val_d_losses=val_scores.tolist()))
    npz_save(job/"rotations.npz", compress=True, **arrays)
    json_save(job/"blind.json",dict(results=row))


def main(args):
    b, c = OUT/args.b_run, OUT/args.c_run
    bl, cl = verify(b), verify(c)
    if args.fixed_parent:
        locked = OUT / args.fixed_parent
        verify(locked)
        components = load_json(locked/"manifest.json")["components"]
    else:
        b_choice, c_choice = choose_parent(b), choose_parent(c)
        components = {f: [b_choice[f], c_choice[f]] for f in FRAMES}
    root = OUT/args.run_id
    root.mkdir(exist_ok=False)
    config = root/"manifest.json"
    json_save(config,dict(components=components,methods=METHODS, seed=args.seed, search_seed=args.search_seed, fixed_parent=args.fixed_parent,
                         parent_sha={p.name:sha(p/"candidate_lock.json") for p in (b,c)}))
    ori = load_json(LAB15/"frozen_inputs/source_manifest.json")["models"]
    def one(model):
        job=root/"jobs"/model
        job.mkdir(parents=True)
        if model not in bl["jobs"] or model not in cl["jobs"]:
            return dict(model=model,status="missing_locked_parent")
        f=b/"jobs"/model
        g=c/"jobs"/model
        payload=LAB15/"frozen_inputs"/"direct"/f"{model}.npz"
        with (job/"run.log").open("w",encoding="utf-8") as fp:
            r=subprocess.run([sys.executable,"-B",__file__,"--job",str(job),"--payload",str(payload),
                   "--moments",str(f/"moments.npz"),"--b-rots",str(f/"rotations.npz"),
                   "--c-rots",str(g/"rotations.npz"),"--config",str(config),"--digest",ori[model]["direct_sha"]],
                   stdout=fp,stderr=subprocess.STDOUT)
        status = dict(model=model,status="ok" if r.returncode==0 else "error",exit=r.returncode)
        if r.returncode==0:
            status["hash"]={p.name:sha(p) for p in job.iterdir()}
        print("CI_D",model,status["status"],flush=True)
        return status
    jobs={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for s in pool.map(one,PANEL):
            jobs[s["model"]]=s
            json_save(root/"job_status.json",jobs)
    csv_save(root/"job_status.csv", list(jobs.values()))
    lock_stage(root,jobs)
    subprocess.run([sys.executable,"-B",str(LAB/"blind17.py"),"--evaluate",str(root)],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("job","payload","moments","b-rots","c-rots","config","digest"):
        parser.add_argument("--"+field)
    parser.add_argument("--b-run", default="CI_B_E")
    parser.add_argument("--c-run", default="CI_C")
    parser.add_argument("--fixed-parent")
    parser.add_argument("--run-id", default="CI_D")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--search-seed", type=int, default=31)
    cmd=parser.parse_args()
    if cmd.job:
        worker(cmd)
    else:
        main(cmd)
