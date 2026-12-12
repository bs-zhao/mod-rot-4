"""Orchestrator: registers the run, runs blind workers (separate firewalled processes), then lock -> evaluate -> archive.  --phase blind|all"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from directrot.io import *
ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--phase", default="all"); ap.add_argument("--budget", default="P"); ap.add_argument("--frame", nargs="+", default=list(FRAMES)); a = ap.parse_args()
cfg = json.loads((LAB / "configs/waves.json").read_text(encoding="utf-8"))[a.run_id]; out = paths()[1]; R = out / a.run_id; py = [sys.executable, "-W", "ignore", str(LAB / "run.py")]; (R / "logs").mkdir(parents=True, exist_ok=True)
if not (R / "hypothesis.md").is_file():
    from directrot.metrics import registry
    (R / "hypothesis.md").write_text(f"# {a.run_id} ({cfg['wave']})  registered {time.strftime('%FT%TZ', time.gmtime())}\n\n{cfg.get('hypothesis', 'smoke')}\n\nSpecs: {cfg['specs']}; seeds {cfg['seed']}/{cfg['search_seed']}; budget {a.budget}; all 30 models, frames {a.frame}.\n", encoding="utf-8")
    save_csv(R / "registry/metric_registry.csv", pd.DataFrame([dict(id=m, needs="+".join(n)) for m, (f, n) in registry().items()])); save_json(R / "manifest/config.json", dict(cfg, code=code_digest(), budget=a.budget, git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=LAB, capture_output=True, text=True).stdout.strip()))
order = sorted(PANEL, key=lambda t: t not in ("C3", "C3L")); ps = []                              # k = 6 first; workers share the list, job locks keep them apart
for w in range(a.jobs):
    lst = order[w::a.jobs] + [t for q in range(a.jobs) if q != w for t in reversed(order[q::a.jobs])]
    ps.append(subprocess.Popen(py + ["blind", "--run-id", a.run_id, "--budget", a.budget, "--frame", *a.frame, "--model", *lst], stdout=open(R / "logs" / f"blind_{w}.log", "a"), stderr=subprocess.STDOUT))
rc = [p.wait() for p in ps]; print("blind exit codes", rc, flush=True)
if any(rc): sys.exit(1)
if a.phase == "all":
    for s in ("lock", "evaluate", "archive"):
        r = subprocess.run(py + [s, "--run-id", a.run_id], capture_output=True, text=True); (R / "logs" / f"{s}.log").write_text(r.stdout + r.stderr, encoding="utf-8"); print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
        if r.returncode: sys.exit(1)
