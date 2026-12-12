"""EVALUATION ONLY.  Independent high-fidelity re-ranking (README W6-05): is a wrong rotation that beats R* on the
search cache still better on independent D caches (fresh X rows, anchors and fit points; 64 anchors, 128 random X rows or
the full 500-row bank)?  Reads locked blind rotations and R*; never feeds back into a search.
usage: d_rerank.py --run-id W6A --model ... --dseeds 211 307"""
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import *                                                    # noqa


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--run-id", default="W6A")
    ap.add_argument("--model", nargs="+", default=list(MODELS)); ap.add_argument("--dseeds", nargs="+", type=int, default=[211, 307])
    a = ap.parse_args(); src = OUTROOT / a.run_id; out = OUTROOT / (a.run_id + "_D")
    CONFIG.update(n_x_random=128, n_x_bank=500); CONFIG["L"]["n_anchor"] = 64
    reg = Registry()
    for toy in a.model:
        dst = out / "manifest" / (toy + ".json"); dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists(): shutil.copy(src / "manifest" / (toy + ".json"), dst)
        d = pd.read_csv(src / "results" / "blind_recovery.csv"); d = d[d.toy == toy]
        rots = np.load(src / "results" / "found_rotations.npz"); ev = load_ev(src, toy); rows = []
        for (me, v), g in d.groupby(["measure", "variant"]):
            for s in a.dseeds:
                build_cache(out, toy, "I", me, v, s)
                eng = Engine(load_cache(cache_file(out, toy, "I", me, v, s))); b = reg.bind(calibration(reg, eng, s))
                with np.errstate(all="ignore"):
                    Fs = eng.F(ev[v + "|R_star"])
                    for r in g.itertuples():
                        key = f"{toy}|{me}|{v}|{r.metric}"
                        if key not in rots.files: continue
                        rows.append(dict(toy=toy, measure=me, variant=v, metric=r.metric, dseed=s, passed=r.pass_lab05,
                                         dL_C=r.dL_vs_Rstar, LD_found=b[r.metric](eng.F(rots[key])), LD_Rstar=b[r.metric](Fs)))
        atomic_csv(out / "results" / f"{toy}.csv", pd.DataFrame(rows)); print("drerank", toy, len(rows), flush=True)


if __name__ == "__main__":
    main()
