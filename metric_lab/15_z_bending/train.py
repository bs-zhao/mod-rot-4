"""Retrain an NP with the unchanged repository code; only the output root moves to Lab 15.  python train.py toy:beta[:repeat] ..."""
import sys, time, traceback; from bend import *
sys.path[:0] = [str(WT / "nn/src"), str(WT / "nn")]; from modrot4_nn import pipeline as P
P.dataset_path = lambda m: SRC / "models/generate" / m / "s1_generate__dataset.npz"; P.precheck_path = lambda m: SRC / "models/precheck" / m / "s2_precheck__report.json"; P.run_dir = lambda a: OUT / "nn" / a.model / P.condition(a) / f"repeat{a.repeat:02d}"
from modrot4_nn.cli import parse_args; import s3_train, s5_extract_z
for a in sys.argv[1:]:
    toy, beta, *rep = a.split(":"); k = truth(toy).shape[1]; args = parse_args("lab15", ["--model", toy, "--latent-dim", str(k), "--beta", beta, "--repeat", rep[0] if rep else "1", "--log-every", "50"]); t0 = time.time()
    try:
        if not P.train_path(args).exists(): s3_train.train(args)
        if not P.latent_path(args).exists(): s5_extract_z.extract(args)
        z = np.load(P.latent_path(args)); ref = np.load(main_run(toy)[2]); assert np.array_equal(z["train_ids"], ref["train_ids"]) and np.array_equal(z["test_ids"], ref["test_ids"]); print("DONE", a, f"{time.time()-t0:.0f}s sd", z["z"].std(0).round(3), flush=True)
    except Exception: traceback.print_exc(); print("FAILED", a, flush=True)
