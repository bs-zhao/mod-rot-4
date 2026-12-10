"""Read existing frozen payloads; every new artifact belongs to Lab 12.
No generation, training, S7, S8 or historical result is changed.
"""
import os, sys, json, hashlib
from pathlib import Path
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key,"1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK","TRUE")
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[1]
for p in (ROOT/"metric_lab/08_wave4_2_second_wave",ROOT/"metric_lab/07_unified_benchmark",
          ROOT/"metric_lab/03_s9_metric_curves",ROOT/"metric_lab/06_wave1_screen",
          ROOT/"nn/src",ROOT/"models/src"):
    sys.path.insert(0,str(p))

import numpy as np
from wave2.common import PRIMARY, sha256
from wave2.blind_inputs import BlindPayload
from wave2.optimizers import BUDGET
BUDGET["S0"][2]=(400,8)
BUDGET["S1"][2]=(2000,40)
# All registered, previously completed A18 models, not the unfinished A5 pair.
ABASE=("A1","A2","A3","A6","A7","A8","A9","A10","A11")
AMODELS=ABASE+tuple(m+"L" for m in ABASE)
MODELS=tuple(PRIMARY)+AMODELS
VARIANTS=("s9","s9_2")
A11ROOT=ROOT/"outputs/metric_lab/11_a_series_w4/A18r1"
OLD=ROOT/"outputs/metric_lab/08_wave4_2_second_wave/W2r1"
LINEAR={"C1","C2","C3","A2","A6","A9"}
def threshold(toy): return .2 if toy.removesuffix("L") in LINEAR else .3

def path_for(out,toy,truth=False):
    name=toy+".npz"; sub="eval_only" if truth else "blind_payload"
    local=out/sub/name
    if local.is_file(): return local
    if toy.startswith("A"):
        return A11ROOT/("eval_only" if truth else "payload")/name
    return OLD/sub/name

def prepare(out,toy):
    if toy.startswith("A"):
        for truth in (False,True):
            if not path_for(out,toy,truth).is_file():
                raise FileNotFoundError("Missing frozen A payload: run Lab 11 payload first, do not retrain: "+toy)
    else:
        if not path_for(out,toy).is_file():
            from wave2 import blind_inputs as bi
            bi.PAYLOAD_DIR=out/"blind_payload"
            bi.extract_payload(toy)
        if not path_for(out,toy,True).is_file():
            from wave2 import evaluate_recovery as er
            er.EVAL_DIR=out/"eval_only"
            er.extract_eval(toy)
    pl=load_pl(out,toy)
    if sha256(Path(pl.checkpoint_file))!=pl.hashes["checkpoint"]:
        raise ValueError("checkpoint hash mismatch: "+toy)
    ev=load_ev(out,toy)
    if not np.array_equal(pl.splits["test"],ev["test"]): raise ValueError("split mismatch")
    if len(ev["T"])!=len(pl.z) or ev["T"].shape[1]!=pl.k:
        raise ValueError("latent/parameter mismatch")
    return dict(toy=toy,k=pl.k,p=pl.p,hashes=pl.hashes,
                payload_sha256=sha256(path_for(out,toy)),
                eval_sha256=sha256(path_for(out,toy,True)))

def load_pl(out,toy):
    with np.load(path_for(out,toy),allow_pickle=False) as a:
        m=json.loads(str(a["meta"]))
        # Fail closed if unexpected truth keys occur.
        if set(a.files)&{"T","parameters","R_star"}: raise ValueError("truth-bearing payload")
        return BlindPayload(m["toy"],m["cls"],a["z"],a["x"],a["y"],a["subject_index"],a["counts"],a["starts"],
            {k:a["split_"+k] for k in ("train","validation","test")},a["x_mean"],a["x_std"],
            float(m["y_mean"]),float(m["y_std"]),m["checkpoint_file"],a["fixed_bank"] if "fixed_bank" in a.files else None,
            m["x_domain"],m["hashes"])

def load_ev(out,toy):
    with np.load(path_for(out,toy,True),allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def frame(pl,variant):
    if variant=="s9": return np.zeros(pl.k),np.ones(pl.k)
    if variant=="s9_2": return pl.z.mean(0),pl.z.std(0)
    raise ValueError(variant)

def code_digest():
    h=hashlib.sha256()
    dependencies=[
        "metric_lab/03_s9_metric_curves/s9curves/metrics152.py",
        "metric_lab/03_s9_metric_curves/s9curves/oracle.py",
        "metric_lab/06_wave1_screen/wave1/library.py",
        "metric_lab/07_unified_benchmark/wave4_2/metrics.py",
        "metric_lab/07_unified_benchmark/wave4_2/surfaces.py",
        "metric_lab/08_wave4_2_second_wave/wave2/optimizers.py",
        "metric_lab/08_wave4_2_second_wave/wave2/evaluate_recovery.py",
        "metric_lab/08_wave4_2_second_wave/wave2/blind_inputs.py",
        "models/src/modrot4/model_specs.py",
        "models/src/modrot4/a_series.py",
        "nn/src/modrot4_nn/net/discrete.py"]
    for f in sorted(list(LAB.glob("*.py"))+[ROOT/p for p in dependencies]):
        h.update(f.relative_to(ROOT).as_posix().encode()); h.update(f.read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()
def write_npz(path,**arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**arr); tmp.replace(path)
def write_json(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def cache_path(out,toy,arm,seed):
    return out/"cache"/arm/toy/f"i{seed}.npz"
def load_cache(out,toy,arm,seed,variant):
    from structure_cache import frame_moments
    with np.load(cache_path(out,toy,arm,seed),allow_pickle=False) as a:
        m=json.loads(str(a["meta"])); blocks={k:a[k] for k in a.files if k not in ("meta","z_scale")}
        if m["code"]!=code_digest(): raise ValueError("stale cache, use a fresh --run-id")
        # Analytic moments already in standardised true T coordinates.
        if arm=="I" and variant=="s9_2": blocks=frame_moments(blocks,a["z_scale"])
    return blocks,m
