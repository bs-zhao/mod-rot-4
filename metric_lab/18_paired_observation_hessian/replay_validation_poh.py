"""Repair the ZI validation split without changing any TRAIN search."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys

from common import (LAB, OUT, guard, json_read, np, sha, unseal, write_json, write_npz)
from metrics_adapter import Objectives, WITH_ZI
from paired_cache import cohorts
from search_poh import library, rel_dist
from structure_cache import frame_moments
from directrot import latent_distribution as zi


TENSOR_NAMES = ("cache.npz", "sampled_rows.npz", "support.json")
JOB_FILES = ("blind.json", "rotations.npz", *TENSOR_NAMES)


def one(source, target, toy):
    cfg = json_read(target/"manifest/config.json")
    src = source/"jobs"/toy
    out = target/"jobs"/toy
    out.mkdir(parents=True,exist_ok=True)
    dfile = Path(cfg["frozen_root"])/"direct"/f"{toy}.npz"
    guard([dfile,src/"blind.json",src/"rotations.npz",*(src/f for f in TENSOR_NAMES)],out)
    if sha(dfile)!=cfg["sources"][toy]["direct_sha"]:
        raise ValueError("Observed input digest changed")
    with np.load(dfile,allow_pickle=False) as f:
        data = dict(f)
    ids = cohorts(data,cfg["seed"],cfg["subjects"],cfg["wave"])["train"]
    k = data["z"].shape[1]
    Q = library(k,cfg["seed"])
    with np.load(src/"rotations.npz",allow_pickle=False) as f:
        arrays = dict(f)
    with np.load(src/"cache.npz",allow_pickle=False) as f:
        moments = dict(f)
    metadata = json_read(src/"blind.json")
    for frame in cfg["frames"]:
        scale = data["scale"] if frame=="s9_2" else np.ones(k)
        entropy,_ = zi.state(data["z"][ids] / scale,cfg["seed"])
        for row in metadata["rows"]:
            if row["frame"] != frame or row["metric"] != WITH_ZI or row["status"] != "ok":
                continue
            measure = row["measure"]
            prefix = f"{frame}|{measure}|{WITH_ZI}|"
            candidates = arrays[prefix+"finalists"]
            val = {}
            for split in ("val_a","val_d"):
                tag = f"{split}|{measure}|"
                blocks = frame_moments({name[len(tag):]:moment for name,moment in moments.items()
                                        if name.startswith(tag) and not name.endswith("|UX_COMMON")},scale)
                val[split] = Objectives(blocks,entropy)
            ra = arrays[prefix+"train"]
            a,d = (val[s].measure(WITH_ZI,candidates) for s in ("val_a","val_d"))
            if not (np.isfinite(a).all() and np.isfinite(d).all()):
                raise ValueError(f"Invalid fixed-TRAIN ZI validation score for {toy}")
            vd = candidates[int(np.argmin(d))]
            ref = val["val_a"].measure(WITH_ZI,Q)
            raw = val["val_a"].measure(WITH_ZI,ra)
            row.update(val_a_gain=float((np.median(ref)-raw)/max(float(np.std(ref)),1e-12)),
                       val_d_train_R=val["val_d"].measure(WITH_ZI,ra),val_d_loss=float(np.min(d)),
                       final_distance=rel_dist(ra,vd))
            arrays.update({prefix+"val_d":vd,prefix+"loss_val_a":a,prefix+"loss_val_d":d})
    metadata["zi_validation"] = "single TRAIN-derived state for both VAL splits"
    expected = json_read(src/"support.json")
    for name in TENSOR_NAMES:
        shutil.copyfile(src/name,out/name)
    for name,digest in expected["checksums"].items():
        if sha(out/name) != digest:
            raise ValueError(f"Reused cache differs: {toy}/{name}")
    write_npz(out/"rotations.npz",**arrays)
    write_json(out/"blind.json",metadata)
    # The parent hashes the descriptor after this isolated worker exits.


def replay(source, target):
    seal=unseal(source)
    if (target/"locks/blind_lock.json").exists():
        unseal(target)
        return
    cfg=json_read(source/"manifest/config.json")
    cfg["zi_validation"]="TRAIN state fixed in VAL-A and VAL-D"
    cfg["source_screening_lock"]=sha(source/"locks/blind_lock.json")
    cfg["validation_replay_code"]=sha(Path(__file__))
    config=target/"manifest/config.json"
    write_json(config,cfg)
    shutil.copyfile(source/"manifest/expected_jobs.csv",target/"manifest/expected_jobs.csv")
    (target/"registry").mkdir(exist_ok=True)
    shutil.copyfile(source/"registry/candidate_registry.csv",target/"registry/candidate_registry.csv")
    write_json(target/"manifest/replay_parent.json",dict(lock=cfg["source_screening_lock"],source=source.name,
               operation="Re-rank pre-existing TRAIN finalists on validation using TRAIN ZI. Other files inherited.",
               archived_inputs={key:value for key,value in seal.items() if key.startswith("jobs/")}))
    from subprocess import run
    def job(toy):
        out=target/"jobs"/toy
        out.mkdir(parents=True,exist_ok=True)
        with (out/"run_1.log").open("w",encoding="utf-8") as fp:
            run([sys.executable,"-B",str(LAB/"replay_validation_poh.py"),str(source),str(target),toy],
                stdout=fp,stderr=fp,check=True)
        row=dict(model=toy,status="ok",exit=0,config_sha=sha(config),
                 files={f:sha(out/f) for f in JOB_FILES})
        write_json(out/"done.json",row)
        print("Replayed",toy,flush=True)
        return {k:v for k,v in row.items() if k!="files"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        status=list(pool.map(job,cfg["models"]))
    from common import write_csv
    write_csv(target/"results/job_status.csv",status)


if __name__=="__main__":
    if len(sys.argv)==4:
        one(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    else:
        replay(OUT/"POH01",OUT/"POH01R")
