"""Read and verify frozen observations. The evaluation NPZ is not opened here."""
from pathlib import Path
import traceback

import numpy as np

from .common import PANEL, json_save, load_json, locations, npz_save, sha


SOURCE_KEYS = {
    "z", "x", "y", "subject_index", "counts", "starts", "split_train",
    "split_validation", "split_test", "x_mean", "x_std", "meta",
}
DIRECT_KEYS = {
    "z", "x", "y", "counts", "starts", "subject_ids", "trial_ids",
    "train", "val_a", "val_d", "center", "scale", "response_kind", "fixed_bank",
}


def same(a, b, label):
    if not np.array_equal(a, b):
        raise ValueError(f"Frozen source mismatch: {label}")


def metadata(f, model):
    import json
    result = json.loads(str(f["meta"]))
    if result["toy"] != model or result["cls"] != ("C" if model.endswith("L") else "B"):
        raise ValueError("Payload model or response kind mismatch")
    return result


def prepare_one(root, direct, model, selected):
    source, evaluation = locations(root, model)
    if not evaluation.is_file():
        raise FileNotFoundError(evaluation)
    with np.load(source, allow_pickle=False) as f:
        if set(f.files) - {"fixed_bank"} != SOURCE_KEYS:
            raise ValueError(f"Unexpected source keys: {f.files}")
        meta = metadata(f, model)
        z, x, y, sid, counts, starts = (f[key] for key in (
            "z", "x", "y", "subject_index", "counts", "starts"))
        splits = {s: f[f"split_{s}"] for s in ("train", "validation", "test")}
        supplied_bank = f["fixed_bank"] if "fixed_bank" in f else None
    ds = root / "models" / "generate" / model / "s1_generate__dataset.npz"
    ck = Path(meta["checkpoint_file"])
    latent = ck.parents[1] / "s5_extract_z" / "latent.npz"
    files = {"dataset": ds, "checkpoint": ck, "latent": latent}
    hashes = {k: sha(p) for k, p in files.items()}  # Hash bytes only. No checkpoint deserialization.
    if hashes != meta["hashes"]:
        raise ValueError("S1/S3/S5 digest mismatch against payload provenance")
    if model in selected:
        for k, digest in hashes.items():
            if selected[model][f"{k}_sha256"] != digest:
                raise ValueError(f"Frozen selected run mismatch: {k}")
    if z.ndim != 2 or x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(z) != len(counts):
        raise ValueError("Invalid trial/subject dimensions")
    if not all(np.isfinite(a).all() for a in (z, x, y)) or not (counts > 0).all():
        raise ValueError("Invalid observation values/counts")
    if meta["cls"] == "B" and not np.isin(y, (0, 1)).all():
        raise ValueError("Binary response outside {0,1}")
    same(np.sort(np.concatenate(list(splits.values()))), np.arange(len(z)), "split partition")
    same(starts, np.r_[0, np.cumsum(counts[:-1])], "trial starts")
    same(sid, np.repeat(np.arange(len(z)), counts), "trial subject ordering")
    with np.load(ds, allow_pickle=False) as f:
        observed = "y" if meta["cls"] == "C" else "choice"
        same(f["x"], x, "actual stimuli")
        same(f[observed], y, "actual observed responses")
        same(f["subject_index"], sid, "S1 subject IDs")
        same(f["trial_counts"], counts, "S1 trial counts")
        tids = f["trial_index"]
    with np.load(latent, allow_pickle=False) as f:
        for k in ("dataset", "checkpoint"):
            if str(f[f"{k}_sha256"]) != hashes[k]:
                raise ValueError(f"S5 references wrong {k}")
        if str(f["context_mode"]) != "all_observed_trials":
            raise ValueError("Z not frozen all-context mode")
        same(f["z"], z, "S5 Z")
        for k, ids in splits.items():
            same(f[f"{k}_ids"], ids, f"S5 {k} IDs")
    is_bank = False
    bank = x[:counts[0]]
    if np.all(counts == counts[0]):
        xr = x.reshape(len(z), counts[0], x.shape[1])
        is_bank = all(np.array_equal(block, bank) for block in xr)
    if supplied_bank is not None:
        if not is_bank:
            raise ValueError("Claimed fixed bank does not align across subjects")
        same(bank, supplied_bank, "bank")
    order = np.random.default_rng(150031).permutation(np.sort(splits["validation"]))
    val_a, val_d = np.array_split(order, 2)
    ids = np.sort(np.r_[splits["train"], val_a, val_d])
    keep = np.isin(sid, ids)
    remap = np.full(len(z), -1, dtype=int)
    remap[ids] = np.arange(len(ids))
    cc = counts[ids]
    scale = z.std(axis=0, ddof=0)
    if not (scale > 1e-12).all():
        raise ValueError("Degenerate historical s9_2 scaler")
    dest = direct / f"{model}.npz"
    npz_save(dest, z=z[ids], x=bank if is_bank else x[keep], y=y[keep], counts=cc,
             starts=np.r_[0, np.cumsum(cc[:-1])], subject_ids=ids, trial_ids=tids[keep],
             train=remap[splits["train"]], val_a=remap[val_a], val_d=remap[val_d],
             center=z.mean(0), scale=scale, response_kind=np.array("binary" if meta["cls"] == "B" else "continuous"),
             fixed_bank=np.array(is_bank))
    return dict(model=model, status="ok", source_sha=sha(source), direct_sha=sha(dest),
                dataset_sha=hashes["dataset"], checkpoint_sha=hashes["checkpoint"], latent_sha=hashes["latent"],
                split_sha={k: __import__("hashlib").sha256(np.asarray(v, dtype="<i8").tobytes()).hexdigest()
                           for k, v in splits.items()},
                train=len(splits["train"]), val_a=len(val_a), val_d=len(val_d), test=len(splits["test"]),
                n_trials=int(cc.sum()), latent_dim=z.shape[1], x_dim=x.shape[1], fixed_bank=bool(is_bank),
                response_kind=meta["cls"], source=str(source))


def prepare(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    dest = output / "frozen_inputs"
    state = dest / "source_manifest.json"
    existing = load_json(state) if state.is_file() else {}
    selected_path = root / "a_series_stage_a" / "selected_runs.json"
    selected_digest = sha(selected_path)
    if existing and (existing["source_root"] != str(root) or existing["selected_runs_sha"] != selected_digest):
        raise ValueError("Changing frozen provenance requires a separate output root")
    selected = load_json(selected_path)
    if any(model not in selected for model in PANEL if model.startswith("A")):
        raise ValueError("Incomplete A18 frozen selection")
    results = existing.get("models", {})
    for model in PANEL:
        previous = results.get(model, {})
        target = dest / "direct" / f"{model}.npz"
        if previous.get("status") == "ok":
            if sha(target) != previous["direct_sha"]:
                raise ValueError(f"Frozen D export was modified: {model}")
            continue
        try:
            results[model] = prepare_one(root, dest / "direct", model, selected)
        except (OSError, ValueError, KeyError) as exc:
            results[model] = dict(model=model, status="error", error=str(exc), trace=traceback.format_exc())
        json_save(state, dict(source_root=str(root), selected_runs_sha=selected_digest, models=results))
        print(model, results[model]["status"], results[model].get("error", ""), flush=True)
    if any(item["status"] != "ok" for item in results.values()):
        raise ValueError("Unverified frozen inputs. See source_manifest.json")
