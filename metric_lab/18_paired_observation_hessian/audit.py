"""All-panel frozen provenance audit plus mathematical and live acceptance."""
from pathlib import Path
import subprocess
import sys

from common import (LAB, archive, guard, json_read, np, placement, sha,
                    write_csv, write_json)


OVERLAP = [
    ("Lab07/08 Q01", "wave4_2/measures.py and wave2/designs.py", "Actual paired Decoder AD; old pools/fidelity/weights/registry; reuse derivative and S0 conventions."),
    ("Lab12 W5col", "structure_cache.py and registry.py", "Cartesian integration; reuse legal stimulus columns, historical indicators and frame chain."),
    ("Lab13", "README_RESULTS.md", "Finite differences, Sobol, and Decoder calibration differ in estimator and/or integration."),
    ("Lab14", "directrot/metrics.py, latent_distribution.py; DMG03 lock", "Actual trial regression; use its FC and ZI source and locked historical baseline."),
    ("Lab15 DSC-M", "dsc/mixed_fields.py and frozen_decoder.py", "Real anchors; binary sigmoid AD and fixed-bank contrasts, not the required logit G/UU/UX panel."),
    ("Lab16", "ORTHO01", "Supervised feasibility; not a blind AD derivative cache."),
    ("Lab17 CI-B/E", "behavior17.py and CI00 coverage", "Actual-pair Decoder jets at different samples/caps, binary probability and metric studies; use historical eight-ID registry."),
]


def frozen_paths(root, model):
    return root / "direct" / f"{model}.npz", root / "frozen_decoder" / f"{model}.pt"


def validate_one(model, source_root, frozen_root, old):
    import torch
    source, _ = placement(source_root, model)
    direct, decoder = frozen_paths(frozen_root, model)
    assert sha(source) == old["source_sha"] and sha(direct) == old["direct_sha"]
    with np.load(source, allow_pickle=False) as raw, np.load(direct, allow_pickle=False) as blind:
        import json
        from paired_cache import KEYS
        assert set(blind.files) == KEYS
        m = json.loads(str(raw["meta"]))
        assert m["toy"] == model and m["cls"] == old["response_kind"]
        checkpoint = Path(m["checkpoint_file"])
        assert sha(checkpoint) == old["checkpoint_sha"] == m["hashes"]["checkpoint"]
        assert sha(checkpoint.parents[1] / "s5_extract_z/latent.npz") == old["latent_sha"]
        assert sha(source_root / "models/generate" / model / "s1_generate__dataset.npz") == old["dataset_sha"]
        ids = blind["subject_ids"]
        z = raw["z"]
        counts, starts = raw["counts"], raw["starts"]
        take = np.isin(raw["subject_index"], ids)
        assert np.array_equal(blind["z"], z[ids]) and np.array_equal(blind["counts"], counts[ids])
        assert np.array_equal(blind["starts"], np.r_[0, np.cumsum(counts[ids][:-1])])
        assert np.array_equal(blind["y"], raw["y"][take])
        assert np.array_equal(blind["center"], z.mean(0)) and np.array_equal(blind["scale"], z.std(0))
        train, va, vd = [ids[blind[s]] for s in ("train", "val_a", "val_d")]
        assert np.array_equal(train, raw["split_train"])
        assert np.array_equal(np.sort(np.r_[va, vd]), np.sort(raw["split_validation"]))
        assert len(np.unique(np.r_[train, va, vd])) == len(ids)
        assert not np.intersect1d(ids, raw["split_test"]).size
        xx = raw["x"]
        fixed = bool(blind["fixed_bank"])
        if fixed:
            bank = blind["x"]
            assert (counts == len(bank)).all()
            assert all(np.array_equal(xx[s:s + len(bank)], bank) for s in starts)
        else:
            assert np.array_equal(blind["x"], xx[take])
        with np.load(source_root / "models/generate" / model / "s1_generate__dataset.npz", allow_pickle=False) as origin:
            assert np.array_equal(blind["trial_ids"], origin["trial_index"][take])
        a = torch.load(checkpoint, weights_only=True, map_location="cpu")
        b = torch.load(decoder, weights_only=True, map_location="cpu")
        assert a["model_config"] == b["config"]
        assert set(b["state"]) == {k.removeprefix("decoder.") for k in a["model_state_dict"] if k.startswith("decoder.")}
        assert all(torch.equal(v, a["model_state_dict"]["decoder." + k]) for k, v in b["state"].items())
        for tag in ("x_mean", "x_std"):
            assert np.array_equal(b[tag], raw[tag])
        for tag in ("y_mean", "y_std"):
            assert b[tag] == m[tag]
        domain = m["x_domain"]
    return dict(old, decoder_sha=sha(decoder), x_domain=domain, source=str(source),
                actual_ids_verified=True, full_shared_bank=fixed)


def acceptance(run, source_root, frozen_root, models, jobs, chunk):
    from concurrent.futures import ThreadPoolExecutor
    old = json_read(frozen_root / "source_manifest.json")
    selected = source_root / "a_series_stage_a/selected_runs.json"
    assert sha(selected) == old["selected_runs_sha"]
    manifest_file = run / "manifest/source_manifest.json"
    cached = json_read(manifest_file)["models"] if manifest_file.exists() else {}
    def one(model):
        if model in cached:
            return model, cached[model]
        out = validate_one(model, source_root, frozen_root, old["models"][model])
        print("verified", model, "bank", out["fixed_bank"], flush=True)
        return model, out
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for model, row in pool.map(one, models):
            cached[model] = row
            write_json(manifest_file, dict(models=cached, source_root=str(source_root), frozen_root=str(frozen_root),
                                           selected_runs_sha=sha(selected)))
    write_csv(run / "results/audit_overlap.csv", (dict(lab=a, source=b, disposition=c) for a, b, c in OVERLAP))
    test_log = run / "logs/acceptance.log"
    test_log.parent.mkdir(parents=True, exist_ok=True)
    with test_log.open("w", encoding="utf-8") as fp:
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(LAB/"tests"), "-v"],
                       stdout=fp, stderr=subprocess.STDOUT, check=True)
    smoke = tuple(m for m in ("C1", "CR3", "A3", "A7", "C1L", "CR3L", "A3L", "A7L", "CR5", "CR5L") if m in models)
    def live(model):
        dest = run / "jobs" / model
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest / "smoke.json").exists():
            prior = dest / "run.log"
            if prior.exists():
                prior.replace(dest / f"attempt_{len(list(dest.glob('attempt_*.log')))+1}.log")
            with (dest / "run.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-B", str(__file__), str(manifest_file), model, str(dest),
                                str(chunk)], stdout=log, stderr=subprocess.STDOUT, check=True)
        return json_read(dest / "smoke.json")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        live_rows = list(pool.map(live, smoke))
    write_csv(run / "results/acceptance.csv", [{"test": "mathematical_and_firewall_suite", "pass": True},
                                             *live_rows])
    p = archive(run, [f for f in run.rglob("*") if f.is_file() and "archive" not in f.relative_to(run).parts])
    print("verified archive", p, flush=True)
    return p


def live(manifest, model, output, chunk):
    import torch
    from paired_cache import Decoder, collect, draw, materialize, moments
    cfg = json_read(manifest)
    dfile, wfile = frozen_paths(Path(cfg["frozen_root"]), model)
    row = cfg["models"][model]
    truth = placement(Path(cfg["source_root"]), model)[1]
    guard([dfile, wfile], output)
    try:
        truth.open("rb")
    except PermissionError:
        pass
    else:
        raise AssertionError("Truth path accessible in blind smoke")
    with np.load(dfile, allow_pickle=False) as payload:
        d = dict(payload)
    model_f = Decoder(wfile, d)
    ids = d["train"][:2]
    n = int(d["counts"][ids[0]]) if d["fixed_bank"] else 8
    pair = draw(d, ids, n, 31)["paired"]
    from wave4_2.measures import col_mask
    legal = col_mask(pair.x, row["x_domain"])
    g, h, ux = model_f.derive(pair, legal, chunk)
    Q = np.linalg.qr(np.random.default_rng(18).normal(size=(model_f.k, model_f.k)))[0]
    i = 0
    u = (pair.v[i] - d["center"]) / d["scale"] @ Q.T
    xs = torch.as_tensor((pair.x[i] - model_f.x_mean) / model_f.x_std, dtype=torch.float64)
    TQ = torch.as_tensor(Q, dtype=torch.float64)
    scale, center = (torch.as_tensor(d[s], dtype=torch.float64) for s in ("scale", "center"))
    direct_h = torch.func.hessian(lambda v: model_f.f(v @ TQ * scale + center, xs))(
        torch.as_tensor(u, dtype=torch.float64)).detach().numpy()
    rotated = Q @ (h[i] * np.outer(d["scale"], d["scale"])) @ Q.T
    np.testing.assert_allclose(rotated, direct_h, rtol=2e-7, atol=1e-10)
    blocks, info = moments(g, h, ux, legal, pair.weight)
    assert np.isfinite(info["traces"]["UU"])
    bank_error = None
    if d["fixed_bank"]:
        r = np.tile(np.arange(n), len(ids))
        s = np.repeat(ids, n)
        product = materialize(d, s, np.tile(np.repeat(ids[:1], n), len(ids)), r, pair.weight, False)
        control, _ = collect(model_f, product, row["x_domain"], chunk)
        bank_error = max(float(np.max(np.abs(a - control[name]))) for name, a in blocks.items())
        for name, a in blocks.items():
            np.testing.assert_allclose(control[name], a, rtol=1e-9, atol=1e-12)
    write_json(output / "smoke.json", {"test": "frozen_actual_AD", "model": model, "pass": True,
               "rows": len(pair.v), "full_bank": bool(d["fixed_bank"]), "bank_max_abs": bank_error,
               "frame_rotation_max_abs": float(np.max(np.abs(rotated-direct_h)))})


if __name__ == "__main__":
    live(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
