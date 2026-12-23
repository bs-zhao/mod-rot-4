"""Read-only historical cache audit and matched relative rotation probes."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import re
import sys

from run import LAB, OUT, REPO, SOURCE_OUTPUT, FRAMES, PANEL, sha, get, load_json, json_save, csv_save, pack
from orthogonal import Moments, aligned
import numpy as np
from scipy.stats import spearmanr

OLD = REPO / "metric_lab/12_functional_structure"
sys.path[:0] = [str(OLD)]
from io_adapter import code_digest, load_cache
from structure_metrics import Features, REG
from registry import Registry, IDS


def rows(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def library(k):
    rng = np.random.default_rng([16, 2, k])
    q, r = np.linalg.qr(rng.normal(size=(128, k, k)))
    q *= np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    nearby = []
    for degrees in (10, 20):
        theta = np.deg2rad(degrees)
        for i in range(k):
            for j in range(i + 1, k):
                x = np.eye(k)
                x[i, i] = x[j, j] = np.cos(theta)
                x[j, i] = np.sin(theta)
                x[i, j] = -np.sin(theta)
                nearby.extend((x, x.T))
    return np.concatenate((np.eye(k)[None], q, nearby))


def compare(oracle, decoder, k):
    m = k * (k - 1)
    def rate(s, tail):
        base = s[0]
        tolerance = 1e-9 * max(1., abs(base))
        d = s[tail] - base
        return float(np.mean(d < -tolerance)), float(d.min()), float(np.ptp(d))
    out = {}
    for name, subset in (("haar", slice(1, 129)), ("10deg", slice(129, 129+m)),
                         ("20deg", slice(129+m, 129+2*m))):
        o, d = rate(oracle, subset), rate(decoder, subset)
        out.update({f"oracle_lower_{name}": o[0], f"decoder_lower_{name}": d[0],
                    f"oracle_best_delta_{name}": o[1], f"decoder_best_delta_{name}": d[1],
                    f"oracle_spread_{name}": o[2], f"decoder_spread_{name}": d[2]})
    if np.ptp(oracle[1:]) > 1e-12 and np.ptp(decoder[1:]) > 1e-12:
        out["all_probe_rank_correlation"] = float(spearmanr(oracle[1:], decoder[1:]).statistic)
    else:
        out["all_probe_rank_correlation"] = None
    return out


def summarize_rank(legacy):
    result, selected = [], {}
    for wave in ("W5pilot", "W5col", "W5robust"):
        path = legacy / wave / "results"
        local = {r["metric"]: r for r in rows(path / "oracle_rank.csv")}
        source = path / "oracle_recovery.csv"
        groups = defaultdict(lambda: defaultdict(list))
        if source.is_file():
            for r in rows(source):
                groups[(r["metric"], r["variant"])][r["toy"]].append(r["practical"] == "True")
        for frame in FRAMES:
            global_perfect = [name for (name, frame0), data in groups.items()
                              if frame0 == frame and len(data) == len(PANEL) and all(all(a) for a in data.values())]
            result.append(dict(wave=wave, frame=frame, registered_local=len(local),
                               local_perfect_30=sum(int(r["perfect"]) == 30 for r in local.values()),
                               local_marginal_30=sum(int(r["marginal"]) == 30 for r in local.values()),
                               global_practical_30=len(global_perfect) if source.is_file() else None,
                               global_practical_metrics=";".join(sorted(global_perfect))))
            if wave == "W5col":
                selected[frame] = set(global_perfect)
    return result, sorted(set.intersection(*selected.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="O02", choices=("O02", "O02r1", "O02r2"))
    root = OUT / parser.parse_args().run_id
    source = Path("D:/Projects/rotation/mod-rot-4/outputs/metric_lab/12_functional_structure")
    legacy = source / "W5col"
    prior = OUT / "ORTHO01"
    manifest = load_json(prior / "source_manifest.json")
    old_summary, metrics = summarize_rank(source)
    if not metrics:
        raise ValueError("No complete historical Oracle metric")
    components = sorted({x for metric in metrics if "[" in metric for x in re.split(r"[+]", metric.split("[", 1)[1][:-1])
                         if x in REG and x not in metrics})
    if any(m not in IDS for m in metrics):
        raise ValueError("Unhandled historical objective registry")
    root.mkdir(parents=True, exist_ok=False)
    csv_save(root / "legacy_summary.csv", old_summary)
    metadata = dict(cache_code_sha=code_digest(), checked_source=str(source), seed=31, metrics=metrics,
                    ablations=components, kind="post-hoc paired relative rotations under stored measures", files={})
    historical = {(r["toy"], r["variant"], r["metric"]): float(r["L_identity"])
                  for r in rows(legacy / "results/oracle_recovery.csv") if r["L_identity"]}
    probes = []
    for model in PANEL:
        for arm in ("I", "O"):
            p = legacy / "cache" / arm / model / "i31.npz"
            metadata["files"][p.relative_to(source).as_posix()] = sha(p)
        item = get(prior, model, "train", manifest)
        t = item["T"]
        k = t.shape[1]
        q = library(k)
        ideal, _ = load_cache(legacy, model, "O", 31, "s9")
        oracle_f = [Features(ideal, r) for r in q]
        oracle_registry = Registry(ideal)
        oloss = {m: np.array([f.score(m) for f in oracle_f]) if m in REG else
                 np.array([oracle_registry.objective(m)(r) for r in q]) for m in metrics + components}
        for frame in FRAMES:
            learned, _ = load_cache(legacy, model, "I", 31, frame)
            v = item["z"] if frame == "s9" else item["scaled"]
            star = aligned(Moments.from_data(t, v), item[frame + "_star"])
            learned_registry = Registry(learned)
            decoder_f = [Features(learned, r @ star) for r in q]
            for m in metrics + components:
                o = oloss[m]
                if m in metrics and not np.isclose(o[0], historical[model, frame, m], atol=1e-10, rtol=1e-10):
                    raise ValueError(f"Historical identity loss mismatch: {model}, {frame}, {m}")
                d = (np.array([f.score(m) for f in decoder_f]) if m in REG else
                     np.array([learned_registry.objective(m)(r @ star) for r in q]))
                probes.append(dict(model=model, frame=frame, dimensions=k, metric=m,
                                   role="historical_full" if m in metrics else "ablation",
                                   **compare(o, d, k)))
    csv_save(root / "paired_probes.csv", probes)
    cohort = defaultdict(list)
    for r in probes:
        cohort[r["frame"], r["metric"], r["role"]].append(r)
    summary = []
    for (frame, metric, role), data in sorted(cohort.items()):
        output = dict(frame=frame, metric=metric, role=role, models=len(data))
        for subset in ("haar", "10deg", "20deg"):
            for arm in ("oracle", "decoder"):
                key = f"{arm}_lower_{subset}"
                output[f"{key}_any_models"] = sum(r[key] > 0 for r in data)
                output[f"{key}_median_fraction"] = float(np.median([r[key] for r in data]))
        summary.append(output)
    csv_save(root / "paired_summary.csv", summary)

    ref = SOURCE_OUTPUT / "DSC_REF00/results/REF00_recovery.csv"
    ref_out = defaultdict(lambda: [0, 0])
    for row in rows(ref):
        model, frame = row["model"], row["frame"]
        ndims = next(r["dimensions"] for r in probes if r["model"] == model)
        key = (frame, ndims, row["config"])
        ref_out[key][0] += 1
        ref_out[key][1] += row["passed"] == "True"
    csv_save(root / "latent_only_by_dimension.csv", [dict(frame=f, latent_dimensions=k, method=m, n=n, passes=p)
                                                     for (f,k,m), (n,p) in sorted(ref_out.items())])
    metadata["ref00_sha"] = sha(ref)
    json_save(root / "manifest.json", metadata)
    z = pack(OUT, root, sorted(root.iterdir()))
    reports = LAB / "reports" / root.name
    reports.mkdir(parents=True, exist_ok=True)
    for name in ("legacy_summary.csv", "paired_summary.csv", "latent_only_by_dimension.csv"):
        (reports / name).write_bytes((root / name).read_bytes())
    json_save(reports / "archive.json", dict(name=z.name, sha256=sha(z)))
    print(z)


if __name__ == "__main__":
    main()
