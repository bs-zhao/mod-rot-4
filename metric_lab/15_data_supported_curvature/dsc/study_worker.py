"""Blind numerical, proxy, geometry and identifiability study jobs."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import json_save, npz_save, sha
from .direct.moments import energy
from .firewall import guard
from .io import Observations
from .search import Objective, library, search


METHODS = {
    "Z": ("latent_only", "compact_0.03", "compact_0.10", "ensemble_0.03", "ensemble_0.10"),
    "M": ("AD", "AD_matched", "mesh"),
    "A": ("H", "H_traceless", "H_cross", "G_stimulus", "HG_equal"),
    "C": ("AD", "FD_0", "FD_1", "FD_2", "FD_avg", "mesh_strict", "mesh_loose", "mesh_cubic",
          "FD_supported", "AD_on_FD_support", "AD_on_mesh_support", "SmoothHess_0", "SmoothHess_1", "SmoothHess_local"),
    "D": tuple(f"P{p}_J{j}" for p in (1, 2, 3) for j in (2, 3, 4)),
    "E": ("total", "normal_1e-06", "normal_0.0001", "normal_0.01", "tangent_1e-06", "tangent_0.0001", "tangent_0.01"),
    "F": ("unit_equal", "reliability_weighted", "worst_regret"),
}
METRICS = {"Z": ("ajd", "sl0", "kurtosis"), "M": ("G", "UX", "UU", "fusion"), "A": ("ajd", "sl0", "interaction"), "C": ("ajd", "sl0", "interaction"), "D": ("ajd", "sl0"),
           "E": ("ajd", "sl0", "interaction"), "F": ("ajd", "sl0", "interaction")}


def psd(a):
    return energy(a) / len(a)


def valid_configs(stage):
    return [(method, metric) for method in METHODS.get(stage, ()) for metric in METRICS.get(stage, ())
            if (stage != "Z" or ((method == "latent_only") == (metric == "kurtosis")))
            and (stage != "A" or (method == "H" or (method == "H_cross" and metric != "sl0")
               or (method not in {"H", "H_cross"} and metric == "sl0")))]


def compare(train, validation, k, stage, val_a=None):
    targets, diag = {}, []
    formal = stage == "A"
    fidelity = "C" if formal else "P1"
    library0 = library(k, (400 if k < 6 else 2000) if formal else (128 if k < 6 else 512), 31, fidelity)
    for method, metric in valid_configs(stage):
        key = method + "__" + metric
        if method not in train:
            diag.append(dict(config=key, status="infeasible_or_unsupported"))
            continue
        g = train[method]
        objective = g(metric) if stage in {"A", "F", "M", "Z"} else Objective(psd(g), metric)
        info, finalists = search(objective, library0, (8 if k < 6 else 30) if formal else (3 if k < 6 else 5), fidelity)
        info.update(config=key, n_train=len(g) if stage not in {"A", "F", "M", "Z"} else None)
        if finalists is not None:
            targets[key + "__R"] = finalists[info["best"]]
            targets[key + "__finalists"] = finalists
            if val_a is not None:
                held = val_a[method](metric)
                reference = held(library0)
                uplift = (np.median(reference) - held(finalists[info["best"]])) / max(float(np.ptp(reference)), 1e-12)
                if np.isfinite(uplift):
                    info["val_a_gain"] = float(uplift)
            if method in validation and validation[method] is not None:
                v = validation[method]
                score = v(metric)(finalists) if stage in {"A", "F", "M", "Z"} else Objective(psd(v), metric)(finalists)
                if np.isfinite(score).all() and (stage != "Z" or method == "latent_only" or np.min(score) < 1):
                    i = int(np.argmin(score))
                    targets[key + "__DEP"] = finalists[i]
                    info.update(val_d_best=i, val_d_losses=score.tolist())
        diag.append(info)
    return targets, diag


def direct_fusion(locked_input, blind):
    families = ("phd_x", "stein", "gmm", "compact")
    quality = {r["estimator"]: max(0., r["cross_agreement"]) for r in blind["diagnostics"]}
    gram_train, gram_valid = {}, {}
    for family in families:
        gram_train[family] = locked_input[family + "__square"]
        gram_valid[family] = energy(locked_input[family + "__signed_vald"])
    def fusion(grams, mode):
        def build(rule):
            objs = tuple(Objective(grams[f], rule) for f in families if np.trace(grams[f]) > 1e-16)
            included = tuple(f for f in families if np.trace(grams[f]) > 1e-16)
            weights = np.array([quality[f] + .05 for f in included]) if mode == "reliability_weighted" else np.ones(len(included))
            weights /= weights.sum()
            if mode == "worst_regret":
                k = grams[included[0]].shape[0]
                probes = library(int(np.sqrt(k)), 128, 31, "P1")
                starts = np.array([float(np.min(obj(probes))) for obj in objs])
                ranges = np.maximum(np.array([float(np.ptp(obj(probes))) for obj in objs]), 1e-8)
                return lambda r: np.max((np.stack([o(r) for o in objs], axis=-1) - starts) / ranges, axis=-1)
            return lambda r: np.stack([o(r) for o in objs], axis=-1) @ weights
        return build
    return ({mode: fusion(gram_train, mode) for mode in METHODS["F"]},
            {mode: fusion(gram_valid, mode) for mode in METHODS["F"]})


def work(args):
    base, phase = args.output, args.wave
    base.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    allowed = [args.input]
    if phase in {"F", "Z"}:
        allowed += [args.parent_blind]
        if phase == "Z":
            allowed += [args.geometry_payload]
    elif phase in "CDEM":
        import torch
        from .frozen_decoder import FrozenDecoder
        from .curvatures import blocks, geometry
        from .proxies import constrained_proxies
        torch.set_num_threads(1)
        allowed.append(args.frozen)
        decoder = FrozenDecoder(args.frozen, args.frame)
    if phase in "ABFZ":
        # F here is the wave name; DSC-F uses only D's already-locked blind caches.
        guard(allowed, base, [Path(sys.base_prefix), Path(__file__).parent, Path(np.__file__).parents[1]])
    else:
        blocked = Path(args.read_only_root).resolve()
        def f_guard(event, params):
            if event != "open" or not isinstance(params[0], (str, bytes, os.PathLike)):
                return
            p = Path(os.fsdecode(params[0])).resolve()
            protected = {"frozen_inputs", "eval_only", "blind_payload", "s8_rotation", "s9_rotation"}
            if p.is_relative_to(blocked) or (set(p.parts) & protected and p not in allowed):
                raise PermissionError(f"{phase} worker denied {p}")
        sys.addaudithook(f_guard)
    if phase in {"F", "Z"}:
        from .common import load_json
        blind = load_json(args.parent_blind)
        if sha(args.input) != args.sha:
            raise ValueError("Locked parent cache digest differs")
        with np.load(args.input, allow_pickle=False) as f:
            if phase == "Z":
                from .latent_consensus import objectives
                latent = Observations.load(args.geometry_payload, args.geometry_sha, args.frame)
                train, val = objectives(f, latent)
            else:
                train, val = direct_fusion(f, blind)
            k = f["stein__signed"].shape[-1]
        samples, info = compare(train, val, k, phase)
        observations = [dict(status="locked_parent_reuse", parent=str(args.parent_blind))]
    else:
        obs = Observations.load(args.input, args.sha, args.frame)
        if phase == "A":
            from .a_revision import assemble
            train, val_a, val_d, stats, raw = assemble(obs)
            samples, info = compare(train, val_d, obs.v.shape[1], phase, val_a)
            observations = [stats]
            npz_save(base / "signed_derivatives.npz", compress=True, **raw)
        elif phase == "B":
            from .support import coverage
            observations, arrays = [], {}
            for split in ("train", "val_d"):
                table, points = coverage(obs, split, args.anchors)
                observations.extend(table)
                arrays.update(points)
            npz_save(base / "neighbors.npz", compress=True, **arrays)
            samples, info = {}, []
        else:
            if phase == "M":
                from .mixed_fields import as_objective, field_blocks
                ta, xa = field_blocks(decoder, obs, "train")
                td, xd = field_blocks(decoder, obs, "val_d")
                train = {name: as_objective(v) for name, v in ta.items()}
                val = {name: as_objective(v) for name, v in td.items()}
                observations = xa + xd
                npz_save(base / "signed_mixed_fields.npz", compress=True,
                         **{f"{split}__{name}__{component}": arr
                            for split, values in (("train", ta), ("val_d", td)) for name, aa in values.items()
                            for component, arr in zip(("G", "UX_or_stim_contrast", "UU"), aa)})
            elif phase == "C":
                train, tr_obs, cohorts = blocks(decoder, obs, "train", args.anchors)
                val, dv_obs, val_cohorts = blocks(decoder, obs, "val_d", args.anchors)
                observations = tr_obs + dv_obs
                npz_save(base / "signed_derivatives.npz", compress=True,
                         **{f"{mode}_{m}": d for mode, dic in (("train", train), ("val_d", val)) for m, d in dic.items()})
            elif phase == "D":
                candidates, observations = constrained_proxies(obs, decoder, cap=32)
                train = {n: p[0] for n, p in candidates.items()}
                val = {n: p[1] for n, p in candidates.items()}
            else:
                train, tr_obs = geometry(decoder, obs, "train", args.anchors)
                val, dv_obs = geometry(decoder, obs, "val_d", args.anchors)
                observations = tr_obs + dv_obs
            samples, info = compare(train, val, obs.v.shape[1], phase)
    npz_save(base / "rotations_and_moments.npz", compress=True, **samples)
    json_save(base / "blind.json", dict(candidates=info, observations=observations, seconds=perf_counter() - tick))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wave", required=True, choices=list("ABCDEFMZ"))
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--sha", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--frame", default="s9")
    p.add_argument("--anchors", type=int, default=16)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--read-only-root", type=Path)
    p.add_argument("--parent-blind", type=Path)
    p.add_argument("--geometry-payload", type=Path)
    p.add_argument("--geometry-sha")
    work(p.parse_args())


if __name__ == "__main__":
    main()
