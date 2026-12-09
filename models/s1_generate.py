"""S1: the same Generate workflow for every choice model."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from modrot4.cli import parse_args
from modrot4.core import generate, save, noise_sd
from modrot4.model_specs import get_spec, LOGIT_R2
from modrot4.pipeline import dataset_path, sha256
from modlearn_rot.utils.io import save_json


def main(args):
    spec = get_spec(args.model)
    target = dataset_path(args.model)
    if target.exists():
        raise FileExistsError(
            f"Dataset already exists: {target}. Archive this model's Generate "
            "and Precheck output folders before regenerating; nothing was overwritten.")
    print(f"[GENERATE] model={spec.model_id} subjects={args.subjects} phase=start",
          flush=True)
    data = generate(spec, args.subjects, args.data_seed, args.design_seed)
    save(data, target)
    extra = {}
    if spec.response == "noisy_logit":
        extra = {"response": "noisy_logit", "base_model": spec.base_id,
                 "r2_target": LOGIT_R2, "noise_seed": spec.noise_seed,
                 "noise_sd": noise_sd(data.logit, LOGIT_R2)}
    if hasattr(spec, "source_model"):
        from modrot4.a_series import SOURCE_COMMIT
        extra.update(source_model=spec.source_model,
                     source_repository="bs-zhao/modlearn-rot-toy",
                     source_commit=SOURCE_COMMIT, parameter_prior="iid_U(0,1)",
                     stimulus_design="iid_U(0,1)_per_subject_trial")
        if spec.centered_input:
            extra["input_transform"] = "formula uses z=2x-1; saved x is the raw (0,1) design"
        if spec.centered_columns:
            names = ",".join(f"x{i+1}" for i in spec.centered_columns)
            extra["input_transform"] = (f"formula uses 2x-1 for {names} only; "
                                        "saved x is the raw (0,1) design")
            extra["centered_columns"] = list(spec.centered_columns)
        if spec.x2_weight != 1:
            extra["x2_term_weight"] = spec.x2_weight
        if spec.parameter_low:
            extra["parameter_low"] = spec.parameter_low
            extra["parameter_prior"] = "iid_U(low,1); low=0 unless listed in parameter_low"
        if spec.input_scale != 1:
            extra["input_transform"] = (f"formula uses {spec.input_scale:g}*x; "
                                        "saved x is the raw (0,1) design")
            extra["input_scale"] = spec.input_scale
        if spec.parameter_range:
            extra["parameter_range"] = spec.parameter_range
            extra["parameter_prior"] = "iid_U(range); U(0,1) unless listed in parameter_range"
        if spec.tau_range != (.5, 4.):
            extra["tau_range"] = list(spec.tau_range)
        from modrot4.a_series import SOURCE_CPT_RANGES
        if spec.cpt_ranges != SOURCE_CPT_RANGES:
            extra["cpt_ranges"] = {n: list(r) for n, r in zip(("alpha", "lambda", "gamma"), spec.cpt_ranges)}
        if spec.logit_affine:
            scale, offset = spec.logit_affine
            extra["logit_transform"] = {"formula": "scale*(source_eta-offset)",
                                        "scale": scale, "offset": offset}
    save_json({
        **extra,
        "model": spec.model_id,
        "subjects": args.subjects,
        "data_seed": args.data_seed,
        "design_seed": args.design_seed,
        "parameters": list(spec.parameter_names),
        "dataset_fields": list(data.__dataclass_fields__),
        "dataset_sha256": sha256(target),
    }, target.with_name("s1_generate__manifest.json"))
    print(f"[GENERATE] model={spec.model_id} phase=done "
          f"subjects={len(data.parameters)} trials={len(data.logit)} "
          f"T_dim={spec.n_parameters} X_dim={spec.x_dim}", flush=True)
    print(f"[GENERATE] dataset={target}", flush=True)


if __name__ == "__main__":
    main(parse_args("S1: generate T, X, logit, p and choice"))
