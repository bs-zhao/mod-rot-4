"""Exports the rotations of the final response-only method for all 30 models and 7 resampling runs.   python export_rotations.py <lab14 worktree>
final_rotations.npz: <model>|<run> = R (orthogonal, k x k); <model>|center, <model>|scale: U = ((Z - center) / scale) @ R.T"""
import sys; from pathlib import Path; import numpy as np
W = Path(sys.argv[1]); H = Path(__file__).resolve().parent; sys.path.insert(0, str(W / "metric_lab/14_direct_matrix_rotation")); from directrot.io import load_npz
O = W / "outputs/metric_lab/14_direct_matrix_rotation"; M = "FC[UX.RWGL|UU.GL.S0.03]"; out = {}
for p in sorted((O / "DMR01_keep0/blind").iterdir()):
    e = load_npz(O / "frozen_inputs/eval_only" / f"{p.name}.npz"); out[p.name + "|center"], out[p.name + "|scale"] = e["Z_mean"], e["Z_std"]
    for r in ["keep0", "keep1"] + [f"drop{i}" for i in range(5)]:
        f, = (O / f"DMR01_{r}/blind" / p.name).glob("*.npz"); z = np.load(f); R = z["R"][list(z["ids"]).index(M), 0]; assert np.linalg.norm(R @ R.T - np.eye(len(R))) < 1e-8; out[f"{p.name}|{r}"] = R
np.savez_compressed(H / "final_rotations.npz", **out); print(len(out), "arrays;", len({k.split("|")[0] for k in out}), "models")
