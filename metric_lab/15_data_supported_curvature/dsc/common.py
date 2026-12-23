from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np


C_MODELS = ("C1", "C2", "C3", "CR3", "CR4", "CR5")
A_MODELS = ("A1", "A2", "A3", "A6", "A7", "A8", "A9", "A10", "A11")
PANEL = C_MODELS + tuple(m + "L" for m in C_MODELS) + A_MODELS + tuple(m + "L" for m in A_MODELS)
FRAMES = ("s9", "s9_2")
LAB = Path(__file__).resolve().parents[1]
DEFAULT_OUT = LAB.parents[1] / "outputs" / "metric_lab" / LAB.name


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def json_save(path, data):
    atomic(path, lambda f: f.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode()))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def npz_save(path, *, compress=False, **arrays):
    save = np.savez_compressed if compress else np.savez
    atomic(path, lambda f: save(f, **arrays))


def locations(root, model):
    old = model.startswith("C")
    area = Path(root) / "metric_lab" / ("08_wave4_2_second_wave/W2r1" if old else "11_a_series_w4/A18r1")
    return area / ("blind_payload" if old else "payload") / f"{model}.npz", area / "eval_only" / f"{model}.npz"
