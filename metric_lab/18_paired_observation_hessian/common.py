"""Local paths, atomic artifacts and the frozen panel."""
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import hashlib
import json
from pathlib import Path
import sys
import site
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
OUT = ROOT / "outputs/metric_lab/18_paired_observation_hessian"
WORKTREES = ROOT.parents[1]
DSC = WORKTREES / "lab15-data-supported-curvature/mod-rot-4"
FROZEN = DSC / "outputs/metric_lab/15_data_supported_curvature/frozen_inputs"
DATA = Path("D:/Projects/rotation/mod-rot-4/outputs")
L14 = Path("D:/Projects/rotation/mod-rot-4-lab14")
PANEL_BASE = "C1 C2 C3 CR3 CR4 CR5 A1 A2 A3 A6 A7 A8 A9 A10 A11".split()
PANEL = tuple(PANEL_BASE + [m + "L" for m in PANEL_BASE])
FRAMES = ("s9", "s9_2")
MEASURES = ("paired", "cartesian")
for part in ("metric_lab/12_functional_structure", "metric_lab/08_wave4_2_second_wave",
             "metric_lab/07_unified_benchmark", "metric_lab/03_s9_metric_curves",
             "metric_lab/06_wave1_screen", "nn/src"):
    sys.path.insert(0, str(ROOT / part))
sys.path.append(str(L14 / "metric_lab/14_direct_matrix_rotation"))

def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()

def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def atomic(path, callback):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fp:
        callback(fp)
    tmp.replace(path)

def write_json(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))

def write_npz(path, **arrays):
    atomic(path, lambda f: np.savez_compressed(f, **arrays))

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    from io import StringIO
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda f: f.write(stream.getvalue().encode()))

def verify_zip(path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        hashes = json.loads(z.read("zip_manifest.json"))
        assert set(z.namelist()) == set(hashes) | {"zip_manifest.json"}
        for name, digest in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest, name

def archive(run, members):
    output = run / "archive" / (run.name + "_key.zip")
    if output.exists():
        verify_zip(output)
        if sha(output) != output.with_suffix(".zip.sha256").read_text().split()[0]:
            raise ValueError("Archive digest mismatch")
        return output
    members = sorted(set(members))
    hashes = {p.relative_to(run).as_posix(): sha(p) for p in members}
    def save(fp):
        with ZipFile(fp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
            for p in members:
                z.write(p, p.relative_to(run).as_posix())
            z.writestr("zip_manifest.json", json.dumps(hashes, indent=2))
    atomic(output, save)
    verify_zip(output)
    atomic(output.with_suffix(".zip.sha256"), lambda f: f.write(f"{sha(output)}  {output.name}\n".encode()))
    return output

def freeze(run, paths):
    lock = run / "locks" / "blind_lock.json"
    content = {p.relative_to(run).as_posix(): sha(p) for p in sorted(set(paths))}
    if lock.exists():
        if unseal(run) != content:
            raise ValueError("Existing blind lock cannot be replaced")
        return
    write_json(lock, content)
    atomic(lock.with_suffix(".sha256"), lambda f: f.write((sha(lock) + "\n").encode()))

def unseal(run):
    lock = run / "locks" / "blind_lock.json"
    if sha(lock) != lock.with_suffix(".sha256").read_text().strip():
        raise ValueError("Blind lock digest mismatch")
    entries = json_read(lock)
    for name, digest in entries.items():
        p = (run / name).resolve()
        if not p.is_relative_to(run.resolve()) or sha(p) != digest:
            raise ValueError(f"Locked artifact changed: {name}")
    return entries

def guard(allowed, output):
    """Restrict a worker's data reads to its explicit files and his own directory."""
    allowed = {p.resolve() for p in allowed}
    output = output.resolve()
    import tempfile
    runtime_cache = output / "runtime_cache"
    runtime_cache.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(runtime_cache)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(runtime_cache / "torch")
    prefixes = tuple(p.resolve() for p in (ROOT, L14, DSC, Path(sys.base_prefix), Path(sys.prefix), Path(site.getusersitepackages())))
    def check(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writes = (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)) or (
            isinstance(mode, str) and any(c in mode for c in "wax+"))
        if p.is_relative_to(output) or (not writes and (p in allowed or (
            p.suffix in (".py", ".pyc", ".pyd", ".dll", ".so") and any(p.is_relative_to(q) for q in prefixes)))):
            return
        raise PermissionError(f"POH blind access denied: {p}")
    sys.addaudithook(check)

def placement(source_root, model):
    if model.startswith("A"):
        base = source_root / "metric_lab/11_a_series_w4/A18r1"
        dirname = "payload"
    else:
        base = source_root / "metric_lab/08_wave4_2_second_wave/W2r1"
        dirname = "blind_payload"
    return base / dirname / f"{model}.npz", base / "eval_only" / f"{model}.npz"
