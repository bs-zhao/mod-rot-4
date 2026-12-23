"""Paths, hashes, atomic writes and the minimal blind payload.  Imports no nn / model / historical-loader code."""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_k, "1")
import json, hashlib, time
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; ROOT = LAB.parents[1]
PANEL = "C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L A1 A2 A3 A6 A7 A8 A9 A10 A11 A1L A2L A3L A6L A7L A8L A9L A10L A11L".split()
FRAMES = ("s9", "s9_2")


def paths(config=LAB / "configs/paths.json"):
    d = json.loads(Path(config).read_text(encoding="utf-8")); return Path(d["source_root"]), Path(d["output_root"])


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def ahash(a): return hashlib.sha256(f"{a.dtype}{a.shape}".encode() + np.ascontiguousarray(a).tobytes()).hexdigest()


def code_digest():
    h = hashlib.sha256()
    for f in sorted((LAB / "directrot").glob("*.py")): h.update(f.name.encode()); h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _tmp(p): p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); return p.with_name(f"{p.stem}.{os.getpid()}.tmp{p.suffix}")
def save_npz(p, **a): t = _tmp(p); np.savez(t, **a); os.replace(t, p)
def save_json(p, d): t = _tmp(p); t.write_text(json.dumps(d, indent=1, default=float), encoding="utf-8"); os.replace(t, p)
def save_csv(p, df): t = _tmp(p); df.to_csv(t, index=False); os.replace(t, p)
def load_npz(p):
    with np.load(p, allow_pickle=False) as a: return {k: a[k] for k in a.files}


class Job:
    """Exclusive, resumable job: `with Job(path) as j: if j.todo: ...`"""
    def __init__(self, target): self.t = Path(target); self.l = self.t.with_name(self.t.name + ".lock"); self.todo = False
    def __enter__(self):
        if self.t.is_file(): return self
        self.t.parent.mkdir(parents=True, exist_ok=True)
        if self.l.is_file() and time.time() - self.l.stat().st_mtime > 6 * 3600: self.l.unlink()
        try: os.close(os.open(self.l, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); self.todo = True
        except FileExistsError: pass
        return self
    def __exit__(self, *e):
        if self.todo: self.l.unlink(missing_ok=True)
        return False


class Blind:
    """What a blind worker may see: Z of everyone (frame + application), X/Y of TRAIN and VAL subjects only."""
    def __init__(self, path):
        a = load_npz(path); self.Z = a["Z"]; self.X, self.Y = a["X"], a["Y"]; self.sid = a["sid"]; self.ids = a["ids"]; self.start = a["start"]; self.count = a["count"]
        self.train, self.val_a, self.val_d = a["train"], a["val_a"], a["val_d"]; self.binary = bool(a["binary"]); self.bank = a["bank"] if "bank" in a else None
        self.k, self.p = self.Z.shape[1], self.X.shape[1]
    def frame(self, name): return (self.Z.mean(0), np.ones(self.k)) if name == "s9" else (self.Z.mean(0), self.Z.std(0))
