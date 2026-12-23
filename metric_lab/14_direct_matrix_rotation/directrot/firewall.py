"""Guards against accidental leakage (not an OS sandbox): blind processes may open data files only below the blind input / run folders."""
import os, sys
from pathlib import Path
BAN = ("/eval_only/", "/eval/", "checkpoint.pt", "/outputs/nn/", "/models/src/", "/nn/src/", "/s8_", "/s9_", "/08_wave4_2", "/11_a_series", "/12_functional", "/13_sobol", "/07_unified", "/03_s9", "/10_")
INNER = ("/eval_only/", "/eval/", "/results/", "/reports/", "/archive/")                                    # inside the Lab 14 output root
DATA = (".npz", ".npy", ".pt", ".pth", ".csv", ".json", ".pkl", ".zip")


def install(output_root):
    for m in list(sys.modules):
        if m.startswith(("directrot.eval_only", "modrot4", "wave", "s9curves", "torch")): raise RuntimeError("forbidden module loaded before blind stage: " + m)
    root = str(Path(output_root).resolve()).replace("\\", "/").lower(); lab = str(Path(__file__).resolve().parents[1]).replace("\\", "/").lower()
    pre = tuple(str(Path(q).resolve()).replace("\\", "/").lower() for q in {sys.prefix, sys.base_prefix})
    def hook(event, args):
        if event == "import" and str(args[0]).startswith(("directrot.eval_only", "modrot4", "torch", "wave4_2", "s9curves")): raise PermissionError("blind firewall: import " + args[0])
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)): return
        s = os.path.abspath(os.fsdecode(args[0])).replace("\\", "/").lower()
        if s.startswith(pre): return
        rel = s[len(root):] if s.startswith(root + "/") else None
        if any(b in (s if rel is None else rel) for b in (BAN if rel is None else INNER)): raise PermissionError("blind firewall: " + s)
        if s.endswith(DATA) and not s.startswith((root, lab + "/configs")): raise PermissionError("blind firewall (not allowlisted): " + s)
    sys.addaudithook(hook)
