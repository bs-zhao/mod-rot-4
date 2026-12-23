"""Audit hook for the D worker. Standard Python packages are importable."""
from pathlib import Path
import os
import sys


def guard(read, write, imports):
    allowed = {Path(p).resolve() for p in read}
    output = Path(write).resolve()
    imports = tuple(Path(p).resolve() for p in imports)
    code_suffixes = {".py", ".pyc", ".pyd", ".dll", ".so"}

    def check(event, args):
        if event not in {"open", "os.listdir", "os.scandir"}:
            return
        path = args[0]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(path)).absolute()
        # Normalise dot-dot and symlinks in candidate paths.
        p = p.resolve()
        if p.is_relative_to(output):
            return
        mode = args[1] if event == "open" else None
        flags = args[2] if event == "open" else 0
        writable = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)))
        if not writable and (p in allowed or (
            (p.suffix in code_suffixes or event.startswith("os."))
            and any(p.is_relative_to(r) for r in imports)
        )):
            return
        raise PermissionError(f"DSC D firewall forbids {event} {p}")

    sys.addaudithook(check)
