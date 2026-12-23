"""Generate wave reports from locked blind artifacts and a separate evaluator."""
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .common import LAB, PANEL, atomic, load_json, sha


def csv_save(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = io.StringIO(newline="")
    if keys:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    atomic(path, lambda f: f.write(out.getvalue().encode("utf-8")))


def pack(output, run, members):
    dest = output / "archive" / (run.name + "_key.zip")
    if dest.exists():
        raise FileExistsError(dest)
    checksums = {p.relative_to(run).as_posix(): sha(p) for p in members}
    def write(stream):
        with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
            for p in members:
                z.write(p, p.relative_to(run).as_posix())
            z.writestr("zip_manifest.json", json.dumps(checksums, indent=2))
    atomic(dest, write)
    verify_zip(dest)
    atomic(dest.with_suffix(".zip.sha256"), lambda f: f.write(f"{sha(dest)}  {dest.name}\n".encode()))
    return dest


def verify_zip(dest):
    from hashlib import sha256
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("CRC failure in key archive")
        index = json.loads(z.read("zip_manifest.json"))
        if set(z.namelist()) != set(index) | {"zip_manifest.json"}:
            raise ValueError("Wrong files in key archive")
        for name, expected in index.items():
            if sha256(z.read(name)).hexdigest() != expected:
                raise ValueError(f"SHA failure in key archive for {name}")


def append_file(path, content):
    old = path.read_bytes() if path.exists() else b""
    atomic(path, lambda f: f.write(old + content.encode("utf-8")))


def summarize(output, run, manifest, lock, recovery, details, expected):
    results = run / "results"
    completed = load_json(run / "manifest" / "jobs.json")
    csv_save(results / "job_status.csv", list(completed.values()))
    csv_save(results / "weak_moment_diagnostics.csv", details)
    csv_save(results / "blind_recovery.csv", recovery)
    csv_save(results / "deployment_recovery.csv", [r for r in recovery if r["mode"] == "validation_d"])
    csv_save(results / "failure_categories.csv", [
        dict(model=r["model"], frame=r["frame"], config=r["config"], validity=r["status"],
             category="recovery_threshold" if r["status"] == "ok" else r["status"])
        for r in recovery if not r["passed"]])
    grouped = {}
    for row in recovery:
        key = tuple(row[k] for k in ("frame", "mode", "config"))
        grouped.setdefault(key, []).append(row)
    fixed = []
    for (frame, mode, config), rows in grouped.items():
        fixed.append(dict(frame=frame, mode=mode, config=config, passed=sum(r["passed"] for r in rows),
                          denominator=len(PANEL), valid=sum(r["status"] == "ok" for r in rows)))
    fixed.sort(key=lambda r: (-r["passed"], r["frame"], r["mode"], r["config"]))
    csv_save(results / "fixed_coverage.csv", fixed)
    best = [r for r in fixed if r["mode"] == "train"][:3]
    deploy = [r for r in fixed if r["mode"] == "validation_d"][:3]
    names = {(r["frame"], r["config"], r["mode"]) for r in best + deploy}
    csv_save(results / "postlock_top3_by_model.csv", [r for r in recovery
             if (r["frame"], r["config"], r["mode"]) in names])
    csv_save(results / "runtime_budget.csv", [
        dict(workers=manifest["workers"], blas_threads=1, gpu="disabled", expected_jobs=len(expected),
             finished=sum(r["status"] == "ok" for r in completed.values()),
             job_seconds=sum(r.get("seconds", 0) for r in completed.values()))])
    csv_save(results / "source_manifest.csv", [manifest["sources"][m] for m in manifest["models"]])
    large = [p for p in run.rglob("*") if p.is_file() and p.suffix == ".npz"]
    csv_save(results / "large_array_index.csv", [dict(path=p.relative_to(run).as_posix(), sha=sha(p), bytes=p.stat().st_size)
                                                 for p in sorted(large)])
    union = len({r["model"] for r in recovery if r["passed"] and r["mode"] == "train"})
    line = dict(run_id=run.name, wave=manifest["wave"], stage=manifest["stage"],
                expected_jobs=len(expected), completed_jobs=len(lock["included"]), panel_size=len(PANEL),
                best=best, best_deploy=deploy, diagnostic_union=union, selected=lock.get("val_a_selection"),
                archived_at=datetime.now(timezone.utc).isoformat(), registry_sha=lock["registry_sha"])
    members = sorted(p for p in run.rglob("*") if p.is_file() and p.suffix in {".csv", ".json", ".md", ".txt", ".log", ".svg"})
    dest = pack(output, run, members)
    line.update(archive=dest.name, archive_sha=sha(dest))
    append_file(output / "wave_index.jsonl", json.dumps(line, allow_nan=False) + "\n")
    compact = LAB / "reports" / run.name
    for p in (results / "fixed_coverage.csv", results / "postlock_top3_by_model.csv",
              results / "job_status.csv", results / "runtime_budget.csv", run / "hypothesis.md"):
        atomic(compact / p.name, lambda f: f.write(p.read_bytes()))
    from .common import json_save
    json_save(compact / "wave_summary.json", line)
    refresh(output, line)
    print(json.dumps(line, ensure_ascii=False), flush=True)


def refresh(output, line):
    ledger = [json.loads(row) for row in (output / "wave_index.jsonl").read_text(encoding="utf-8").splitlines()]
    prefix = (f"\n## {line['run_id']} · {line['wave']} · {line['stage']}\n\n"
              f"- Jobs {line['completed_jobs']}/{line['expected_jobs']}.\n"
              f"- Archive `{line['archive']}`, SHA-256 `{line['archive_sha']}`.\n")
    append_file(LAB / "EXPERIMENT_LOG.md", prefix)
    body = "# Lab 15 — results\n\n"
    body += "Recovery requires the frozen MCC and strict leakage rules. Missing jobs remain in the denominator.\n\n"
    body += "| Wave | Stage | Jobs completed | Best fixed TRAIN (post-lock development) | Best fixed VAL-D | T1 |\n"
    body += "|---|---|---:|---|---|---|\n"
    def best(rows):
        if not rows:
            return "Unrun"
        b = rows[0]
        return f"`{b['config']}` {b['frame']} {b['passed']}/30"
    for row in ledger:
        body += (f"| [{row['run_id']}](reports/{row['run_id']}/wave_summary.json) | {row['stage']} | "
                 f"{row['completed_jobs']}/{row['expected_jobs']} | {best(row['best'])} | "
                 f"{best(row['best_deploy'])} | Unrun |\n")
    body += "\nDSC-B/C/D/E/F and confirmation require separate reports as they complete.\n"
    atomic(LAB / "README_RESULTS.md", lambda f: f.write(body.encode("utf-8")))
