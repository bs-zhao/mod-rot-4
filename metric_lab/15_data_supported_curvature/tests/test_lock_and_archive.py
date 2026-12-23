import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dsc.common import json_save, sha
from dsc.report import pack, verify_zip
from run_all import mutex, verified_lock


class PersistenceChecks(unittest.TestCase):
    def test_job_lock_detects_substitution(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            reg = root / "registry/registry.json"
            manifest = root / "manifest/run.json"
            obj = root / "jobs/model/blind.json"
            for f in (reg, manifest, obj):
                json_save(f, {"genuine": 1})
            lock = root / "locks/candidate_lock.json"
            json_save(lock, dict(registry_sha=sha(reg), manifest_sha=sha(manifest),
                                 included={"model": dict(job="model", files={"blind.json": sha(obj)})}))
            lock.with_suffix(".sha256").write_text(sha(lock), encoding="ascii")
            self.assertEqual(list(verified_lock(root)["included"]), ["model"])
            json_save(obj, {"genuine": 2})
            with self.assertRaisesRegex(ValueError, "Locked blind artifact changed"):
                verified_lock(root)

    def test_parallel_lock_and_zip_integrity(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "wave"
            root.mkdir()
            with mutex(root):
                with self.assertRaises(FileExistsError):
                    with mutex(root):
                        pass
            with mutex(root):
                pass
            item = root / "report.json"
            json_save(item, {"worked": True})
            archive = pack(root.parent, root, [item])
            verify_zip(archive)
            self.assertEqual(archive.with_suffix(".zip.sha256").read_text().split()[0], sha(archive))
            with self.assertRaises(FileExistsError):
                pack(root.parent, root, [item])
