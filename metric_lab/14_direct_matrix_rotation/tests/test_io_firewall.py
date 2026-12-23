import unittest, subprocess, tempfile, json; from base import *
LAB = Path(__file__).resolve().parents[1]


class F(unittest.TestCase):
    def test_blind_process_cannot_read_truth(self):
        src, out = io.paths(); code = f"""
import sys; sys.path.insert(0, r'{LAB}')
from directrot import io, firewall
import numpy as np
firewall.install(r'{out}')
def blocked(f):
    try: f()
    except PermissionError: return True
    except Exception as e: return repr(e)
    return False
t = [lambda: np.load(r'{out}/frozen_inputs/eval_only/A3.npz'), lambda: np.load(r'{src}/metric_lab/11_a_series_w4/A18r1/payload/A3.npz'), lambda: open(r'{src}/nn/x/checkpoint.pt','rb'), lambda: open(r'{io.ROOT}/models/src/modrot4/model_specs.py'), lambda: open(r'{out}/DMA01/results/blind_recovery.csv'), lambda: open(r'{io.LAB}/reports/x.csv'), lambda: __import__('directrot.eval_only.recovery'), lambda: __import__('torch')]
print([blocked(f) for f in t], io.Blind(r'{out}/frozen_inputs/blind/A3.npz').k)"""
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True); self.assertEqual(r.stdout.strip(), str([True] * 8) + " 2", r.stdout + r.stderr)
    def test_blind_inputs_have_no_test_responses(self):
        _, out = io.paths()
        for t in ("A3", "C1", "CR3"):
            b = io.Blind(out / f"frozen_inputs/blind/{t}.npz"); self.assertEqual(len(b.ids), 6800); self.assertEqual(len(set(b.ids) & set(io.load_npz(out / f"frozen_inputs/eval_only/{t}.npz")["test"])), 0); self.assertEqual(set(b.ids), set(b.train) | set(b.val_a) | set(b.val_d))
    def test_job_lock_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.npz"
            with io.Job(p) as a, io.Job(p) as b: self.assertTrue(a.todo); self.assertFalse(b.todo); io.save_npz(p, x=np.ones(2))
            with io.Job(p) as c: self.assertFalse(c.todo)
            self.assertEqual([q.name for q in Path(d).iterdir()], ["a.npz"])
            try:
                with io.Job(Path(d) / "c.npz") as j: raise RuntimeError
            except RuntimeError: pass
            with io.Job(Path(d) / "c.npz") as j: self.assertTrue(j.todo)


if __name__ == "__main__": unittest.main()
