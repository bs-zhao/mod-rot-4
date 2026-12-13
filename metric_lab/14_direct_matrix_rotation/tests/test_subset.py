import sys, unittest; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, run
from directrot import metrics


class T(unittest.TestCase):
    def test_folds(self):
        t = np.arange(1000, 6600); d = [run.subset(t, ("drop", f, 5)) for f in range(5)]; h = [run.subset(t, ("keep", f, 2)) for f in range(2)]
        self.assertTrue(all(len(x) == 4480 for x in d)); self.assertTrue(np.array_equal(np.sort(np.concatenate(h)), t)); self.assertTrue(np.array_equal(np.sort(np.concatenate([np.setdiff1d(t, x) for x in d])), t))
    def test_frozen(self): self.assertEqual(list(metrics.frozen_registry()), list(metrics.FROZEN))


if __name__ == "__main__": unittest.main()
