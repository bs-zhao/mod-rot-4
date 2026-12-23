"""Strictly limited physical D data and subject-level trial sampling."""
from dataclasses import dataclass

import numpy as np

from .common import sha
from .prepare import DIRECT_KEYS


@dataclass
class Observations:
    v: np.ndarray
    x: np.ndarray
    y: np.ndarray
    counts: np.ndarray
    starts: np.ndarray
    bank: bool
    train: np.ndarray
    val_a: np.ndarray
    val_d: np.ndarray
    subject_ids: np.ndarray
    kind: str

    @classmethod
    def load(cls, path, digest, frame):
        if sha(path) != digest:
            raise ValueError("Frozen payload SHA mismatch")
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != DIRECT_KEYS:
                raise PermissionError("Unexpected fields in direct observations")
            raw = f["z"]
            v = raw if frame == "s9" else ((raw - f["center"]) / f["scale"])
            return cls(v, f["x"], f["y"], f["counts"], f["starts"], bool(f["fixed_bank"]),
                       f["train"], f["val_a"], f["val_d"], f["subject_ids"], str(f["response_kind"]))

    def batches(self, subjects, cap, seed, batch_size=32):
        # Separate per-subject RNGs keep every method and every batch on the same trial rows.
        width = min(cap, int(self.counts.max())) if cap else int(self.counts.max())
        if self.bank:
            common = np.sort(np.random.default_rng([seed, 150, 0]).choice(
                len(self.x), size=min(width, len(self.x)), replace=False))
        for start in range(0, len(subjects), batch_size):
            sub = subjects[start:start + batch_size]
            relative = np.zeros((len(sub), width), dtype=int)
            for i, s in enumerate(sub):
                n = min(width, int(self.counts[s]))
                if self.bank:
                    relative[i, :n] = common
                elif n == self.counts[s]:
                    relative[i, :n] = np.arange(n)
                else:
                    rng = np.random.default_rng([seed, 150, int(self.subject_ids[s]) + 1])
                    relative[i, :n] = np.sort(rng.choice(self.counts[s], n, replace=False))
            indices = self.starts[sub, None] + relative
            n = np.minimum(width, self.counts[sub])
            trial_weights = (np.arange(width) < n[:, None]) / n[:, None]
            yield self.v[sub], self.x[relative] if self.bank else self.x[indices], self.y[indices], trial_weights

    def design(self, subjects, cap, seed, stimulus_basis):
        gram, xy = [], []
        for _, x, y, t in self.batches(subjects, cap, seed):
            b = stimulus_basis.evaluate(x)
            gram.append(np.einsum("nt,ntx,nty->nxy", t, b, b, optimize=True))
            xy.append(np.einsum("nt,nt,ntx->nx", t, y, b, optimize=True))
        return np.concatenate(gram), np.concatenate(xy)
