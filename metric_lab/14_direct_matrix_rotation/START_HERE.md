# Lab 14 — how to run

- Branch / worktree: `lab14-direct-matrix`, `D:/Projects/rotation/mod-rot-4-lab14`. The original worktree (Lab 13) is never touched.
- Paths: `configs/paths.json` (frozen source root, read-only; Lab 14 output root). Environment: existing `py11` (no new packages), CPU only, 1 BLAS thread per worker, 2 workers.
- Protocol: `README.md` (unchanged). Results: `README_RESULTS.md`. Log: `EXPERIMENT_LOG.md`.

```
PY=/d/Programs/anaconda_new/envs/py11/python
cd tests && $PY -m unittest discover -v          # mathematical / firewall acceptance (needs prepared inputs)
$PY run.py prepare                               # frozen payloads -> blind / eval_only files, hashes
$PY run_all.py --run-id DMA01 --jobs 2           # register, blind, lock, evaluate, archive (resumable)
```

One representation serves all waves: `subject_features.py` compresses each subject's own (X, Y) into features F; `moments.py` estimates signed
latent tensors of Z -> F (`mom` raw Wick moments, `polD` global polynomial, `loc` local quadratic; suffix `x` = cross-fitted trial halves);
`tensor.py` rotates them exactly; `metrics.py` holds one registry for all models; `search.py` searches O(k) for all metrics at once.
