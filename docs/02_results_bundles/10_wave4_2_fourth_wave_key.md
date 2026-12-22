> 结果包 README 副本。原位置（本地，不在 git 中）：`outputs/metric_lab/10_wave4_2_fourth_wave_key/README.md`；压缩包：`outputs/metric_lab/10_wave4_2_fourth_wave_key.zip`（如有）。文中相对链接指向结果包内部。

# 10_wave4_2_fourth_wave_key — key results of the wave 4-2 fourth wave (Metric Lab 10)

Compact bundle (≈ 385 MB unzipped) of the fourth wave specified in `docs/00_project_flow/wave4-2/04_fourth_wave_README.md` and implemented
in `metric_lab/10_wave4_2_fourth_wave/` (code, commit 93584b1 on main).  The full run directory is
`outputs/metric_lab/10_wave4_2_fourth_wave/W4r1/` (≈ 6.8 GB); this bundle keeps every result, every blind search output and every
trained confirmation NP, and drops only arrays that regenerate deterministically (section 5).
`LAB_README.md` is a copy of the lab README (full discussion); this file describes the bundle and summarises the findings.

---

## 1. Findings in one page

**W4-00 — exact replay (gate passed).**  The historical FIN-SENS observation (RW-GL-l0.75-a1.0, raw Z / s9, measure Q05, integration
seed 31, search seeds 31/73/101: 36/36 runs pass) is reproduced exactly: Lab 10 caches equal the Lab 08 caches (max relative J
difference 0), all archived finalists re-score to < 1e-10, the re-executed S0 searches return the same selections (68/72 bit-identical,
4 at 1-4e-8 with identical loss), recovery 36/36 (s9) re-derived from the archived rotations.  9/9 unit tests pass
(`results/validation_checks.csv`, `results/replay_audit.csv`).

**W4-01 — replication: the 12/12 does NOT replicate.**  RW-GL / Q05 / s9 passes **11/12** toys in every batch; only CR4 fails.

| batch | design | s9 toys (runs) | CR4 s9 |
|---|---|---|---|
| REP-1 | Q05 C, integration 31/73/101 × search 31/73/101 | 11/12 (105/108) | 6/9 (seeds 31, 73 pass; 101 fails) |
| REP-2 | fresh integration seeds 307/401/503 | 11/12 (99/108) | 0/9 |
| REP-3 | independent high-fidelity D, seeds 211/613 | 11/12 (66/72) | 0/6 |
| REP-2C | W3 Q01 lock on the fresh seeds (control) | 11/12 (102/108) | 3/9 |
| Lab 09 FIN | W3 Q01 lock, Lab 09 seeds (control) | 11/12 (99/108) | 0/9 |

s9_2 is 10/12 throughout (CR4 and CR4L fail).  REP-4: every finalist re-scored on two independent D caches; in all 12 toys the found
rotation has LOWER loss than the supervised R\* on every cache (the Q05 minimum is never R\* itself; where recovery passes it is a nearby
rotation); 42 blind S1 (5× budget) escalations changed no outcome; CR4 failures are objective / estimand issues, not optimizer failures.

**W4-02 — why CR4 changed: finite-integration luck on a near-tie.**  Controlled laws on the same X panel with matched normals:
empirical latent laws (Q01, M-E, M-I) never pass CR4 (0/9 each); Gaussian laws pass CR4 exactly for the standard-normal draws of
seeds 31 and 73 — the joint Gaussian M-J behaves identically to the diagonal M-D (= Q05), so removing covariance is not the cause.
Over all Gaussian draws CR4 passes 2/8.  Mechanism: the good (Q05 seed-31) and the bad (Q01) CR4 rotations are two distinct basins
separated by a ~.003 barrier, both ~.011-.013 below L(R\*) on every measure (row-weight term ≈ −.02 outweighs row-score term ≈ +.007),
differing by only ±2e-4 with a latent-block bootstrap SD ≈ 1e-4.  Learned Z is near-Gaussian; Q05 draws are not off-support.

**W4-03 — three gaps under the O-true analytic oracle.**  Gap 1: RW-GL practically adequate on 8/8 analytic targets (exact support
5/8; confirmed global counterexamples on CR3 and CR4 lie only d_SP .05-.065 from a signed permutation).  Gap 2: RW-GL both-marginal
23/24 libraries at every Q05 seed (22/24 at D 211); only CR4 s9 fails, on the inferred (decoder) side.  W3 Q01 baseline 22/24.

**W4-04 — robustness.**  Q02 / Q03 / Q04 behave like Q01 / Q05 (only CR4 fails); bank masks MASK-COL and decoder-only FULL pass 4/4
(s9); secondary saved NPs 5/5 under Q05 and Q01, **including a retrained CR4 NP (CR4#r2, 9/9)**.

**W4-05 — lock and fresh-data confirmation.**  Locked `W4-Q05-v1` (RW-GL, raw Z, Q05, S0, primary single deployment = lowest loss on an
independent Q05 D cache among the 9 selections), recorded as a development selection; W3 lock untouched.  CONF-A: 1 new data seed ×
2 new NP training seeds × 12 toys = 24 fresh NPs, every blind output hashed before truth was opened:

| method (s9) | NP units passing all 9 runs | runs |
|---|---|---|
| **W4-Q05-v1 (locked)** | **21/24** (single deployment 21/24; 10/12 toys with both NPs) | 195/216 |
| W3 Q01 lock (control) | 20/24 | 186/216 |
| E02 (control) | 13/24 | 126/216 |

CR4 passes on both new NPs; CR4L fails on both new NPs for every method because those NPs failed Stage A (linear R² of T on Z ≈ .35;
supervised MCC .53, leakage .71); CR3 fails on one NP by leakage .311 (threshold .3).  Classic families pass every NP.

**Overall.**  Q05 is retained as a limited-scope candidate at least as good as the W3 Q01 lock — not a 12/12 method.  Not run: the 48-NP
panel (second data seed), CONF-B, CONF-C / W4-06 (no reviewed novel-family registry), O-ref, the Z→T bridge, the context diagnostic.

---

## 2. Contents

Truth column: **blind** = produced without T / R\* / f (safe to give to a blind pipeline); **eval** = contains or was computed with truth.

| path | size | truth | what |
|---|---|---|---|
| `README.md` | — | — | this file |
| `LAB_README.md` | 20 KB | — | lab README (full write-up, deviations, how to run) |
| `configs/` | 20 KB | — | frozen protocol configs: `primary_candidate.json`, `replication_protocol.json` (every batch / seed), `measure_diagnostics.json`, `gap_protocol.json`, `confirmation_protocol.json` |
| `results/` | 8.8 MB | eval | every analyzer table (same as the committed `metric_lab/10_wave4_2_fourth_wave/results/`), see section 3 |
| `results/figures/` | — | eval | fig1 T–U heatmaps (s9, s9_2), fig2 replication, fig3 CR4 landscape + sensitivity, fig4 support / energy, fig5 oracle gaps, fig6 secondary + confirmation |
| `W4r1/blind/<batch>/<toy>/<cid>__<measure>.npz` (+ `.trace.csv.gz`) | 46 MB | blind | every search job: REP-1/2/2C/3/4, MG, MS, MIX, RB-Q/MASK/SEC, CONF-A, CONF-A-D, CONF-A-CTRL (+ `CONF-A/<run>/deployment.json`, `REP-4/<toy>/reeval.csv`) |
| `W4r1/eval_only/oracle_global/` | — | eval | Gap 1 per candidate × target: summary row (csv) and all finalists (npz: Q, f, d_SP, paired D differences) |
| `W4r1/eval_only/oracle_cache/<toy>/otrue_<fid>_s<seed>.npz` | — | eval | O-true analytic moment caches (C 31/73/101, D 211/613) |
| `W4r1/eval_only/gap2/<toy>.csv.gz` | — | eval | Gap 2 flags per toy / variant / measure / seed / candidate |
| `W4r1/eval_only/measure_diag/<toy>__<part>.csv.gz` | 0.9 MB | blind (support, tail_energy, predictive) / eval (decomposition, geodesics, block_bootstrap) | per-toy W4-02 diagnostics before merging |
| `W4r1/logs/` | 1.7 MB | — | every job / cache / training / driver log |
| `W4r1/confirmation/confirmation_manifest.json` | 12 KB | — | CONF-A registration (24 runs, seeds, betas, latent dims), written before any confirmation output |
| `W4r1/confirmation/runs/<run_id>.json` | — | — | per-run training record (run dir, seconds) |
| `W4r1/confirmation/eval_only/<toy>@D<data>T<train>.npz` | 6.3 MB | eval | T, TEST ids, S8 / S8_2 TRAIN-fit supervised references per confirmation NP |
| `W4r1/confirmation/D2026112801/outputs/nn/<toy>/<condition>/repeat01/` | 321 MB | eval (S8) / blind (S3, S5) | the 24 trained confirmation NPs: `s3_train/checkpoint.pt` + history + summary, `s5_extract_z/latent.npz`, `s8_*` supervised rotations (contain T-derived fits), `splits.npz`, config / manifest |
| `W4r1/confirmation/D2026112801/outputs/models/generate/<toy>/s1_generate__manifest.json`, `models/precheck/` | — | — | dataset manifests (seed, sha256) and S2 qualification reports of the 12 fresh datasets |

## 3. Main result tables (`results/`)

| file | content |
|---|---|
| `report_tables.md` | every summary table (analyzer-generated) |
| `replay_audit.csv`, `replay_summary.json` | W4-00 checks A-G |
| `validation_checks.csv`, `w4_manifest.json` | unit tests; code / payload hashes of the inputs |
| `rep_recovery.csv` (+ `rep_locks.csv`, `rep_found_rotations.npz`, `rep_recovery_correlations.npz`) | every REP-1/2/2C/3/4 run: TEST MCC, min matched, leakage, supervised reference, gap, pass flags (Lab 05, gap .02, common leak .2 / .3, absolute), L̂, L(R\*), τ, failure category |
| `coverage.csv` | toys passing all runs per batch / candidate / measure / variant, incl. Lab 09 controls |
| `independent_reeval.csv` | REP-4 flags, D ranks, paired L(R̂) − L(R\*) on C and both D caches |
| `deployment_readout_dev.csv` | single-deployment rules on development cells |
| `measure_recovery.csv` (+ locks / rotations / correlations) | MG, MS, MIX runs |
| `robustness_recovery.csv` (+ locks / rotations / correlations) | RB-Q, RB-MASK, RB-SEC runs |
| `support_diagnostics.csv`, `tail_energy.csv`, `predictive_by_tail.csv` | W4-02 support diagnostics |
| `loss_decomposition.csv`, `loss_decomposition_rows.csv.gz`, `cr4_geodesics.csv.gz`, `block_bootstrap.csv` | W4-02 mechanism |
| `oracle_global.csv`, `gap2_curves.csv.gz`, `gap2_summary.csv` | W4-03 |
| `algorithm_lock_W4.json` | the W4-Q05-v1 lock (sha256 `d487357cc6726f024e42c3a0d50e076d6ac7a80bc41427765e8d4cf118be62e8`) |
| `confirmation_locks.csv`, `confirmation_recovery.csv`, `confirmation_runs.csv` | CONF-A: hashes of every blind output (written first), all runs of every arm, per-NP Stage A and supervised references |

## 4. Job-file format (`W4r1/blind/**/*.npz`)

Written by Lab 08 `run_blind.save_job`.  Keys: `<variant>|<measure>@<fidelity>|<mask>|i<integration seed>|s<search seed>|<budget>|<field>`
with field `R` (selected k × k rotation, U = R V), `finalQ` (all refined finalists), `start_vals` (losses of all starts); plus `diag`
(JSON per key: TRAIN loss f, VALIDATION loss, best index, ties, near-minima separation, convergence, evaluations, seconds, start
min / p95, cache tags, batch, cid) and `meta` (JSON: batch, toy, candidate spec, code hash, git commit, payload hashes).
The trace CSV lists every finalist (start, initial / final loss, validation loss, selected).  Example:
`REP-1/CR4/RW-GL-l0.75-a1.0__Q05.npz` key `s9|Q05@C|FULL|i31|s31|S0|R`.  Variant s9: V = Z; s9_2: V = (Z − mean) / SD over all subjects.
Toy ids of confirmation runs: `<toy>@D2026112801T<train seed>`.

## 5. Not included and how to regenerate

| omitted | size | regenerate (from `metric_lab/10_wave4_2_fourth_wave/`, py11, `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`) |
|---|---|---|
| `W4r1/moment_cache/` (all train / validation measure caches incl. block files, development and confirmation) | 372 MB | `python run_replication.py --caches --toy <toy>` (development); confirmation caches are rebuilt by `run_confirmation.py --blind` — deterministic, bit-identical (tested) |
| `W4r1/confirmation/D2026112801/outputs/models/generate/*/s1_generate__dataset.npz` (+ copied banks) | 1.5 GB | `python run_confirmation.py --generate --toy <toy>` (unchanged S1/S2, data seed 2026112801, design seed 20261023; verify `dataset_sha256` against the included manifests) |
| `W4r1/confirmation/payload/` | 4.5 GB | `python run_confirmation.py --payload` (needs the datasets above and the included NP runs; requires the verified lock) |

The NP checkpoints are included (≈ 14 GPU-hours to retrain), so the datasets + payloads are enough to re-run every CONF-A search.
Lab 08 / Lab 09 inputs (blind payloads, FIN / FIN-SENS job files, caches) are not copied; see the Lab 09 key bundle.

## 6. Caveats

* Q05 was chosen post hoc from Lab 09 FIN-SENS; the W4 lock is a development selection.  CONF-A is one data seed × two trainings.
* MS sensitivity laws ran at integration seed 31 only and share its normals → not independent evidence; the 3-seed controlled grid is.
* The fixed-pair (i31/s31) deployment readout is biased in development (it is the post-hoc cell); the frozen primary rule is D-ranked.
* Paths in job `meta` / manifests are absolute paths of the original machine.  `git core.autocrlf=true`: lock verification uses canonical
  LF text hashes (`freeze_algorithm.py --verify`).
* Confirmation NP folders under `outputs/nn/<toy>/<condition>` use the condition fingerprint of the training arguments (two folders per
  toy = the two training seeds; map them through `W4r1/confirmation/runs/*.json`).
