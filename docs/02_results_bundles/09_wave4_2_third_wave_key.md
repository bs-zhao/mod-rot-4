> 结果包 README 副本。原位置（本地，不在 git 中）：`outputs/metric_lab/09_wave4_2_third_wave_key/README.md`；压缩包：`outputs/metric_lab/09_wave4_2_third_wave_key.zip`（如有）。文中相对链接指向结果包内部。

# Wave 4-2 third wave (W3r1): key results bundle

This is a curated copy of `outputs/metric_lab/09_wave4_2_third_wave/W3r1` (about 630 MB) plus the lab's summary tables, figures, configs and algorithm lock. The bundle is **about 451 MB in 6,779 files**.

- **Code:** `metric_lab/09_wave4_2_third_wave/`, commit a206fe2 (`metric_lab/09: wave 4-2 third wave (W3-00..W3-06) on the 12 test beds`).
- **Specification:** `docs/00_project_flow/wave4-2/03_third_wave_README.md`.
- **Full findings, deviations and how to run:** `LAB_README.md`, a copy of the lab README.
- **All generated tables:** `results/report_tables.md`.

All results are **development results** on the 12 formal test beds (C1, C2, C3, CR3, CR4, CR5 and the `L` variants), each with the two library variants S9 (raw Z) and S9_2 (marginally standardised Z). No NP was retrained, no third-order derivative was used, and independent confirmation (CONF-A/B/C) was **not** run.

---

## 1. What the third wave found, in one page

Pass criterion (evaluation only): MCC ≥ supervised − .05 **and** leak max < .2 (C) / < .3 (CR). A toy passes a panel only if every run passes. The finalist panel is 3 integration seeds (31 / 73 / 101) × 3 search seeds.

| Fixed blind algorithm (FIN, 3 × 3 seeds) | S9 toys | S9_2 toys | Libraries /24 | Failing toys |
|---|---|---|---|---|
| **RW-GL-l0.75-a1.0, locked (S9)** | **11/12** | 10/12 | **21** | S9: CR4; S9_2: CR4, CR4L |
| MX-SEL (blind E/X selector) | 10 | 10 | 20 | CR3L, CR4L |
| MX-F-w0.75 (fusion; MX-SEL support job) | 10 | 10 | 20 | CR3L, CR4L |
| MX-F-eps0.1 / eps0.25 / w0.5 / w0.5-q9505 | 8 | 10 | 18 | CR3L + CR4L or CR4 (S9_2) |
| E02 = B08.M03.c0.03 @ AD (W2 baseline) | 7 | 10 | 17 | S9_2: CR3, CR5 |
| RW-GL-l0.5-a1.0 / RW-ACT-b0.1 / RW-POW-a0.75-c0.01 / RW-ACT-b0.3 | 9 / 8 / 7 / 8 | 9 / 9 / 9 / 7 | 18 / 17 / 16 / 15 | mostly CR4 (+ others) |
| X02 = SL0.UXUU.e0.01 @ RBF | 6 | 7 | 13 | CR3(L), CR4(L), CR5L |
| ST-DA-col+mean-l0.25 (best gradient / contrast target) | 2 | 2 | 4 | all but C1 / C1L |

### Module by module

1. **W3-00 gate.**
   - 148/148 checks and 13/13 unit tests pass, including the truth firewall.
   - The W2 counts, losses (to 2.6e-15), the RBF refit and the E02 / X01 / X02 searches replay bit-identically.
2. **W3-01 row-weight repair.**
   - **Mechanism:** the exact decomposition ΔL = Σ w̄Δs + Σ s̄Δw shows that in every CR toy E02's wrong solution wins through the **weight** term (negative) while the row-score term is positive.
   - **Repair:** mixing 25% of the unweighted global support term into B08 (`RW-GL-l0.75-a1.0` = .75·POW(1, .03) + .25·B01.M03.c0.03) fixes CR3 and CR5 in all 9 runs of both variants.
   - **Bank estimands:** this recipe recovers every bank library (MASK-ALL under Q01 / Q02 / Q04 / Q05, and MASK-COL: 4/4 each).
   - **Remaining failure:** CR4 fails in every run (and CR4L in S9_2) with L(R̂) < L(R*). This is a *new* wrong minimum, an objective issue rather than a search issue.
3. **W3-02 fusion.**
   - **Estimator dependence:** B08 works on the frozen-decoder surface (AD); SL0.UXUU works on the RBF surface.
   - **Pilot vs finalists:** the same-frame fusion MX-F-eps0.25 reached 12/12 at pilot (S9_2, one seed) but only 10/12 under 3 × 3 seeds, so it did not replicate.
   - **Complementarity:** the fusions and MX-SEL pass CR4 (9/9) where RW-GL fails, but fail CR3L, where RW-GL passes. Only a retrospective union covers all toys, so **no 12/12 claim** is made.
4. **W3-03 extended structure.**
   - **G / D targets:** gradient (G) and observed-stimulus contrast (D) targets are analytic local perfect 0/24 and blind ≤ 2/12.
   - **Full bank vs interior:** full-bank contrast does not beat interior contrast or same-grid pooled HE (which reaches 9/12).
   - **Reduced-axis (ST-E):** the deletion effect fails local Gap 1 and blind 0/12.
5. **W3-04 disjoint context (frozen encoder).**
   - **Stage A:** improves strongly with context (CR3 supervised R² .17 at 25 trials → .58 at 200 → .76 at the official full context).
   - **Stage B:** the repaired objective tracks the same-context ceiling at every context size (10–12/12 toys). Representation quality is therefore not what limits RW-GL.
6. **W3-05 Gap 1.**
   - The analytic global search over 8 logit targets gives RW-GL 8/8 practically adequate (worst displaced minimum d_SP .061), against E02 6/8.
   - The fusion analytic analogue has empirical support on 8/8.
7. **W3-06 lock.** `freeze_algorithm.py --auto` applies the section 23 rule and locks **RW-GL-l0.75-a1.0, S9** (`results/algorithm_lock.json`, sha256 `cf40744f…`; `--verify`: no changed files). The lock is a development selection made with T; it is not a confirmed algorithm.

---

## 2. Contents

| Path | What it is | Truth? |
|---|---|---|
| `LAB_README.md` | Lab 09 README: detailed findings per module, decision table, deviations, how to run | – |
| `configs/` | `repair_candidates.json` (39 RW recipes + controls), `fusion_candidates.json`, `structure_candidates.json` (52 G / D / RA targets), `finalists.json` (frozen escalation output), `confirmation_protocol.json` | no |
| `results/report_tables.md` | Every table, generated by `analyze.py` | eval |
| `results/validation_checks.csv`, `replay_audit.csv`, `w3_manifest.json`, `config_snapshot.json` | W3-00 gate and snapshot | eval |
| `results/repair_decomposition.csv.gz`, `repair_geodesic.csv.gz`, `repair_old_vs_ref.csv.gz` | W3-01 RW-A: exact row decomposition (row scores, weights, active masks), geodesic R* → R̂ profiles, old-vs-reference ordering per recipe | eval |
| `results/local_flags.csv.gz` | Local Gap 1 (analytic) / Gap 2 (inferred) flags: RW-B, ST-A, ST-E; Q01 pilot and fidelity C seeds 31 / 73 / 101 | eval |
| `results/pilot_*.csv`, `pilot_found_rotations.npz`, `pilot_search_trace.csv.gz`, `coverage.csv` | All pilot blind runs (RW-C, MX-A, MX-B, MX-SEL, ST-B, ST-E) with locks, selected R, TEST recovery, failure category and coverage | eval |
| `results/pareto_front.csv` | W3-02 E/X Pareto diagnostics | eval |
| `results/reduced_axis_summary.csv.gz`, `reduced_axis_equivalence.csv` | W3-03 ST-E local sweeps, estimator checks | eval |
| `results/context_diagnostics.csv`, `context_recovery.csv`, `context_local.csv` | W3-04 Stage A, Stage B, local Gap 2 per representation | eval |
| `results/oracle_summary.csv` | W3-05 exact / practical Gap 1 (8 analytic targets) | eval |
| `results/finalist_recovery.csv`, `finalist_coverage.csv`, `finalist_reeval.csv`, `finalist_sensitivity_recovery.csv` | W3-05 finalists: FIN 3 × 3, FIN-D independent re-evaluation and escalated searches, FIN-SENS measure / mask sensitivity | eval |
| `results/final_selection.csv`, `algorithm_lock.json` | W3-06 section 23 ranking and the hash-signed lock | eval |
| `results/figures/` | fig1 row decomposition, fig2 repair coverage, fig3 Pareto, fig4 contrast full vs interior, fig5 local flags, fig6 context, fig7 TEST heatmaps (locked RW-GL S9 vs E02 S9_2, every toy), fig8 Gap 1 loss / distance / recovery | eval |
| `results/rwmx_*`, `mxb_*`, `finpreview_*` | Temporary preview evaluations made while finalists ran; superseded by `finalist_*` | eval |
| `W3r1/blind/<batch>/<toy>/<cid>.npz` (+ `.trace.csv.gz`) | Blind job files: RW-C (516), MX-A (96), MX-B (108), MX-SEL (12), ST-B (624), ST-E (12), FIN (180), FIN-D (168, + `.reeval.csv`), FIN-SENS (72) | **no** |
| `W3r1/context/<toy>/reps.npz` | Re-encoded representations (`full`, `N\|seed\|size`, `R\|seed\|size\|block`; arrays `Z`, `LV`) | no |
| `W3r1/context/<toy>/moments/`, `blind/` | W3-04 moment caches and blind search jobs per representation | no |
| `W3r1/context/<toy>/diagnostics.csv`, `recovery.csv`, `local.csv` | Per-toy W3-04 evaluation (merged into `results/context_*`) | eval |
| `W3r1/moment_cache/<toy>/` | HE moments on the W2 RBF-block D1 surrogate for the extra integration seeds 73 / 101 and the independent D cache (seed 211), computed from the saved W2 RBF state; all other caches are read from Lab 08 | no |
| `W3r1/local/he`, `grad`, `struct` | Evaluation-only local sweeps (HE: Lab 07 tensors; gradient / structural: TEST pilot grid, decoder vs oracle) | eval |
| `W3r1/oracle_global/*.csv` | One row per candidate × analytic target (category, best finalist, ideal / transferred recovery) | eval |
| `W3r1/reduced_axis/` | ST-E per-toy local and equivalence checks | eval |
| `W3r1/logs/` | Logs of every batch, encoding, evaluation and merge | – |

"eval" means the file was produced after locking and contains truth-referenced numbers. Never feed it into blind code.

### Blind job file format

Keys are `<variant>|<measure>|<mask>|i<integration seed>|s<search seed>|<budget>|<field>`, for example `s9|Q01|FULL|i31|s31|S0|R`. The fields are:

- `R`: the selected rotation;
- `finalQ`: every refined finalist;
- `start_vals`: losses of the starts;
- `diag`: convergence, ties, near-minima separation, evaluations, seconds;
- `meta`: candidate spec, code hash, cache ids.

FIN-D files also hold the S1 (5× budget) and D-cache (`i211`) searches. FIN-SENS keys use Q02 / Q04 / Q05 and MASK-ALL / MASK-COL. The selection rule is the lowest TRAIN loss, with ties (relative 1e-9) broken by the VALIDATION cache; it never uses MCC.

---

## 3. Not included and how to regenerate

| Excluded | Size | Regenerate |
|---|---|---|
| `W3r1/grad_cache/<toy>/<split>_C_s<seed>.npz` (product-grid decoder gradients + HE on the same grid; TRAIN / VALIDATION seeds 31 / 73 / 101 and the independent D seed 211) | 203 MB | `cd metric_lab/09_wave4_2_third_wave && for t in C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L; do python prepare.py --toy $t; done` (deterministic, GPU optional) |
| Lab 08 inputs this wave reads: `outputs/metric_lab/08_wave4_2_second_wave/W2r1/blind_payload`, `moment_cache`, `inference` (RBF state), `eval_only` | 3.3 GB | `metric_lab/08_wave4_2_second_wave/prepare.py --toy <t>`; the key W2 bundle is `outputs/metric_lab/08_wave4_2_second_wave_key` |
| Lab 07 tensors used by evaluation-only local / oracle steps | – | `metric_lab/07_unified_benchmark` pipeline |

Nothing else from W3r1 was dropped.

---

## 4. Caveats to keep in mind when reading the numbers

- **Development, not confirmation.** Candidates were screened on the same 12 test beds, and the final selection used T. CONF-A (≥ 24 fresh NP trainings) was not run because of compute. `run_confirmation.py` refuses to run without a verified lock and a confirmation manifest.
- **Not run:**
  - ST-F (third-order structure; excluded by instruction);
  - HEFUS;
  - the 19.1 bridge / synthetic noise interventions;
  - ST-E at 3 × 3 (capped pilot only);
  - DC-N Stage B for X02.
- **DC-R is partial:** repeat blocks of 50 / 100 / 200 trials only.
- **Escalation exclusions** were declared before ranking:
  - recipes numerically identical to E02 / E01 / B01 / B07;
  - the ST-HE controls;
  - ST-E.
- **MX-SEL has no FIN-D re-evaluation** (no single objective; N/A by design).
- **Short contexts are out of distribution.** The 25- and 50-trial contexts are outside the encoder's training context-size range for 100% of subjects; their Stage A numbers are flagged.
- **Code hashes differ between some batches.** `wave3/jobs.py` and `run_search.py` were extended while batches ran; existing objectives were unchanged, and the W2 replays stay bit-identical.
- **The lock verification hashes the bytes of the working-copy files.** A checkout with different line endings (Git CRLF conversion on Windows) will report changed files even when the content is identical.
