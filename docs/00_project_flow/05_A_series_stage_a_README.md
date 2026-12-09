# 05 — A-series expansion: sequential Stage A qualification and NP training

**Scope:** prepare new, independently generated A-series test beds and freeze exactly one qualifying NP per toy. This is a work instruction, not a results report. Do not run any rotation, metric or inference experiments in this phase.

Sources: [01 Project purpose](01_project_purpose.md), [02 Test beds](02_test_beds.md), [A-series model definitions](../../models/A_SERIES.md), [original primary NP registry](../../metric_lab/07_unified_benchmark/configs/toy_registry.json), [KL implementation](../../nn/src/modrot4_nn/net/losses.py), [S7 regression](../../nn/s7_regression.py).

## 1. Scope and immutable legacy runs

The old C1/C2/C3/CR3/CR4/CR5 and their L counterparts are completely out of the execution queue. Do not regenerate their data, rerun precheck, train another NP, select a better repeat, run a new rotation, or modify any old output. For later comparisons use the original designated primary checkpoints in section 2, not the secondary repeats, later beta scans or a retrospective winner selected by rotation performance. The existing files are the authoritative checkpoints; no copying or rewriting is necessary.

A4/A4L are deleted from the active registries and generating implementation: only the product c*d is identifiable. Do not generate or train them, even as negative controls. Keep the source numbering gap (A5 is still T5). Existing untracked local outputs, if any, are not deleted by the repository change; ignore them. The current queue has **20 new toys, ten choice and ten L**. The original 12 remain available; total 32 supported model IDs.

Process strictly one toy at a time in this order:

    A1, A1L, A2, A2L, A3, A3L,
    A5, A5L, A6, A6L, A7, A7L,
    A8, A8L, A9, A9L, A10, A10L, A11, A11L

Each variant is independent for qualification and training; a failed choice does not prevent the paired L version from being attempted. Only one active toy and at most one active training configuration in the queue. Stop its pipeline immediately after first qualifying S7 or a documented failure; then move to the next toy. No S8, S8_2, S9, S9_2, or metric_lab runs.

**Amendment 2026-12-04:** choice A1 failed S2 with the source logit and was redesigned to `eta = 8*(a*x^b - 0.3)` (see [A-series definitions](../../models/A_SERIES.md)). A1L is unchanged. Choice A2 likewise failed S2 and was redesigned to `eta = 3*(a*x1+b*x2+c-1)`; A2L is unchanged. Choice A3 failed S2 and was redesigned to `eta = 12*(a*x1+a*b*x2-0.2)`; A3L is unchanged. A6 failed S2; both A6 and A6L were redesigned to take `z = 2x-1` (A6 also scaled to `3*(eta-0.5)`). A7 failed S2; both A7 and A7L likewise take `z = 2x-1` (A7 scaled to `6*(eta-0.5)`). Choice A5 failed S2; A5 and A5L are excluded from the campaign (no redesign; code and data kept; A5L never run). Choice A8 failed S2; both A8 and A8L use `eta = a*x1^b+3*c*d*x2^b+c*(2*x3-1)` with `c ~ U(0.25,1)` (A8 logit `4*(eta-1)`). Choice A9 failed S2; both A9 and A9L take `z = 2x-1`, with no shift or scaling. A10 failed S2 in both variants; both keep the formula and change only ranges. First design (X in (0,2), a in [1,6], b in [0.25,2], c in [0,1], d in [-9,-2]) passed S2 but failed S7 with only 3 of 4 Z dimensions active; it was replaced on 2026-12-06 by X in (0,1), a in [1,5], b in [0.5,5.5], c in [0,2], d in [-3.3,-0.3]. Choice A11 failed S2 (tau_u r .703) and was redesigned on 2026-12-06 with physical tau = 1+5*tau_u (source 0.5+3.5*tau_u); A11L was unchanged. Both variants then failed S7 (the logit curves are nearly 2-dimensional), so on 2026-12-09 both A11 and A11L were redesigned with alpha in [0.02,2], lambda in [0.3,2], gamma in [0.02,3], tau in [1,6] (formula and X unchanged). On any further S2 failure, stop and report the cause; the redesign decision is made case by case before continuing.

**Running record:** final beta, TEST R2 and status of every model are maintained in [06 beta registry](06_beta_registry_README.md).

## 2. Original C/CR NP references (read-only)

The following is the exact **primary** panel in document 02 and Lab 07, not a new scan. The run paths below are relative to outputs/nn/. These are the established reference settings available in the repository. The records do not establish that every primary checkpoint was chronologically the first-ever training attempt; the L documentation explicitly describes a previous validation-based beta scan. The present task freezes these designated original primary runs, regardless of other experiments.

| Toy | k | beta | Run path |
|---|---:|---:|---|
| C1 | 4 | .0005 | C1/beta0p0005_lambda0_ctx0p25to0p8_L4_a73b15c147/repeat01 |
| C2 | 4 | .0005 | C2/beta0p0005_lambda0_ctx0p25to0p8_L4_a73b15c147/repeat01 |
| C3 | 6 | .0005 | C3/beta0p0005_lambda0_ctx0p25to0p8_L6_99df1d7a92/repeat01 |
| CR3 | 4 | .0005 | CR3/beta0p0005_lambda0_ctx0p25to0p8_L4_a73b15c147/repeat01 |
| CR4 | 3 | .0005 | CR4/beta0p0005_lambda0_ctx0p25to0p8_L3_09fe72d2fe/repeat01 |
| CR5 | 3 | .0005 | CR5/beta0p0005_lambda0_ctx0p25to0p8_L3_09fe72d2fe/repeat01 |
| C1L | 4 | .018 | C1L/beta0p018_lambda0_ctx0p25to0p8_L4_694ebc0d12/repeat01 |
| C2L | 4 | .018 | C2L/beta0p018_lambda0_ctx0p25to0p8_L4_694ebc0d12/repeat01 |
| C3L | 6 | .006 | C3L/beta0p006_lambda0_ctx0p25to0p8_L6_4ade5ca369/repeat01 |
| CR3L | 4 | .003 | CR3L/beta0p003_lambda0_ctx0p25to0p8_L4_f7b516956e/repeat01 |
| CR4L | 3 | .001 | CR4L/beta0p001_lambda0_ctx0p25to0p8_L3_d0bd42a54e/repeat01 |
| CR5L | 3 | .006 | CR5L/beta0p006_lambda0_ctx0p25to0p8_L3_db03bec16e/repeat01 |

Use the settings only as starting-value anchors. No old checkpoint is required as a warm start for a new A model.

## 3. Starting beta calculation

The existing objective is reconstruction + beta * KL, with the KL summed over latent coordinates and averaged over subjects:

    KL = mean_subject [sum_j KL(q(z_j | context) || N(0,1))]

For a reference latent dimension k_ref and a new dimension k, set

    beta_start = beta_ref * k_ref / k

This approximately matches the total regularization budget if the mean KL per coordinate is similar. This is an initialization heuristic, not a mathematical equivalence: the per-coordinate KL, reconstruction scale, information content, and optimization dynamics can differ. For choice use a four-dimensional reference with beta=.0005 for all families (C1/C2 for linear-in-T or CR3 for nonlinear-in-T). For L use the closest structural reference: C1L/C2L for linear effects, C3L for stimulus interactions, CR3L for nonlinear parameter coupling and CPT. In particular A5 is nonlinear in X but linear in T; A6 is also linear in T. Choice and L have different reconstruction losses, so never borrow a choice beta directly as an L beta.

The fixed starting table is below; A2 choice is rounded to 0.00067. These are proposed starting values, not claimed successful trainings. The Stage A threshold extends the document 01 convention (.70 for classic, .65 for CR) by distinguishing linear-in-T and nonlinear-in-T. This assignment is a new, predeclared protocol decision, not an existing source requirement for A toys.

| Model pair | k = dim(T) = dim(Z) | X dim | T structure | Choice reference | Choice beta start | L reference | L beta start | minimum full-Z TEST R2, both |
|---|---:|---:|---|---|---:|---|---:|---:|
| A1 / A1L | 2 | 1 | nonlinear (power) | CR3 | .001 | CR3L | .006 | .65 |
| A2 / A2L | 3 | 2 | linear | C1 | .00067 | C1L | .024 | .70 |
| A3 / A3L | 2 | 2 | nonlinear (ab) | CR3 | .001 | CR3L | .006 | .65 |
| A5 / A5L | 4 | 2 | linear in T, quadratic X | C2 | .0005 | C2L | .018 | .70 |
| A6 / A6L | 4 | 2 | linear in T, X interaction | C2 | .0005 | C3L | .009 | .70 |
| A7 / A7L | 2 | 1 | nonlinear (exp) | CR3 | .001 | CR3L | .006 | .65 |
| A8 / A8L | 4 | 3 | nonlinear (shared exponent, cd) | CR3 | .0005 | CR3L | .003 | .65 |
| A9 / A9L | 4 | 4 | linear in T, C2-like | C2 | .0005 | C2L | .018 | .70 |
| A10 / A10L | 4 | 2 | nonlinear (shared exponent, ac) | CR3 | .0005 | CR3L | .003 | .65 |
| A11 / A11L | 4 | 6 | nonlinear (CPT) | CR3 | .0005 | CR3L | .003 | .65 |

The stage gate is fixed before any A-series training. Do not lower thresholds after seeing failures.

## 4. Per-toy decision protocol

    S1 Generate -> S2 Precheck
                      |
                      +-- unqualified -> log S2_FAIL -> NEXT TOY
                      |
                      +-- qualified -> S3 Train(beta) -> S4 Evaluate
                                         -> S5 Extract Z -> S6 Diagnostics
                                         -> S7 Full-Z linear regression
                                              |
                                              +-- every T passes -> FREEZE -> NEXT TOY
                                              |
                                              +-- any T fails -> beta/2
                                                   -> S3 ... S7 (same data)
                                                   -> if budget exhausted, log failure -> NEXT TOY

### S1 — generate only this model

Use current source-faithful A-series data generation: 8000 subjects, 500 trials each, independent unit-cube T and per-trial X, original eta. Choice = Bernoulli(sigmoid(eta)); L = eta + Gaussian noise with signal ratio .8. The paired variants use the same T/X/eta streams with the same data seed. Do not regenerate data when changing beta. Do not adjust the logit scale, priors, stimulus support or trial count within this campaign. If a model fails precheck, log the failure and return to design questions in a separate future task. A weak effect or poorly conditioned design cannot be repaired by beta.

S1 creates outputs/models/generate/<MODEL>/s1_generate__dataset.npz and s1_generate__manifest.json. It refuses to overwrite an existing dataset. On a restart, reuse an existing compatible dataset only after verifying model ID, subjects, seeds, manifest and dataset SHA256. If incompatible, stop that model and report it; do not silently archive or regenerate existing files.

### S2 — unchanged statistical qualification

Run the existing precheck on this exact S1 dataset. Require qualified=true, dataset hash equality, all structural/response checks passed, Fisher full-rank fraction >=.95, and MLE Pearson r >=.75 for **every** true T coordinate on the existing 100-subject assessment (minimum conclusive sample 30). L uses its existing Gaussian recovery and noise check. Neither an average r nor an R2 threshold substitutes for S2. The output is outputs/models/precheck/<MODEL>/s2_precheck__report.json and recovery CSV.

If S2 exits nonzero because a completed report is unqualified, record all per-parameter r, Fisher rank fraction and failed checks; do not launch S3. A crash/missing report is a technical error, not a scientific S2 failure. Fix reproducible code/environment errors or explicitly defer the toy; never bypass S3's qualification gate. Choice and L are treated separately.

### S3 — train exactly one NP configuration at a time

Reuse the existing NP implementation without architecture, loss, normalization, data-split or optimizer changes. Each attempt is a fresh training run from initialization, not a fine-tune of the previous beta and not a restart from C/CR checkpoints.

| Parameter | Fixed setting |
|---|---|
| latent dim | exact true parameter count from section 3 |
| beta | table start, then halved only if S7 fails |
| lambda-sparse | 0 |
| subjects per batch | 128 |
| learning rate | .0005 |
| weight decay | 0 |
| context fraction | .25–.80 |
| split | existing 70/15/15 subject split, seed 31 |
| train seed argument / repeat | 31 / 1 |
| max epochs | choice 500, L 5000 |
| patience | 50 |
| min-delta | 0 |
| device | auto (or explicit same GPU if needed) |

The epoch limits are the current CLI defaults; no special 500-epoch cap is carried over from the old C1L/C2L runs. The existing stable_run_seed uses beta as part of its seed derivation, so changing beta also changes the derived initialization. We keep the seed argument and repeat fixed, and do not claim this is a controlled causal comparison of beta alone. The checkpoint selected by the existing validation-loss rule is used. Never cherry-pick an epoch using T.

### S4–S6 — evaluate, extract, diagnose

S4: existing fixed-context predictive evaluation, no retraining. Record validation/test prediction metrics and KL as diagnostics, not as a replacement for the S7 criterion.

S5: extract all subjects' posterior mean Z and log-variance with all observed trials, using the selected checkpoint and saved scalers. Preserve subject split and source hashes.

S6: run the existing Z diagnostics. It writes the PCA artifact needed by S7. Do not skip S6 even though the gate is based on Full Z; the current S7 script checks the source hash of s6_z_diagnostics/s12__pca.npz.

### S7 — the sole representation qualification gate

Use the existing Full-Z Ridge regression code, not a new regression. Predict all coordinates of **T from all coordinates of Z** (not Z from Z, not a one-to-one axis correlation, not Y prediction, not PCA-selected Z):

    T_hat_j = intercept_j + sum_l coefficient_jl * Z_l

Training standardization, validation ridge-alpha selection, TRAIN+VAL refit, TEST evaluation are the current S7 policy. Read:

    outputs/nn/<MODEL>/<condition>/repeat01/s7_regression/s7__linear_summary.json
    results[*].parameter
    results[*].test_r2

Cross-check with s7_regression/s12__diagnostics.json -> full_z_ridge.test_r2 and s12__full_z_ridge.csv. Require exactly k expected parameter names, all finite values, correct model ID, latent_dim, checkpoint and latent provenance, and:

    min_j TEST_R2(T_j, T_hat_j) >= fixed threshold in section 3

Do not use mean R2, squared Pearson correlation, selected PCs, selected Zs, MCC, leakage, a supervised rotation or a metric to decide this gate. A single parameter below threshold is failure even if every other parameter has R2 near one. Do not round before comparison.

Example (illustrative, not actual result): A1 with TEST R2=(.81,.63) fails because .63 < .65; A1 with (.73,.68) passes. A5 with (.90,.91,.85,.69) fails because .69 < .70.

### If S7 passes

Freeze **the first passing** beta, checkpoint and S5 Z as that toy's designated Stage A run. Record the entire configuration and hashes in the campaign registry. Stop immediately after S7; do not try another beta to improve R2, isotropy or prediction, do not pick the best of several already passing runs, do not run a rotation. Proceed to the next toy. The goal is a usable representation, not hyperparameter optimization.

### If S7 fails

For a valid completed run with a failed per-parameter threshold, halve beta:

    beta_n = beta_start / 2^n, n = 0,1,2,...

Do not repeat S1/S2. Run S3, S4, S5, S6, S7 with the new beta and exactly the same other arguments. Retain each failed run; the normal hashed training condition creates a separate folder. Lower beta reduces the penalty against representing weakly expressed parameters; it need not improve every result monotonically.

Proposed first-pass computational cap: n=0,...,7 (eight positive-beta attempts), with no beta=0 and no changes to architecture or latent dimension. If all eight fail, mark STAGE_A_UNRESOLVED, record the best observed minimum R2 for diagnosis only, move to the next toy, and report that further budget/design work is needed. This cap is an execution-budget decision, not a scientific cutoff; it can be revisited separately. Do not mislabel a nonconverged/NaN/crashed run as a valid threshold failure: investigate that configuration, preserve logs, and defer if it cannot be completed. Do not spend unlimited resources on one model.

The repeatedly consulted S7 TEST data are a development qualification set for this campaign. Subsequent rotation tests on the same datasets are not independent confirmation of the overall selection procedure. T is used only to gate Stage A and adjust beta, never to tune rotation losses or select rotation results. Any later claim of independent generalization must account for this selection.

## 5. Actual Windows CMD execution (repository root)

The commands below use the existing entry points; no new runner, model-specific NN implementation or shadow pipeline is required. Set M, K, B and E from the table before executing each toy. The two examples show the correct model-specific defaults explicitly. Execute manually or with a sequential controller that obeys the exact same gates; do not submit an unconditional batch of 20 S3 jobs.

~~~bat
cd /d D:\Projects\rotation\mod-rot-4
conda activate py11
git pull
~~~

First toy A1:

~~~bat
set M=A1
set K=2
set B=0.001
set E=500
python models/s1_generate.py --model %M% --subjects 8000 --data-seed 20261006 --design-seed 20261023
python models/s2_precheck.py --model %M% --precheck-seed 20261006
~~~

Only if S2 qualified=true, execute the following block. Every NN stage must receive identical arguments to locate the same immutable training condition.

~~~bat
set OPT=--model %M% --latent-dim %K% --beta %B% --lambda-sparse 0 --batch-size 128 --learning-rate 0.0005 --weight-decay 0 --context-min 0.25 --context-max 0.80 --max-epochs %E% --patience 50 --min-delta 0 --repeat 1 --train-seed 31 --split-seed 31 --device auto
python nn/s3_train.py %OPT%
python nn/s4_evaluate.py %OPT%
python nn/s5_extract_z.py %OPT%
python nn/s6_z_diagnostics.py %OPT%
python nn/s7_regression.py %OPT%
~~~

Stop if any command errors; do not execute downstream stages until the prerequisite is valid. Inspect the S7 JSON for this exact run. If A1 fails S7, set B=0.0005 and **rebuild OPT** by running the set OPT line again, then rerun only the five NN commands. Next beta values .00025, .000125, etc. If it passes, stop A1.

Next toy A1L:

~~~bat
set M=A1L
set K=2
set B=0.006
set E=5000
python models/s1_generate.py --model %M% --subjects 8000 --data-seed 20261006 --design-seed 20261023
python models/s2_precheck.py --model %M% --precheck-seed 20261006
~~~

If qualified, rebuild OPT with A1L's settings and run S3–S7. Its retry sequence begins .006, .003, .0015, .00075, etc. Continue with A2, A2L, and the remaining models using section 3. The exact condition directory can be calculated by the existing helper, rather than guessing a hash:

~~~bat
python -c "import sys; sys.path.insert(0,'nn/src'); from modrot4_nn.cli import parse_args; from modrot4_nn.pipeline import run_dir; print(run_dir(parse_args('locate',sys.argv[1:])))" %OPT%
~~~

S3 refuses to overwrite an existing checkpoint. For interruption/restart, verify the exact checkpoint, S3 summary, S1/S2 provenance and complete downstream output; resume only the missing/invalid A-specific stages. Do not rerun an already complete valid S3. Never delete a failed checkpoint to make the run disappear. If an incomplete S3 has no valid checkpoint, record the error and resolve that exact configuration before retrying.

## 6. Required campaign tracking and final report

Create a new isolated tracking directory outputs/a_series_stage_a/. The following are **requested reporting artifacts**, not new files generated by this documentation commit:

- plan.json: code commit, exact model order, initial beta table, thresholds, seed policy, retry cap and fixed hyperparameters.
- attempts.csv: one row for every S2/NN attempt, including scientific failures, technical errors and skipped stages. Include toy, variant, T/X dims, dataset path/hash, precheck path/hash, all MLE r, Fisher full-rank fraction, qualification, attempt index, beta, training condition and run path, checkpoint and latent hashes, S4 validation/test metrics, KL, S7 per-parameter TEST R2, minimum R2, threshold, status and error.
- selected_runs.json: one entry per passing toy ONLY. Include exact model ID, dataset and precheck hashes, beta, k, complete CLI settings, checkpoint path/hash, S5 latent path/hash, S7 summary path/hash, ordered parameter names, TEST R2 vector and minimum, and first passing attempt index. Preserve this as the future A-series primary registry. No rotation selection field.
- final_summary.csv and README.md: all 20 rows, including unqualified or unresolved models. Report one row per toy with S2 r vector/minimum, S2 status, initial beta, attempts count, selected beta or NA, selected full-Z TEST R2 vector/minimum or NA, exact run path or NA, final status and reason.

Status definitions: NOT_STARTED, S2_FAIL, S2_ERROR, TRAIN_ERROR, S7_ERROR, STAGE_A_UNRESOLVED, STAGE_A_PASS. Intermediate failures must remain in attempts.csv even when the final row passes. On restart, read the log and selected registry first; never retrain a frozen passing model. Use append-only attempt records or atomic updates with history; don't overwrite unrelated outputs. Keep large checkpoints/NPZs local under their existing paths, not in Git. A compact summary and selected registry may later be copied to a new documentation folder for versioned reporting.

Final report template:

| Toy | S2 min r | S2 passed? | beta start | attempts | beta selected | Full-Z TEST R2 (all T) | min R2 | gate | status |
|---|---:|---|---:|---:|---:|---|---:|---:|---|
| A1 | pending | pending | .001 | 0 | NA | NA | NA | .65 | NOT_STARTED |
| A1L | pending | pending | .006 | 0 | NA | NA | NA | .65 | NOT_STARTED |

Expand to all 20 rows. Do not count an S2 failure as an NP failure, or an NP failure as a rotation failure. A model is ready for subsequent Stage B only if the selected run exists and passes every declared gate.

## 7. Acceptance and scope boundary

This phase is complete when all 20 registered A toys have been visited in the declared order, each has either a frozen first-passing Stage A NP or a documented failure/defer reason, and the campaign summary and registry are complete. There is no requirement to manufacture 20 successes. All C/CR old runs, old outputs and metric labs are read-only/out of scope. Do not commence S8/S9 or evaluate any of the promising simplicity metrics in this task, even for the first passing A toy. Wait for a distinct subsequent research decision.

**Implementation status of this README:** protocol only; no full production S1/S2 or S3–S7 campaign has been launched by the documentation change.
