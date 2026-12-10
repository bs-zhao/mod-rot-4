# Metric Lab 12 — generalized functional structural simplicity (Wave 4-2 / Wave 5)

**Purpose.** After Lab 11, the W4-Q05 lock recovered only 5/18 new A toys (E02: 7/18). Do not rescue the benchmark by changing any generator, T range, trial count, observation mechanism, NP checkpoint, representation gate, or recovery threshold. Re-open the three gaps. A1/A7 (one X) and A3 (multilinear parameter interaction) motivate going beyond pure UX sparsity.

## Panel and fixed inputs

30 qualified, previously frozen models: C1/C2/C3/CR3/CR4/CR5 and their L variants; A1/A2/A3/A6/A7/A8/A9/A10/A11 and their L variants. A4/A4L were removed upstream as unidentifiable, and A5/A5L are not in the Lab 11 frozen 18-unit panel. They are NOT counted as successes or silently omitted from an attempted run. Add them only in a separately declared extension after their existing Stage A workflow qualifies them; do not modify any model for this lab.

Read the primary saved Lab 08 W2r1 blind_payload/eval_only and Lab 11 A18r1 payload/eval_only. Missing old payloads may be extracted to Lab 12 via the existing read-only adapters. Missing A payloads cause an error (use Lab 11's payload step with the existing selected runs; no retraining). Check input and checkpoint hashes, dimensionality and TEST split. Every new file lives in outputs/metric_lab/12_functional_structure/<run-id>/.

## 1. Mathematical objects and registry

Let g(v,x) be the known generating eta for the Oracle arm or the frozen decoder for the Inferred arm (B: logit difference, C: original response units). Let U=RV and fix the evaluation panel in V coordinates before applying R. We reuse the same physical evaluation points for every rotation.

For a derivative tensor with r latent indices and fixed stimulus index c, flatten latent indices into h_c in R^(k^r). Cache M_c=E[h_c h_c^T]. Under R, the transformed energy entries are diag(R^(tensor r) M_c (R^(tensor r))^T). This is an exact contraction of sampled derivative moments; no repeated decoder evaluations per candidate rotation. The total energy of a full block is invariant under orthogonal rotation.

| Block | Information |
|---|---|
| G | E[grad_V g grad_V g^T] |
| GM / GC | E_V[(E_X grad g)(E_X grad g)^T] / residual gradient covariance across X. GC equals half the moment of paired stimulus-contrast gradients under the common panel. |
| GX / GV | E_X[(E_V grad g)(E_V grad g)^T] / residual gradient covariance across V |
| JX / JXC | Separate raw and centered gradient second moments for each observed X row, across V |
| JZ / JZC | Separate raw and centered gradient second moments for each latent point, across X |
| UX / UU | Mixed derivatives and pure latent Hessian |
| UU_IN | Historical UU support aligned with UX under MASK-ALL, all X under MASK-COL |
| UUU / UUX / UXX | Third derivatives with 3, 2 and 1 latent indices respectively |

The first two gradient decompositions obey G=GM+GC=GX+GV. These need only observed X rows, including all 500 fixed-bank trials; they do not depend on differentiating a stimulus outside its support.

### 671 newly registered entries (including 2 historical-formula controls)

The count is registry entries, not 671 unrelated theories. There are also **415 unchanged L03/L06 entries = 1086 total** in an order-3 run. Order-2 runs keep all IDs but mark missing higher-order blocks undefined.

- 110 pooled measures: ten derivative blocks x eleven scalar sparsity recipes (rational Soft-L0 c=.003/.01/.03/.1/.3; fractional q=.1/.25/.5; Hoyer complement, entropy, tail).
- 132 row/column measures of UX/UXX: equal, square-root and energy weighting.
- 48 targeted UU/UUX/UUU measures: self-curvature, mixed-index, and third-order two/all-distinct index support. Use the WHOLE tensor energy as denominator, not only the target subset. This preserves the distinction between absent and weakly nonzero self-curvature.
- 99 tensor-axis row measures: UU, UUX, UUU first-axis interaction signatures.
- 36 derivative-order profile measures: normalised gradient/self-second/self-third directional energies, grouped by latent axis or derivative order.
- 6 relative self-curvature measures: H_ii energy / (H_ii energy + gradient_i energy + delta * invariant total first/second energy).
- 8 simultaneous diagonalisation measures: conditional second moments JX/JXC/JZ/JZC, equal or Frobenius-weighted aggregation of squared off-diagonals divided by total squared matrix norm.
- 5 single gradient-covariance off-diagonal measures: G/GM/GC/GX/GV.
- 2 controls: B08 c=.03 and .75 B08+.25 B01 (RW-GL formula, not a byte-identical historical integration replay).
- 198 fixed pairwise fusions of 12 prespecified base components, weights .25/.5/.75; 9 fixed multi-component fusions.
- 18 curvature-adaptive fusions: UX row/global/column sparsity combined with UU self/mixed support, using invariant w=E_UU/(E_UU+s E_G), s=.1/1/10. L=(L_UX+w L_UU)/(1+w). The weight is determined without T, and stays invariant across R. This suppresses the effect of normalising near-zero UU in approximately linear learned surfaces.

Legacy registry: use Lab 07's 153 L03 and 262 L06 entries unchanged, including Fz.A+B+C and SL0.UXUU. Haar-null fusion calibration is the same historical 200 rotations (median, SD). All losses minimised; invalid/flat objectives cannot count as success. A zero new block contributes zero; alone it is a flat loss. Historical zero-block rules remain historical.

### Why these candidates are worth investigating

- A3: f=a*x1+a*b*x2 has pure latent Hessian diagonal zero, off-diagonal nonzero. The UU self-energy share is sin^2(2 theta) under the two-axis rotation. Penalising off-diagonals alone would prefer the wrong basis.
- A1/A7: two parameters act on the same stimulus. Row-normalised UX is constant for one-column UX. Test directional linearity, third-order structure, gradient variation and conditional moment diagonalisation instead.
- A10: a pure additive intercept has nonzero gradient but zero Hessian; GM can represent this direction and GC removes its stimulus-constant contribution.
- CR3/CR5: stimulus contrasts preserve fixed-bank endpoints that cannot enter ordinary two-sided UX differentiation. The new primary measure uses pure latent gradients/derivatives on the complete bank.
- None of these properties is assumed universally correct. Each objective can fail on any toy. No per-toy metric selection is allowed in a universal-method claim.

## 2. Measures, masks and numerical rules

Primary pilot: Cartesian product of 64 observed TRAIN latent points x 32 observed complete TRAIN X rows; full 500-row bank when fixed. Sample the same TRAIN subject IDs for Oracle T and inferred Z, same X panel. Oracle coordinates = T standardised with TRAIN mean/SD; learned s9=raw Z and s9_2=all-subject marginal standardisation, not whitening. Use the same raw inferred cache for both via chain rule. Evaluate all blocks in float64 using torch.func AD. Validate every Torch Oracle port against the registered get_spec(model).logit on actual rows, including current A11 ranges and A-series input/response transforms. Oracle and inferred eta are separate arms.

Fixed bank: UX/UUX/UXX derivatives only on the common physical interior (MASK-ALL); pure latent derivatives and gradient contrasts on full bank. Optional order-2 MASK-COL computes partial derivative in each legal X direction separately (UU_IN over full bank). It does not evaluate invalid derivatives and then replace them with zero.

Other separately named run IDs may use fitted TRAIN diagonal Gaussian Z (--law gaussian), new integration draws and more points, or norm clipping (--clip-quantile .99/.95). The latter caps each whole sampled derivative block's squared Frobenius norm at its pre-rotation quantile; it changes the finite-panel estimand, does not alter model/data, and is invariant to orthogonal rotations within the raw base frame. Gradient decomposition is left unclipped. For s9_2, clipping is done before the base-to-std chain rule (labelled sensitivity, not invariant to rescaling). Do not tune a clipping level per model. The cache records point coverage, all block traces and top-1%-sample energy shares. For power-law toys, finite-panel energies are not claims of convergence of unbounded continuous-domain expectations.

## 3. Experimental stages and decision rules

1. **prepare:** frozen source manifest; no regeneration/training.
2. **oracle-cache / oracle-screen / oracle-rank (Gap 1 local):** derivative moments; all 1086 IDs; every subset of >=2 latent axes, 0/15/.../90 degree Givens sweep, plus 128 Haar probes. Save entire curves, perfect/marginal/flat/valid and fraction of Haar probes below identity. Strict ties: all tied minima must lie in the permitted angle set, flat curves fail. A local pass is not proof of global optimality.
3. **infer-cache (blind) / screen (evaluation only, Gap 2):** exact same registry, corresponding rotations Q R*, both frames. Save Oracle/inferred curve correlations and both pass flags. The two functions are in distinct aligned latent coordinate systems; equal curves are not assumed.
4. **shortlist:** three lanes (Oracle, joint, inferred-only), default top 12 per lane across ALL 30 models at a fixed frame, plus family champions and historical controls. Do not require Oracle success as a necessary condition for later blind recovery. Keep invalid cases and denominators. This is development selection using reference information; the shortlist contains fixed metric/frame IDs for every toy, not a per-toy lookup.
5. **oracle-search:** real numerical search over O(k) on Oracle moments. k=2 dense 0..90 scan plus bracket refinement; higher dimensions Haar/Givens (pilot P=128/3 starts/refinements for k2/3/4, 512/5 for k6; S0/S1 historical budgets with k2 added). Save all finalists and evaluate practical recovery and distance to signed permutations. These are numerical searches, not proofs of exact global uniqueness.
6. **blind:** same candidate IDs and numerical search on inferred moments, no T/f/R* or Oracle curves in the optimiser. The runtime audit hook forbids opening truth-bearing output paths. Record flat/undefined rather than silently accepting identity; the frozen candidate list is allowed because this is development. Do not choose a winning metric using T during numerical search.
7. **lock / evaluate / report (Gap 3):** hash all expected blind files and their caches; ensure identical candidate registry and complete job coverage; then read TEST T and R*. Store signed UT correlations and R matrices; Hungarian MCC, minimum matched correlation, max/mean leakage, supervised gap, loss difference, relative distance. Existing criterion MCC >= supervised-.05 and leak < .2 for linear-in-T / .3 for nonlinear families; report both common thresholds. Oracle practical evaluation ideal MCC >= .95, leak < .2, transferred recovery must pass the same Lab 05 criterion. Failed searches with lower loss than R* are objective/estimand evidence, not proof of global optimiser convergence.
8. **robustness:** run selected fixed candidates with fresh integration and search seeds, larger panels and historical S0/S1 budgets under a NEW run ID. Use the same frozen checkpoints. Report all-run coverage, not the best seed. A winner after selection on this panel is DEVELOPMENT, not independent confirmation on a new family. No algorithm is declared universal from the pilot alone.

## 4. Run (repository root, py11)

First run the synthetic unit tests (no production arrays needed):

    python metric_lab/12_functional_structure/test_structure.py

Recommended first experiment, Oracle only:

    python metric_lab/12_functional_structure/run_all.py --phase oracle --run-id W5pilot --jobs 3

Inspect outputs/metric_lab/12_functional_structure/W5pilot/results/oracle_rank.csv, then complete the pilot:

    python metric_lab/12_functional_structure/run_all.py --phase all --run-id W5pilot --jobs 3

The launcher reuses compatible cached arrays; CPU screening and orthogonal search are parallelised by toy. If using a GPU, set --device cuda --chunk 16; the launcher serialises GPU cache stages. If memory/time is constrained, use --jobs 1 and/or a smaller panel with a NEW run-id. Full-bank third-order AD and thousands of objective searches may be expensive. Stage logs are in the run's logs/. To isolate failures, use run.py with the same options and --model A3 A3L; a partial panel shortlist is never the 30-toy result.

Historical MASK-COL sensitivity (order 2 only, includes all non-third-order recipes; missing third-order IDs remain invalid):

    python metric_lab/12_functional_structure/run_all.py --phase all --run-id W5col --order 2 --bank-mask col --jobs 3

Robust norm sensitivity (different estimand):

    python metric_lab/12_functional_structure/run_all.py --phase screen --run-id W5robust --clip-quantile .99 --jobs 3

Larger confirmation-of-development sweep with the pilot's fixed shortlist (expensive, no re-screening):

    python metric_lab/12_functional_structure/run_all.py --phase validate --run-id W5large --shortlist-from W5pilot --n-latent 256 --n-x 64 --seeds 31 73 101 --search-seeds 31 73 101 --budget S0 --jobs 3

For the larger sweep it is more economical to pass a few explicitly selected fixed --metric IDs instead of the entire shortlist. Use a single selection across all toys and report that the selection uses pilot truth-referenced evaluation. Do not run --phase validate with different settings into W5pilot.

Each stage also has a direct command, e.g.:

    python metric_lab/12_functional_structure/run.py oracle-cache --run-id W5pilot --model A1 A3 A7
    python metric_lab/12_functional_structure/run.py oracle-screen --run-id W5pilot --model A1 A3 A7

After evaluation, generate the top-three distinct-metric UT heatmaps for every toy and a compact result archive to share:

    python metric_lab/12_functional_structure/collect.py --run-id W5pilot

The archive is outputs/metric_lab/12_functional_structure/W5pilot_key.zip. Add --include-curves if complete scan losses are needed. Top-three heatmaps are explicitly post-hoc per-toy diagnostics, not a universal deployment rule.

## 5. Output and limits

- manifest/*.json; cache/O|I/<toy>/i<seed>.npz (derivative moment arrays, sample/coverage/tail diagnostics, hashes)
- oracle_screen/<toy>/*.csv/.npz; screen/<toy>/*.csv/.npz
- results/oracle_rank.csv, screen_rank.csv; shortlist.json
- oracle_search/ and blind/ per toy/seed/budget (selected matrices, all finalists, diagnostics)
- results/blind_lock.json, blind_recovery.csv, oracle_recovery.csv, coverage.csv, toy_coverage.csv, oracle_coverage.csv, found_rotations.npz, recovery_correlations.npz.

No RBF surrogate refit, fourth+ derivatives, fresh model generation, or independent NP-training confirmation implemented in this wave. The primary panel uses only logit/continuous response (not probability); the integration measure is not a replay of paired Q01 or the W4 Q05 lock. Finite panel and small pilot search budgets limit conclusions. Use order-2 MASK-COL for the older Fz sensitivity. The provided test script must be run in the actual repository environment before the full experiment; production arrays/checkpoints were not available during authoring. No previous lab or model source is edited.
