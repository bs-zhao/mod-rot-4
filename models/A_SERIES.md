# A-series extension — identifiable source models

Source: [modlearn-rot-toy model catalog](https://github.com/bs-zhao/modlearn-rot-toy/blob/7c84d4d4202e4ec3d33c625149f2c68e4cbf66ef/catalog/README_TOY_MODELS.md) and [source functions](https://github.com/bs-zhao/modlearn-rot-toy/tree/7c84d4d4202e4ec3d33c625149f2c68e4cbf66ef/src/rottoy/toy_models). The old T functions are continuous mathematical surfaces, not behavioral datasets. The A series ports only their base eta (identity wrapper), using the established Mod-Rot-4 observation models.

| Base | Source | eta | T_dim | X_dim |
|---|---|---|---:|---:|
| A1 | T1 | a*x^b | 2 | 1 |
| A2 | T2 | a*x1+b*x2+c | 3 | 2 |
| A3 | T3 | a*x1+a*b*x2 | 2 | 2 |
| A5 | T5 | a*x1+b*x1^2+c*x2+d | 4 | 2 |
| A6 | T6 | a*x1+b*x2+c*x1*x2+d | 4 | 2 |
| A7 | T7 | a*exp(b*x) | 2 | 1 |
| A8 | T8 | a*x1^b+c*d*x2^b+c*x3 | 4 | 3 |
| A9 | T9 | b1+sqrt(3)*b2*(x1A-x1B)+(3sqrt(5)/2)*b3*(x1A^2-x1B^2)+sqrt(3)*b4*(x2A-x2B) | 4 | 4 |
| A10 | T10 | a*x1^b+a*c*x2^b+d | 4 | 2 |
| A11 | T11 | tau*(V(A)-V(B)) | 4 | 6 |

A11: X order (gainA, lossA, pA, gainB, lossB, pB), amounts normalized by 200 USD. V(g,l,p)=w(p,gamma)*(2g)^alpha-lambda*w(1-p,gamma)*(2l)^alpha; w(q,gamma)=sigmoid(gamma*logit(clip(q,1e-12,1-1e-12))). The saved T are unit coordinates (alpha_u,lambda_u,gamma_u,tau_u). Physical parameters are (.02+.979*alpha_u, .3+4.7*lambda_u, .02+.979*gamma_u, .5+3.5*tau_u); A11 and A11L use the R1 ranges (see the A11 departure below). A9 and A11 are distribution/design extensions of related existing C2 and CR3 functional structures, not wholly novel functional families.

## Generation and qualification

- Registered A-series base IDs (excluding A4): independent U(0,1) T coordinates and independent U(0,1) complete X rows for every subject/trial; 500 trials/person, 8000 subjects by default. No fixed Sobol grid. The source provides a unit-cube integration domain, not a population/data-generating distribution; iid uniform is an explicit new design choice. X samples at exact zero are moved to the smallest positive normal float to avoid undefined exponent derivatives.
- Registered A-series base IDs (excluding A4): choice ~ Bernoulli(sigmoid(eta)); only a float64 endpoint roundoff safeguard for extreme logits. Corresponding L variants: y=eta+Gaussian noise, identical T/X/eta for identical seeds, target R2=.8, separate deterministic noise stream. No extra square/exp/tanh/etc source wrappers, no arbitrary logit rescaling or intercept centering.
- S1 preserves the existing NPZ schemas and manifests; no old datasets, training runs or results overwritten. A-series data are independently stored by model name.
- S2 retains the common response, shape, Fisher rank and actual-subject MLE recovery checks. Every parameter must meet Pearson r>=.75 and at least 95% of assessed Fisher matrices must be full rank. A-series fits use bounded Bernoulli MLE or bounded Gaussian least squares with analytic parameter Jacobians. There are eight initializations for nonlinear models, one for linear models.
- A4/A4L have been removed from the supported registry, formula implementation and workflow because only c*d is identifiable. Their numbers are reserved; subsequent IDs retain their source T numbers. No negative-control runs are requested.
- The ten retained families are candidates, not guaranteed qualified datasets. Unit-cube effects can be weak on the choice scale, especially A1/A3/A7, and correlated basis functions can impair finite-trial recovery. Run S2 first; retain failures. Any later change of priors/trial count/logit scaling should have a separate documented design and must not overwrite the source-faithful datasets.

## Declared departure: choice A1 logit (2026-12-04)

- The source-faithful choice A1 (`eta = a*x^b`, in [0,1]) failed S2: MLE r = 0.859 (a), 0.493 (b), threshold 0.75; Fisher full-rank 100%. Within thirds of true a, r(b) = 0.14 / 0.52 / 0.72, and 50 of 100 b estimates sat on a bound.
- Decided redesign, **choice A1 only**: `eta = 8*(a*x^b - 0.3)`. T, X, seeds, 500 trials, 8000 subjects and the S2 criteria are unchanged. Implemented as `LOGIT_AFFINE` in `a_series.py` and recorded in the S1 manifest as `logit_transform`.
- Redesigned S2 (2026-12-04): r = 0.991 (a), 0.936 (b), Fisher full-rank 100%, choice rate 0.527: passed. The 100-subject sample is favourable for b: on 2000 subjects of the same dataset r(b) = 0.827 (a: 0.991).
- A1L keeps the source eta, so the A1/A1L pair shares T and X, and their logits are related by this affine map rather than being identical.
- The failed source-faithful data and report are kept locally under `outputs/a_series_stage_a/archive/A1_source_faithful/`.
- All other A models keep their source eta.

## Declared departure: choice A2 logit (2026-12-04)

- The source-faithful choice A2 (`eta = a*x1+b*x2+c`, in [0,3]) failed S2: MLE r = 0.586 (a), 0.637 (b), 0.735 (c); Fisher full-rank 100%, choice rate 0.724.
- Decided redesign, **choice A2 only**: `eta = 3*(a*x1+b*x2+c-1)`, in [-3,6]. Everything else is unchanged; A2L keeps the source eta.
- Redesigned S2: r = 0.904 (a), 0.934 (b), 0.957 (c), Fisher full-rank 100%, choice rate 0.498: passed.
- Failed data and report: `outputs/a_series_stage_a/archive/A2_source_faithful/` (local).

## Declared departure: choice A3 logit (2026-12-04)

- The source-faithful choice A3 (`eta = a*x1+a*b*x2`, in [0,2]) failed S2: MLE r = 0.834 (a), 0.513 (b); choice rate 0.590.
- Decided redesign, **choice A3 only**: `eta = 12*(a*x1+a*b*x2-0.2)`, in [-2.4,21.6]. Everything else is unchanged; A3L keeps the source eta. The large scale buys margin on b for the later Z regression; many trials are near-deterministic.
- Redesigned S2: r = 0.981 (a), 0.874 (b), Fisher full-rank 100%, choice rate 0.657: passed.
- Failed data and report: `outputs/a_series_stage_a/archive/A3_source_faithful/` (local).

## Declared departure: A6 and A6L use centred inputs (2026-12-04)

- The source-faithful choice A6 (`eta = a*x1+b*x2+c*x1*x2+d`, x in [0,1]) failed S2: MLE r = 0.596 (a), 0.610 (b), 0.291 (c), 0.797 (d). On [0,1], x1*x2 is 6/7 linearly explained by x1 and x2.
- Decided redesign, **both variants**: the formula takes `z = 2x-1`. A6: `eta = 3*(a*z1+b*z2+c*z1*z2+d-0.5)`. A6L: `eta = a*z1+b*z2+c*z1*z2+d`. This changes the meaning of a, b, d relative to the source; the pair's logits stay affinely related.
- The saved X is still the raw (0,1) design (`input_transform` in the S1 manifest). Any analytic use of the truth must call `get_spec(model).logit`, not the source formula on saved X.
- Redesigned choice S2: r = 0.969, 0.968, 0.910, 0.989; choice rate 0.488: passed.
- Failed choice data and report: `outputs/a_series_stage_a/archive/A6_source_faithful/` (local).

## Declared departure: A7 and A7L use centred inputs (2026-12-04)

- The source-faithful choice A7 (`eta = a*exp(b*x)`, in [0,e]) failed S2: MLE r = 0.934 (a), 0.526 (b). Scaling and shifting alone peaked near a population r(b) of 0.77.
- Decided redesign, **both variants**, with `z = 2x-1`: A7: `eta = 6*(a*exp(b*z)-0.5)`; A7L: `eta = a*exp(b*z)`. `a` now means the value at x=0.5 rather than at x=0.
- The saved X is the raw (0,1) design; use `get_spec(model).logit` for the truth.
- Redesigned choice S2: r = 0.996 (a), 0.926 (b); choice rate 0.495: passed.
- Failed choice data and report: `outputs/a_series_stage_a/archive/A7_source_faithful/` (local).

## Declared departure: A8 and A8L (2026-12-04)

- The source-faithful choice A8 (`eta = a*x1^b+c*d*x2^b+c*x3`, in [0,3]) failed S2: MLE r = 0.733 (a), 0.318 (b), 0.804 (c), 0.437 (d). `d` enters only through `c*d`, so it is invisible when `c` is near 0. A8L was not run with the source formula.
- Decided redesign, **both variants**: `eta = a*x1^b + 3*c*d*x2^b + c*(2*x3-1)`, with `c ~ U(0.25,1)` (a, b, d stay U(0,1)). A8: `logit = 4*(eta-1)`; A8L keeps `eta`. x1 and x2 are not centred because they are power bases.
- This is a T8-inspired variant, not a port: the x2 weight, the x3 centring and the prior of `c` all differ from the source. MLE bounds remain [0,1] for every parameter.
- In-memory comparison before the choice (same streams): scaling/shifting alone left r(d) near 0.59; without restricting `c`, no 500-trial design tried cleared r(d) >= 0.75 on the 100 precheck subjects with margin.
- The saved X is the raw (0,1) design; use `get_spec(model).logit` for the truth.
- Redesigned S2 (a, b, c, d): A8 r = 0.874, 0.867, 0.951, 0.896 (choice rate 0.462); A8L r = 0.903, 0.961, 0.994, 0.951: both passed.
- Failed choice data and report: `outputs/a_series_stage_a/archive/A8_source_faithful/` (local).

## Declared departure: A9 and A9L use centred inputs (2026-12-04)

- The source-faithful choice A9 failed S2: MLE r = 0.934 (b1), 0.449 (b2), 0.791 (b3), 0.900 (b4); choice rate 0.596. On [0,1] the b2 and b3 columns (`x1A-x1B` and `x1A^2-x1B^2`) correlate 0.968. Source A9L passed S2 (r(b2) = 0.862).
- Decided redesign, **both variants**: the formula takes `z = 2x-1`, with no shift or scaling, so the two columns are uncorrelated and A9/A9L keep identical logits.
- The saved X is the raw (0,1) design; use `get_spec(model).logit` for the truth.
- The failed choice data and the superseded A9L data and reports: `outputs/a_series_stage_a/archive/A9_source_faithful/` and `A9L_source_faithful/` (local).

## Declared departure: A10 and A10L use wider T ranges (2026-12-04, revised 2026-12-06)

- Source-faithful S2 failed in both variants. A10: MLE r = 0.566 (a), 0.301 (b), 0.072 (c), 0.478 (d), choice rate 0.725 equal to the true-T accuracy (eta never negative). A10L: r = 0.849, 0.778, 0.800, 0.695 (d). `c` enters only through `a*c`, and when `b` is near 0 only `a+a*c+d` is identified.
- First redesign (2026-12-04, "P1"): formula takes `2x`, `a ~ U(1,6)`, `b ~ U(0.25,2)`, `c ~ U(0,1)`, `d ~ U(-9,-2)`. It passed S2 but every S7 attempt (3 per variant) failed with only 3 of the 4 Z dimensions active (min TEST R2 0.555-0.563 against gate 0.65). Cause: the 4th linear PCA direction of the logit curves explains only 0.36% of the between-subject variance (A8L, the weakest passed model, 1.5%).
- Decided redesign ("W4", 2026-12-06), **both variants**, formula `a*x1^b+a*c*x2^b+d` unchanged, no logit affine, X is the raw (0,1) design: `a ~ U(1,5)`, `b ~ U(0.5,5.5)`, `c ~ U(0,2)`, `d ~ U(-3.3,-0.3)` (d centred on minus the mean of the two terms, width 3). In memory: 4th direction 1.50%, Bayes posterior-mean R2 (a,b,c,d) .881/.807/.833/.858, MLE r .954/.857/.935/.948.
- MLE bounds equal the sampling ranges (as in the source design, where both were [0,1]).
- Use `get_spec(model).logit` for the truth.
- Superseded data and reports: `outputs/a_series_stage_a/archive/A10_source_faithful/` and `A10L_source_faithful/` (source formula), `A10_x2_range/` and `A10L_x2_range/` (P1, including its training runs) (local).

## Declared departure: A11 and A11L use R1 ranges (2026-12-06, revised 2026-12-09)

- Source-faithful S2 failed for the choice A11 only: MLE r = 0.897, 0.804, 0.908 and 0.703 for `tau_u` (< 0.75). With tau in [0.5, 4] many choices are nearly random and the logit scale is weakly identified from Bernoulli data. A11L (S2 r = 0.946, 0.884, 0.963, 0.795) passed.
- First redesign (2026-12-06, A11 only): physical `tau = 1+5*tau_u`. It passed S2 (r .946/.870/.954/.839) but all S7 attempts failed: A11 at beta .0005/.00025/.000125 gave min TEST R2 .372/.588/.547 (4 Z dims from the 2nd attempt on, tau the weakest); the unchanged A11L at .003/.0015/.00075 gave .387/.397/.391 with only 2 of 4 Z dims active (validation R2 .783 against the 0.8 noise ceiling). Cause: the logit curves are nearly 2-dimensional (linear PCA shares 76%, 19%, 1.9%, 1.0%).
- Decided redesign ("R1", 2026-12-09), **both variants** with identical logits, formula `tau*(V(A)-V(B))` unchanged, X unchanged: physical `alpha = 0.02+1.98*alpha_u` (range [0.02, 2]), `lambda = 0.3+1.7*lambda_u` ([0.3, 2]), `gamma = 0.02+2.98*gamma_u` ([0.02, 3]), `tau = 1+5*tau_u` ([1, 6]). Saved T stay unit coordinates.
- In memory before the change: 3rd/4th linear PCA shares 4.0% / 2.0% (A8L, the weakest passed model, 1.5%). A11 S2-100 MLE r .974/.864/.966/.851, Bayes posterior-mean R2 .916/.847/.911/.858; A11L r .978/.897/.969/.835, Bayes .968/.891/.952/.941.
- Use `get_spec(model).logit` for the truth. Superseded data and training runs: `outputs/a_series_stage_a/archive/` `A11_source_faithful/` (source A11, S2 failure), `A11_tau16/` (A11 with tau [1,6] only, incl. its 3 S7 attempts) and `A11L_source_faithful/` (unchanged A11L, incl. its 3 S7 attempts) (local).

## Current execution protocol

Follow [A-series Stage A execution README](../docs/00_project_flow/05_A_series_stage_a_README.md). The current task stops after S7 for each qualified model and freezes the first passing checkpoint. Do not run S8/S9 or historical C/CR jobs in this phase. The two CLI registries support 32 total IDs (12 old + 20 new); the original primary panel remains frozen.

## Tests

```bat
python -m unittest discover -s models/tests -v
python -m unittest discover -s nn/tests -v
```

The A-series tests check registry agreement, paired data schemas and deterministic T/X/logit, gradient numerical consistency, noiseless response reconstruction, and removal of A4/A4L from the supported registries. Full production S1/S2 qualification and full NP runs are not included in this code migration.
