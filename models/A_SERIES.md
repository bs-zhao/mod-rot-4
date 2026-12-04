# A-series extension — T1–T11 migration

Source: [modlearn-rot-toy model catalog](https://github.com/bs-zhao/modlearn-rot-toy/blob/7c84d4d4202e4ec3d33c625149f2c68e4cbf66ef/catalog/README_TOY_MODELS.md) and [source functions](https://github.com/bs-zhao/modlearn-rot-toy/tree/7c84d4d4202e4ec3d33c625149f2c68e4cbf66ef/src/rottoy/toy_models). The old T functions are continuous mathematical surfaces, not behavioral datasets. The A series ports only their base eta (identity wrapper), using the established Mod-Rot-4 observation models.

| Base | Source | eta | T_dim | X_dim |
|---|---|---|---:|---:|
| A1 | T1 | a*x^b | 2 | 1 |
| A2 | T2 | a*x1+b*x2+c | 3 | 2 |
| A3 | T3 | a*x1+a*b*x2 | 2 | 2 |
| A4 | T4 | a*x1^b+c*d*x2^b | 4 | 2 |
| A5 | T5 | a*x1+b*x1^2+c*x2+d | 4 | 2 |
| A6 | T6 | a*x1+b*x2+c*x1*x2+d | 4 | 2 |
| A7 | T7 | a*exp(b*x) | 2 | 1 |
| A8 | T8 | a*x1^b+c*d*x2^b+c*x3 | 4 | 3 |
| A9 | T9 | b1+sqrt(3)*b2*(x1A-x1B)+(3sqrt(5)/2)*b3*(x1A^2-x1B^2)+sqrt(3)*b4*(x2A-x2B) | 4 | 4 |
| A10 | T10 | a*x1^b+a*c*x2^b+d | 4 | 2 |
| A11 | T11 | tau*(V(A)-V(B)) | 4 | 6 |

A11: X order (gainA, lossA, pA, gainB, lossB, pB), amounts normalized by 200 USD. V(g,l,p)=w(p,gamma)*(2g)^alpha-lambda*w(1-p,gamma)*(2l)^alpha; w(q,gamma)=sigmoid(gamma*logit(clip(q,1e-12,1-1e-12))). The saved T are unit coordinates (alpha_u,lambda_u,gamma_u,tau_u). Physical parameters are (.02+.979*alpha_u, .3+4.7*lambda_u, .02+.979*gamma_u, .5+3.5*tau_u). A9 and A11 are distribution/design extensions of related existing C2 and CR3 functional structures, not wholly novel functional families.

## Generation and qualification

- A1–A11: independent U(0,1) T coordinates and independent U(0,1) complete X rows for every subject/trial; 500 trials/person, 8000 subjects by default. No fixed Sobol grid. The source provides a unit-cube integration domain, not a population/data-generating distribution; iid uniform is an explicit new design choice. X samples at exact zero are moved to the smallest positive normal float to avoid undefined exponent derivatives.
- A1–A11: choice ~ Bernoulli(sigmoid(eta)); only a float64 endpoint roundoff safeguard for extreme logits. A1L–A11L: y=eta+Gaussian noise, identical T/X/eta for identical seeds, target R2=.8, separate deterministic noise stream. No extra square/exp/tanh/etc source wrappers, no arbitrary logit rescaling or intercept centering.
- S1 preserves the existing NPZ schemas and manifests; no old datasets, training runs or results overwritten. A-series data are independently stored by model name.
- S2 retains the common response, shape, Fisher rank and actual-subject MLE recovery checks. Every parameter must meet Pearson r>=.75 and at least 95% of assessed Fisher matrices must be full rank. A-series fits use bounded Bernoulli MLE or bounded Gaussian least squares with analytic parameter Jacobians. There are eight initializations for nonlinear models, one for linear models.
- A4/A4L are deliberate **structural non-identifiability negative controls**: only c*d enters eta. Their S2 explicitly fails the extra structural-identifiability check, and normal S3 training is not permitted. Do not count these two as positive-model rotation failures or bypass S2.
- The other ten families are candidates, not guaranteed qualified datasets. Unit-cube effects can be weak on the choice scale, especially A1/A3/A7, and correlated basis functions can impair finite-trial recovery. Run S2 first; retain failures. Any later change of priors/trial count/logit scaling should have a separate documented design and must not overwrite the source-faithful datasets.

## Run the existing pipeline (repository root, Windows cmd)

```bat
python models/s1_generate.py --model A1 --subjects 8000
python models/s2_precheck.py --model A1
python models/s1_generate.py --model A1L --subjects 8000
python models/s2_precheck.py --model A1L
```

For any qualified model (here A1 is an illustrative candidate, not a claim of qualification), use its true parameter count as latent-dim and one consistent run configuration in every command:

```bat
set M=A1
set K=2
set OPT=--model %M% --latent-dim %K% --beta 0.0005 --batch-size 128 --repeat 1
python nn/s3_train.py %OPT%
python nn/s4_evaluate.py %OPT%
python nn/s5_extract_z.py %OPT%
python nn/s6_z_diagnostics.py %OPT%
python nn/s7_regression.py %OPT%
python nn/s8_supervised_rotation.py %OPT%
python nn/s9_rotation_sweep.py %OPT%
python nn/s8_2_supervised_rotation.py %OPT%
python nn/s9_2_rotation_sweep.py %OPT%
```

The beta value is a starting setting only, not a selected optimum. S3 will reject any unqualified S2 dataset. S3–S9 code, neural architecture, X/Y scaling, training split and rotation routines are shared unchanged. No new A-series-specific NN architecture. Model/NN CLI selectors recognize all 34 IDs; the original registry constants used for historical 12-toy panels remain unchanged. The historical Lab 01–08 protocols are not enlarged automatically; a future independent A-series benchmark must explicitly select A models and freeze candidate metrics before evaluating T.

## Tests

```bat
python -m unittest discover -s models/tests -v
python -m unittest discover -s nn/tests -v
```

The A-series tests check registry agreement, paired data schemas and deterministic T/X/logit, gradient numerical consistency, noiseless response reconstruction, and rejection of A4/A4L. Full production S1/S2 qualification and full NP runs are not included in this code migration.
