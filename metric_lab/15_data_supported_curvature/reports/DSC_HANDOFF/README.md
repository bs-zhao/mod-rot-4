# DSC wave verification and failure review

| Run | Jobs | Best fixed TRAIN | Best fixed VAL-D |
|---|---:|---|---|
| DSC00 | 12/12 | — | — |
| DSCA01 | 60/60 | `raw__square__interaction` 6/30 | `gmm__square__lq` 5/30 |
| DSCA02 | 60/60 | `compact__cross__ajd` 7/30 | `compact__cross__ajd` 7/30 |
| DSCB01 | 60/60 | — | — |
| DSCC01 | 30/30 | `FD_1__ajd` 5/30 | `FD_1__ajd` 4/30 |
| DSCD01 | 30/30 | `P1_J2__ajd` 0/30 | `P1_J2__ajd` 0/30 |
| DSCE01 | 30/30 | `tangent_0.0001__ajd` 5/30 | `tangent_0.0001__ajd` 5/30 |
| DSCF01 | 30/30 | `worst_regret__ajd` 7/30 | `worst_regret__ajd` 7/30 |
| DSCA03 | 30/30 | `H__sl0` 4/30 | `H_cross__ajd` 6/30 |
| DSCC02 | 30/30 | `AD__UX` 7/30 | `AD__UX` 6/30 |
| DSCF02 | 30/30 | `latent_only__kurtosis` 10/30 | `latent_only__kurtosis` 10/30 |

Best configurations in this table are post-lock comparisons on the development panel.
VAL-D reranking uses different subjects conditional on the same frozen all-context Z.
Missing and infeasible models stay in the denominator of 30.

The hard-model table lists the actual MCC and leakage gate failures.
Riesz rows from DSCA01 and DSCA02 are preserved in the immutable archives with an invalidity correction here. The correlated-stimulus exactness test exposed a transpose of the stimulus and latent-test axes on the moment-balancing right-hand side. DSCA03 uses the corrected ordering.
Subject bootstrap intervals are conditional on the nuisance fit.
Fidelity overlap reuses the frozen panel and does not count toward T1.
