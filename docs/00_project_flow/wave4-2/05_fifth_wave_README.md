# Wave 4-2 / 05 — Functional structural simplicity

Implementation and complete runnable protocol: [Metric Lab 12](../../../metric_lab/12_functional_structure/README.md).

## Motivation

Lab 10's locked RW-GL algorithm transferred well within C/CR families, but Lab 11 recovered only 5/18 newly frozen A models (E02: 7/18). Do not alter the generators or thresholds. Test the original 12 plus the 18 frozen A models. A5/A5L are not yet part of this frozen panel; A4/A4L were removed upstream as unidentifiable.

## Scientific questions

1. Gap 1: can a fixed simple functional-structure criterion identify the original parameter axes in the exact generating function? Separate local sweep, practical global recovery and exact uniqueness.
2. Gap 2: can the same structure be inferred from the frozen decoder? Compare aligned Oracle and inferred curves, correlation and endpoint preference.
3. Gap 3: does a fixed truth-free objective recover parameter axes in actual blind optimisation? An inferred-only candidate is allowed; Oracle success is not a necessary filtering criterion.

## New structure families

Gradient energy and its stimulus/latent conditional decompositions, finite stimulus contrasts, simultaneous conditional moment diagonalisation, UU self and mixed curvature, UUU/UUX/UXX third-order derivative tensors, derivative-order profiles, relative self-curvature, fixed fusions and curvature-adaptive fusions. 671 newly registered entries (two are historical-formula controls), plus all 415 unchanged L03/L06 entries. The objective must be the same across all toys and must not consult the model name or T.

## Experiment order

- W5-00 freeze/check source manifests and synthetic validation.
- W5-01 analytic derivative moments and full 1086-entry Oracle screen on all 30 models.
- W5-02 frozen decoder moments and matched Gap 2 screen, raw and marginal-standardised Z.
- W5-03 select fixed candidate/frame pairs using separate Oracle, joint and inferred-only development lanes, plus family champions and historical controls.
- W5-04 Oracle and blind global numerical searches; hash blind results before recovery evaluation. Distinguish metric, inference and optimisation problems.
- W5-05 sensitivity: larger independent panels, seeds, MASK-COL, finite-panel norm clipping, Gaussian reference; fixed shortlist, new run IDs. No per-model tuning. This is robustness within a development panel, not independent-family confirmation.
- W5-06 independent confirmation only after a new fixed rule and new protocol are declared; not implemented or claimed in this lab.

## Commands

From repo root in py11:

    python metric_lab/12_functional_structure/test_structure.py
    python metric_lab/12_functional_structure/run_all.py --phase oracle --run-id W5pilot --jobs 3
    python metric_lab/12_functional_structure/run_all.py --phase all --run-id W5pilot --jobs 3
    python metric_lab/12_functional_structure/collect.py --run-id W5pilot

All new outputs are under outputs/metric_lab/12_functional_structure/. See the implementation README for sample sizes, masks, precise metric definitions, budget, sensitivity commands and limits. Nothing in Lab 01–11, the model source or the frozen NP checkpoints is modified.
