# Metric Lab

Numbered, independent metric experiments. Each `NN/` experiment owns its code, tests, configuration, and outputs; no imports between experiments. Modules may **read** the existing `models/` and `nn/` products but must never overwrite S1–S9 assets.

- [01 — Mean-squared Hessian curvature energy (HE)](01_hessian_curvature_energy/README.md)
- [03 — Metric-vs-angle curves on saved S9/S9_2 rotations, analytic vs NN](03_s9_metric_curves/README.md)
- [07 — Wave 4-2 first wave: unified 12-toy benchmark, bridges, global analytic search](07_unified_benchmark/README.md) (imports the Lab 03 loaders / metric code and the Lab 06 metric library read-only, as the wave 4-2 specification asks: an explicit exception to the no-import rule above)
- [08 — Wave 4-2 second wave: blind recovery, practical oracle accuracy, conditional HE, improved inference](08_wave4_2_second_wave/README.md) (imports the validated Lab 07 numerical modules read-only, as the second-wave specification asks)
- [09 — Wave 4-2 third wave: B08 row-weight repair, same-frame fusion, gradient / contrast / reduced-axis structure, disjoint-context diagnostic, 3 × 3 finalists and algorithm lock](09_wave4_2_third_wave/README.md) (imports Lab 08 and Lab 07 read-only, as the third-wave specification asks)
- [10 — Wave 4-2 fourth wave: exact Q05 replay, 3 × 3 / fresh-seed / D-fidelity replication, controlled integration-measure diagnosis of CR4, O-true three gaps, saved-NP robustness, W4-Q05-v1 lock and CONF-A fresh data / NP confirmation](10_wave4_2_fourth_wave/README.md) (imports Lab 09 / 08 / 07 read-only)
- [11 — Locked W4-Q05-v1 rule on the 18 A-series models](11_a_series_w4/README.md): one pass, 5/18 recovered (calls the Lab 10 / 09 / 08 / 07 modules read-only)
- [12 — Wave 5 functional structural simplicity: 1079 derivative-moment metrics on all 30 models](12_functional_structure/README.md): analytic global search 30/30 for 12 candidates, blind best RW-GL 18/30; [results](12_functional_structure/README_RESULTS.md)

Generated results belong under `outputs/metric_lab/<number>/` (ignored by the repository's existing outputs policy).
