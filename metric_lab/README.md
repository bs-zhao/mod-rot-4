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

- [13 — Sobol / finite-difference rotation metrics on the frozen decoder (Wave 6)](13_sobol_rotation/README_RESULTS.md)
- [14 — Direct matrix rotation without any decoder: **the final method**](14_direct_matrix_rotation/README_RESULTS.md)
- [15 — Why the latent Z is bent, and how that breaks blind recovery](15_z_bending/README_RESULTS.md)
- [15 (DSC) — Data-supported curvature estimates](15_data_supported_curvature/README_RESULTS.md)
- [16 — Orthogonal feasibility and identifiability diagnostics](16_orthogonal_recovery/README_RESULTS.md)
- [17 — Coordinate-metric corrections of the decoder metrics](17_coordinate_invariant/README_RESULTS.md)
- [18-P — Hessian energy on actually observed subject–trial pairs](18_paired_observation_hessian/README_RESULTS.md)

The overall conclusion is in the [final summary](../docs/03_final_summary/README.md).

Generated results belong under `outputs/metric_lab/<number>/` (ignored by the repository's existing outputs policy).
