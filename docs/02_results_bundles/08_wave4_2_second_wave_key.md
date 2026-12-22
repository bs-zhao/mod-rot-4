> 结果包 README 副本。原位置（本地，不在 git 中）：`outputs/metric_lab/08_wave4_2_second_wave_key/README.md`；压缩包：`outputs/metric_lab/08_wave4_2_second_wave_key.zip`（如有）。文中相对链接指向结果包内部。

# Wave 4-2 second wave (W2r1): key results bundle

Curated copy of `outputs/metric_lab/08_wave4_2_second_wave/W2r1` (3.3 GB) plus the lab's summary tables, at about 140 MB.
Code: `metric_lab/08_wave4_2_second_wave/` (commit 5c00e1e). Findings: `LAB_README.md`.

## Contents
| Path | What it is |
|---|---|
| `results/` | All summary tables (`report_tables.md`, `blind_*.csv`, `oracle_*.csv`, `conditional_*`, `inference_*`, `next_wave_candidates.csv`, validation/manifest) and `results/figures/` |
| `configs/` | Frozen candidate list and search budgets |
| `W2r1/blind/` | W2-01 blind search job files: every selected R, its finalists and the search traces (BS-A..BS-E, BS-SL) |
| `W2r1/oracle_diagnostics/` | W2-02 replay, finalist Q, fine sweeps, local escape, per target |
| `W2r1/conditional/` | W2-03 conditional-HE pilot (seed 31) per toy |
| `W2r1/inference/` | W2-04 IF-A/IF-B/IF-C outputs and the RBF-block D1 estimator fits used by X02 |
| `W2r1/moment_cache/` | Frozen K/J moment caches (TRAIN/VALIDATION/TEST, Q01/Q02/Q05, independent D, RBF D1) |
| `W2r1/eval_only/` | Evaluation-only data (T, test split, supervised references). Contains truth: never feed it into blind code |
| `W2r1/logs/` | Run logs for every job and the analysis |

## Not included
`W2r1/blind_payload/` (3.2 GB, 17 files of about 130 to 155 MB) holds the blind input matrices (Z, X, decoder samples). It is derived data. Regenerate it with:

    cd metric_lab/08_wave4_2_second_wave
    for t in C1 C2 C3 CR3 CR4 CR5 C1L C2L C3L CR3L CR4L CR5L "C1#r2" "C2#r2" "C3#r2" "CR3#b5e-5" "CR4#r2"; do python prepare.py --toy "$t"; done

The bundle drops nothing else.
