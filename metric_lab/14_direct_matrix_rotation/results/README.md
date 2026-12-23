# Lab 14 完整成绩表

每个波次一个压缩 CSV：`<波次>_blind_recovery.csv.gz`，每行是一个模型 × 一个固定配置（`frame`、`spec`、`metric`）的盲恢复成绩。`_s73`、`_s101` 是换搜索种子的重跑，没有后缀的是种子 31。

主要列：`MCC`（平均对应相关）、`MCC_min`（最低对应相关）、`leak_max`（最大非对应相关）、`supervised_MCC`（监督上限）、`passed`（严格标准）。各波次的汇总与解释在 [reports/](../reports) 和 [README_RESULTS.md](../README_RESULTS.md)；7 次换被试的成绩在 `reports/DMR01/blind_recovery_all_runs.csv`。

读取：`pandas.read_csv("DMG03_blind_recovery.csv.gz")`。
