# Lab 15 复现与交接

本机冻结源目录为 `D:/Projects/rotation/mod-rot-4/outputs`。所有命令从 Lab 15 独立工作树的根目录运行。结果保存在该工作树的 `outputs/metric_lab/15_data_supported_curvature/`。Git 分支包含代码和小型报告，观测文件、权重及完整矩阵归档保存在本机。

## 不含 Decoder 的路线

```powershell
$lab = 'metric_lab/15_data_supported_curvature'
python -B "$lab/run.py" prepare --source-root D:/Projects/rotation/mod-rot-4/outputs
python -B -m unittest discover -s "$lab/tests" -v
python -B "$lab/run_all.py" --wave DSC-00 --run-id DSC00
python -B "$lab/run_all.py" --wave DSC-A --track D --run-id DSCA01 --stage P0
python -B "$lab/run_all.py" --wave DSC-A --track D --run-id DSCA02 --stage P1
python -B "$lab/run_study.py" --wave DSC-B --run-id DSCB01
python -B "$lab/run_study.py" --wave DSC-F --run-id DSCF01 --parent DSCA02
python -B "$lab/run_study.py" --wave DSC-A --run-id DSCA03
```

P0、P1 的 Riesz 结果存在矩平衡目标的基索引次序问题。原始结果与锁保存在旧 ZIP 中。DSCA03 使用已验收的修正版。在当前源代码下重跑 P0 或 P1 会得到修正后的 Riesz 结果。复现旧报告的原始数值需使用其波次提交。

## 冻结 Decoder 与代理路线

F/P 使用独立 CPU PyTorch 环境 `D:/DSC15/outputs/metric_lab/15_data_supported_curvature/runtime-f`。使用该环境的 Python 并从工作树根运行。

```powershell
$lab = 'metric_lab/15_data_supported_curvature'
$fpy = 'D:/DSC15/outputs/metric_lab/15_data_supported_curvature/runtime-f/Scripts/python.exe'
& $fpy -B "$lab/run_study.py" --wave DSC-C --run-id DSCC01
& $fpy -B "$lab/run_study.py" --wave DSC-D --run-id DSCD01
& $fpy -B "$lab/run_study.py" --wave DSC-E --run-id DSCE01
& $fpy -B "$lab/oracle_bridge.py" --parent DSCE01 --run-id DSCE_EVAL
& $fpy -B "$lab/matched_moments.py" --run-id DSC_MATCHED
& $fpy -B "$lab/run_study.py" --wave DSC-C --variant mixed --run-id DSCC02
```

## 校验与续跑

```powershell
$lab = 'metric_lab/15_data_supported_curvature'
python -B "$lab/collect.py" --run-id DSCA02 --verify
python -B "$lab/diagnose_locked.py" --run-id DSCA01 DSCA02
python -B "$lab/review_results.py" --tag DSC_REVIEW_FINAL
```

以上是实际使用的运行 ID。使用干净的独立输出目录重放这些命令，或为新运行声明新的 run ID 与配置。断点恢复要求原代码与运行清单一致。已校验的 ZIP 保持不可变。ZIP 内含小型结果、哈希与大数组索引。每波详见 [结果](README_RESULTS.md) 与 [实验日志](EXPERIMENT_LOG.md)。

末轮潜分布约束复跑由 `python -B "$lab/run_study.py" --wave DSC-F --variant z-consensus --run-id DSCF02` 执行。运行 `python -B "$lab/export_locked_rotations.py" --run-id DSCA02` 或 `--run-id DSCA03` 可以从已校验的盲锁重新导出整套部署候选。
