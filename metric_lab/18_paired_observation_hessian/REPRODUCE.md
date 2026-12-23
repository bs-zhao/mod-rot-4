# 复现 Lab 18-P

从独立工作树根目录运行。需要可使用 Torch、SciPy 与 Matplotlib 的环境。当前运行复用已有 CPU Python 环境，原环境和冻结文件以只读方式读取。源路径默认值见 common.py，可用 `--source-root` 和 `--frozen-root` 覆盖。新的复现实验使用自己的 `--output-root`，按下列顺序执行。POH01R 是以 TRAIN 状态固定验证 ZI 的正式初筛，POH02R 是对应确认。当前工作树中，POH01R 由已锁定的 POH01 TRAIN 候选和导数缓存重放得到。全新复现可运行以下同名完整入口。

```powershell
$lab = 'metric_lab/18_paired_observation_hessian'
$py = 'D:/DSC15/outputs/metric_lab/15_data_supported_curvature/runtime-f/Scripts/python.exe'
& $py -B "$lab/run_all.py" --run-id POH00 --phase acceptance --jobs 2
& $py -B "$lab/run_all.py" --run-id POH01R --phase all --subjects 128 --trials 32 --seed 31 --jobs 2
& $py -B "$lab/run_all.py" --run-id POH02R --phase all --shortlist-from POH01R --subjects 512 --trials 64 --seeds 73 101 --chunk 512 --jobs 2
& $py -B "$lab/consolidate.py"
```

`--resume` 校验已完成任务的盲输出和缓存摘要后接续。可独立运行 `--phase blind`、`lock`、`evaluate`、`archive`。正式的 `all` 顺序先完成候选搜索与 VAL-D 重排，再生成 SHA-256 锁，随后才启动单独的 TEST 评价进程。候选进程只能读取已核验的观测、固定 Decoder 文件及其自己的运行目录。运行期间的 `active.lock` 记录发起进程。进程仍运行时应等待该波完成。

采样后的被试与实际试次 ID、权重和缓存保留在各模型的 `jobs` 目录。每波 ZIP 对应的清单记录大文件的 SHA-256。脚本保存原始 signed UT、Hungarian 重排的 signed 与 absolute UT、正交 R、每个参数的 margin 及结果表。CSV 的 `practical` 和 `strict` 分别使用协议中的新旧门槛。图中的 UT 行是真实参数，列是匹配后旋转坐标。对所有部署旋转均有 `U = V @ R.T`。
