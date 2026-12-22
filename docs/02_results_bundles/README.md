# 结果汇总索引（截至 2026-12-22）

`outputs/` 不进入 git，所以结果包的 README 和一些预注册文件此前只在本地。本文件夹把它们复制到 GitHub，并列出项目全部结果的位置。

## 1. 本文件夹内容

| 文件 | 内容 | 本地原件 |
|---|---|---|
| [08_wave4_2_second_wave_key.md](08_wave4_2_second_wave_key.md) | Wave 4-2 第二波结果包说明 | `outputs/metric_lab/08_wave4_2_second_wave_key/` |
| [09_wave4_2_third_wave_key.md](09_wave4_2_third_wave_key.md) | 第三波结果包说明（451 MB 文件夹，zip 413 MB） | `outputs/metric_lab/09_wave4_2_third_wave_key/`、`.zip` |
| [10_wave4_2_fourth_wave_key.md](10_wave4_2_fourth_wave_key.md) | 第四波结果包说明（385 MB 文件夹，zip 186 MB，含 24 个 CONF-A NP） | `outputs/metric_lab/10_wave4_2_fourth_wave_key/`、`.zip` |
| [11_a_series_w4_key.md](11_a_series_w4_key.md) | A 系列 W4 结果包说明 | `outputs/metric_lab/11_a_series_w4_key.zip` |
| [13_sobol_rotation_W6/](13_sobol_rotation_W6/) | Lab 13 W6B/W6C/W6D 的预注册假设（在计算前写下）和 W6D 第 3 步结果表 | `outputs/metric_lab/13_sobol_rotation/W6*/` |

结果包里的大文件（checkpoint、盲搜索 npz、日志）仍只在本地，没有上传。各 README 写明了哪些文件被省略，以及重新生成的命令。

## 2. 各实验室结果所在位置

**main 分支**（`metric_lab/<编号>/README.md`，汇总见 [metric_lab/README.md](../../metric_lab/README.md)）：

| 编号 | 实验室 | 说明 |
|---|---|---|
| 01–07 | Hessian 曲率能量、盲 NN 旋转、S9 曲线、热图、角度通过、Wave 1 筛选、统一基准 | 各自的 README |
| 08 | Wave 4-2 第二波 | `metric_lab/08_wave4_2_second_wave/README.md` |
| 09 | Wave 4-2 第三波 | 没有固定算法能恢复全部 12 个 toy；RW-GL 被锁定为开发阶段的选择 |
| 10 | Wave 4-2 第四波 | Q05 的 12/12 没有复现（复现结果 11/12，CR4 仍未解决）。在新数据上做 CONF-A 确认：锁定规则 21/24 个 NP 通过，W3 锁定 20/24，E02 13/24 |
| 11 | A 系列 W4 | `metric_lab/11_a_series_w4/README.md`；Stage A 见 [docs/00_project_flow/05_A_series_stage_a_README.md](../00_project_flow/05_A_series_stage_a_README.md) |
| 12 | 函数结构 | `metric_lab/12_functional_structure/` |
| 13 | Sobol 旋转 | `metric_lab/13_sobol_rotation/README_RESULTS.md`：W6D 完成，用数据校正 Decoder 没有提升（三种子都是 14 对 14），没有达到 T0 |

**独立分支**（每个分支都已推送到 origin）：

| 分支 | 最后一次提交 | 状态 |
|---|---|---|
| `lab14-direct-matrix` | 2500c46，2026-12-13 | 六波之后的阶段总结：稳健约 20/30，没有达到 T0；中心区域检验为阴性 |
| `lab15-z-bending` | 9d1621f，2026-12-13 | 重新训练暂停（16 个已完成 2 个） |
| `lab15-data-supported-curvature` | 14d660e，2026-12-15 | 移交已验证的 Lab 15 结果和 SHA 锁定的旋转包 |
| `lab18-paired-observation-hessian` | de1692f，2026-12-16 | 发布 Lab 18-P 三种子确认结果和固定旋转 |

协议文档在 `docs/00_project_flow/`（`wave4-2/` 下有第 1–7 波 README 和总览）。
