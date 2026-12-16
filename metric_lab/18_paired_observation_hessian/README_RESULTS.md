# Lab 18-P 结果

POH00 已完成冻结数据审计和数学验收。30 个模型的来源核验通过。真实点上复验直接 Autograd 与旋转后的缓存收缩，四个共同题库模型的等权 P/C 全题库对照达到浮点舍入精度。

[历史重合审计](reports/POH00/audit_overlap.csv) · [验收结果](reports/POH00/acceptance.csv) · [ZIP SHA-256](reports/POH00/POH00_key.zip.sha256)

## POH01 工程记录

本段保留原始结果。正式比较以修正了 ZI 验证状态的 POH01R 为准。

- all 的最高固定配置为 `FC[UX.RWGL|UU.GL.S0.03]+0.3ZI`，s9_2 坐标。实用 21/30，严格 16/30。
- L 的最高固定配置为 `FC[UX.RWGL|UU.GL.S0.03]+0.3ZI`，s9_2 坐标。实用 10/15，严格 6/15。

[固定配置统计](reports/POH01/fixed_coverage.csv)

## POH01R

- all 的最高固定配置为 `FC[UX.RWGL|UU.GL.S0.03]+0.3ZI`，s9_2 坐标。实用 21/30，严格 16/30。
- L 的最高固定配置为 `FC[UX.RWGL|UU.GL.S0.03]`，s9_2 坐标。实用 10/15，严格 8/15。

[固定配置统计](reports/POH01R/fixed_coverage.csv)

## POH02R_s73

- all 的最高固定配置为 `FC[UX.RWGL|UU.GL.S0.03]`，s9 坐标。实用 21/30，严格 17/30。
- L 的最高固定配置为 `FC[UX.RWGL|UU.GL.S0.03]`，s9 坐标。实用 11/15，严格 9/15。

[固定配置统计](reports/POH02R_s73/fixed_coverage.csv)
