# Direct Matrix Rotation — independent parallel research track

完整执行协议：[Lab 14 README](../../../metric_lab/14_direct_matrix_rotation/README.md)。

Lab14 完全不读取 Decoder 或 checkpoint，只从冻结 Z、实际 X、实际 Y 及其被试/试次结构寻找统一正交旋转。原30模型、Stage A、数据划分和恢复标准不变。与 Lab13 同时独立运行：独立 worktree/branch、只读冻结数据来源、独立计算预算、输出、日志及自动归档。每波完成或中断均自动保存、汇总、哈希验证和小型结果推送；不得修改旧实验。协议要求 DM-00 验收、DM-A 至 G、固定算法多种子确认，失败则证据驱动继续迭代，直至目标或明确资源/数学障碍。

状态：协议已编写，代码及运行尚未实施。
