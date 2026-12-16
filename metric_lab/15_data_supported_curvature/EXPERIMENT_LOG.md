# Lab 15 — experiment log

2026-12-15 local audit. Read both Lab 15 protocols at 4ca16d3. Git worktree and branch created and linked to the chat. The D: history checkouts were read only. A Windows process snapshot showed no matching Lab 13 or Lab 14 process. Lab 13 W6D artifacts and Lab 14 wave directories were present. The similarly named `lab15-z-bending` is a separate historical branch.

## DSC00 · DSC-00 · smoke

- Jobs 12/12.
- Archive `DSC00_key.zip`, SHA-256 `480a20181192017caed132dcdc5c018f0766f4ef85c327a1711128882cbc05d2`.

## DSCA01 · DSC-A · P0

- Jobs 60/60.
- Archive `DSCA01_key.zip`, SHA-256 `1af8b9c40c6a6c576c568fdfdcff8550cd4dd4d37ea6af3136eeb0069a11a4a2`.

## DSCA02 · DSC-A · P1

- Jobs 60/60.
- Archive `DSCA02_key.zip`, SHA-256 `d2dd5a2e38ec30d1de5df615114925d7b7cdbe20827621f9226457b23d23198d`.

## DSCB01 · DSC-B · all 30

- Jobs 60/60.
- Archive `DSCB01_key.zip`, SHA-256 `11b917cd2b8cb3286d1098c2f67e44281e6fd381a27ba2f211ac85c28e896324`.

## DSCC01 · DSC-C · all 30

- Jobs 30/30.
- Archive `DSCC01_key.zip`, SHA-256 `9de70231f7243b3c0bc8640998eaa63371e0b973ee5f3a7977234e78528751c3`.

## DSCD01 · DSC-D · all 30

- Jobs 30/30.
- Archive `DSCD01_key.zip`, SHA-256 `f40f3fb794295514c17aedcb5a1b74c268d051abec01a224997604435b47e840`.

## DSCE01 · DSC-E · all 30

- Jobs 30/30.
- Archive `DSCE01_key.zip`, SHA-256 `ee938a3d964753c2b9906489afc5b70731cdc4d31b97b3830eb677a5326b0f4d`.

## DSCF01 · DSC-F · all 30

- Jobs 30/30.
- Archive `DSCF01_key.zip`, SHA-256 `ecd4a01bb7352a0d1102f4c4ebbf68b24ea167c7b5e445bf48042d1a70fd07e5`.

## DSCA03 · DSC-A · all 30

- Jobs 30/30.
- Archive `DSCA03_key.zip`, SHA-256 `5d658c361da675e017500010db183929b52eb1c7bb93c657fd0bcd8140c41c0e`.

## DSCC02 · DSC-C · all 30

- Jobs 30/30.
- Archive `DSCC02_key.zip`, SHA-256 `1244b33237fa789a543827f1ba623ceaf0b4f9cb921b29993690b57bfb7dab9c`.

## DSCF02 · DSC-F · all 30

- Jobs 30/30.
- Archive `DSCF02_key.zip`, SHA-256 `6d33ad80c3ac92fd63f6639ff96416dfaf014a6e9f4c1d205e90f14a64ab43ff`.

## 2026-12-15 锁后验收与更正

- DSCA01 和 DSCA02 的 Riesz 右端矩曾采用错误的测试基顺序。相关刺激下的精确性验收发现并定位了问题。保留原始锁与 ZIP，DSCA03 修正了列顺序并在全部 TRAIN 被试和全部 30 个模型上重跑。
- EVAL 桥接、REF00 对照及 DSC_MATCHED 各自有已校验 ZIP，见对应报告目录。REF00 中的旋转先锁后恢复评价。桥接读取真值之前核验 DSC-E 盲锁。
- DSCA02 与 DSCA03 的 VAL-A 全面板选择及独立 VAL-D 重排各导出一套 30 个正交 R。局部诊断未改动已锁候选。
- 存档后核验 402 个主任务和 45,109 个正交矩阵及搜索候选。T0 未达成，确认波次待 T0 触发。
