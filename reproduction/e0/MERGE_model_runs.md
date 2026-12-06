# E0 三个模型执行版 · 合并与验收

日期：2026-12-06。分工人：Claude / GPT / V4-Pro 各自执行自己的那一步；lead 只派活、验收、对照，不替它们写结论。

## 权威产物

| 步骤 | 执行者 | 产物 |
|---|---|---|
| E0′ 零新跑审计 | Claude Opus 5.5 | `reproduction/e0/claude/`：01 CSV/MD、02 约定、03 导师备忘、复算脚本 |
| E0 20 组配对 | GPT-6.2-sol | `reproduction/e0/gpt/`：02 报告/CSV、analyze.py、check_loss_scaling.py、run.log；原始结果 `results/e0_loss_pairs_gpt/` |
| E0 失败模式分析 | DeepSeek V4-Pro | `reproduction/e0/v4/`：02 分析 MD/CSV、analyze.py |

lead 早期执行已移出仓库到 `../tmp/e0_superseded_20261206/` 归档，仅供历史对照。**其中三处已被模型执行版纠正**，见下。

## 三方一致性

| 项目 | Claude | GPT | V4-Pro |
|---|---|---|---|
| 4/10 次优种子 | 650 / 656 / 657 / 658 | 650 / 656 / 657 / 658 | 650 / 656 / 657 / 658 |
| 4/10 的 gap | 42.57–43.95% | 42.80–43.92% | 42.80–43.92% |
| SSE/(2n) 约定 | 冻结 | 冻结 | 冻结 |
| SSE/n 臂 | 未跑；memo 建议补 10 组 | **10/10 发散** | **10/10 发散** |
| 2:1 预检 | — | PASS（2.000000） | 代码 + 数值双重验证 |
| 论文 1/10 发散 | 未复现 | 未复现 | 未复现 |

说明：Claude 只做零新跑审计，没跑 20 组；它在 memo 里预测「SSE/n 数据项梯度是我们的 2 倍，lr=10 下更容易发散」，GPT 的 10/10 发散与这个预测一致。GPT 执行 20 组训练，V4-Pro 独立复算同一批原始记录，两者均判定为 10/10 发散。

## 对 lead 早期执行的三处更正

1. **`train_squared_error` 已经是 SSE/n，不是原始 SSE**（GPT 发现，V4 用代码 + 数值复核）。旧 `analyze_loss_pairs.py` 又除了一次 250，导致旧 CSV 的 **full 臂 unified 列**偏高（例如 seed 650：旧 7365.3960，正确 3690.2266）。half 臂的 unified 等于记录值，所以 **4/10、gap、10/10 发散计数都不受影响**。
2. **`train_gradient_norm_metric` 是 ‖g‖²，不是 ‖g‖**（Claude 发现，依据 `scnn/private/metrics.py:231-234` 的 `lab.sum(grad ** 2)`）。所以本机停止判据就是论文的 ‖g‖² ≤ 1e-6，不是「差一个平方」。旧 `02_loss_convention.md` 把这条写反了。
3. **训练准确率是 99.60%（249/250），不是 99.59%**（Claude）。99.59 是 float32 截断；以 [Claude 审计版](claude/01_sgd_seed_audit.md) 和[备忘](claude/03_advisor_memo.md)为准。

## 模型额外提供、lead 早期版本没有的结论

- **SSE/n 不是「步长减半」**：SSE/n + λ/2‖W‖² 等价于 SSE/(2n) + (λ/2)/2‖W‖²，正则强度相对数据项减半，是**另一个优化问题**（Claude）。这比「1/2 改梯度尺度」更准确地解释了为什么 full 臂的目标值不能直接和凸解比。
- **凸/AL 不能当全局最优参照**：最好 SGD 目标 0.004849 低于所有凸/AL 运行（最好活动集 0.005243）。但按最好 SGD 或最好活动集判，4 个种子都不变；阈值在 5%–40% 之间都得到同一组 4 个（Claude）。
- **初始化不确定源**：输出层 `torch.nn.Linear` 未播种，导致 654–659 的初始 L2 有 ~2e-5 相对差、SSE 却逐位相同；这是 V4-Pro 从代码确认的运行间差异来源；单种子终值差异的具体贡献没有通过补跑定位。

## 合并结论

1. **论文的 4/10 次优已复现**（在 SSE/(2n) 下，阶段二零新跑审计与配对实验、独立复算得到同一组种子：650/656/657/658）。
2. **论文的 1/10 发散没有复现**；把损失切回 SSE/n 得到的是 **10/10 发散**，不是 1/10。因此 1/10 不是单靠损失约定能解释的。
3. **冻结 SSE/(2n)**；SSE/n 只作敏感性对照。
4. **不追 1/10**：先问导师。若导师要追，最小臂是 SSE/n × lr=5 / lr=1 × 10 seeds（20 组，5–10 分钟），不扩到 60 组。
5. [图 6 CPU 复现](04_figure6.md)已完成；图 5 / 表 1 / 多种子等目标值实验，等导师对 1/10 的答复后再排。

## 给导师的包

- 主备忘：[Claude 导师备忘](claude/03_advisor_memo.md)（模型执行版）。
- 附件一：[GPT 配对报告](gpt/02_loss_pairs_results.md)（SSE/n 10/10 发散，回答了 memo 的 Q2）。
- 附件二：[Claude 损失约定审计](claude/02_loss_convention.md)与 [V4 独立复算](v4/02_loss_pairs_analysis.md)。
- Q1（>10% 判据）在 Claude 的 memo 里已证明阈值 5%–40% 都得到同一组 4 个；Q2 现在有答案：SSE/n 10/10 发散，问导师「试更小步长」还是「把 1/10 当论文特定设置、不再追」。

## 旧产物的状态

已移出仓库到 `D:/DeepSeek-studio/课题/tmp/e0_superseded_20261206/` 归档，归档保留相对目录结构。以下旧路径仅作归档说明，不是仓库链接：

- 旧 `01_sgd_seed_audit` 文档与 CSV、`02_loss_convention.md`、`03_advisor_memo.md` 及审计脚本：以 [Claude 审计](claude/01_sgd_seed_audit.md)、[损失约定](claude/02_loss_convention.md)和[导师备忘](claude/03_advisor_memo.md)为准。
- 旧 `02_loss_pairs_results` 文档与 CSV、分析与预检脚本、旧 `e0_loss_pairs.py` 配置及 `results/e0_loss_pairs/` 原始结果：以 [GPT 配对结果](gpt/02_loss_pairs_results.md)和 [V4 独立复算](v4/02_loss_pairs_analysis.md)为准。GPT 原始训练结果仍在本机 `results/e0_loss_pairs_gpt/`，不随 Git 分发。
- 旧 `tmp/flowchart_v1.png` 同批归档；仓库入口使用 [GitHub 全量复现路线图](../artifacts/github_full_reproduction_flowchart.png)。
