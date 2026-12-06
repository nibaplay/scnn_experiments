# 凸 ReLU 神经网络：Windows CPU 复现与课题入门

本项目为作者仓库 **pilancilab/scnn_experiments** 的个人 Fork。上游工作是 Aaron Mishkin、Arda Sahiner、Mert Pilanci 的 *Fast Convex Optimization for Two-Layer ReLU Networks: Equivalent Model Classes and Cone Decompositions*。

第一阶段快照（2026-11-26）：Python 环境、带校验的数据下载、官方小测试 10 组、独立留出评估 2 组、图 1 的 CPU 子集 5 组、CSV/JSON/图表和中文讲解。**这属于可运行的小规模复现；论文全部实验尚未完成。**

- [实验结果与解释](reproduction/实验结果.md)
- [五篇资料与实验原理详细讲解](reproduction/研究资料与实验讲解.md)
- [离线图表报告](reproduction/artifacts/实验结果.html)：下载到本地后用浏览器打开。
- [指标表 CSV](reproduction/artifacts/metrics.csv)、[配置与指标曲线 JSON](reproduction/artifacts/metrics_and_configs.json)
- [数据来源与 SHA256](reproduction/data_manifest.json)、[执行记录](reproduction/工作记录.md)
- [上游英文说明](README.md)

## 阶段报告与统一入口

双击根目录 [课题成果入口.html](课题成果入口.html) 查看当前结果和已生成的导师报告。[阶段报告索引](reproduction/reports/阶段报告索引.md) 包含 Word、PDF 和 Markdown 文件。报告按实际完成阶段生成。

第二阶段已于 **2026-11-28** 完成作者图 1 的全部 **50/50 组 CPU 配置**，停止准则达标 50/50（`success`），不等于 10/10 个 SGD 种子都达到了最优；全部 50 个保存模型重新加载并核对预测、目标和损失通过。82 个 UCI 数据集实际加载检查通过，另补充两种线性基线。第二阶段报告为 6 页，已从 Word 导出 PDF 并逐页核查。

| 图 1 方法 | 配置数 | 测试准确率 均值 ± 样本标准差 |
|---|---:|---:|
| SGD 两层网络 | 10 | 92.04% ± 1.04% |
| 随机模式 500 | 10 | 92.08% ± 0.49% |
| 随机模式 1000 | 10 | 91.60% ± 0.42% |
| 随机模式 10000 | 10 | 91.44% ± 0.28% |
| SGD 发现活动集 | 10 | 90.92% ± 0.19% |

同一 data_seed 下的算法重复，不能解释成独立数据集上的泛化优势；活动集共享发现阶段种子。第一阶段与第二阶段有重叠，不能相加称为 67 个独立实验。当前交付不是论文全部图表、全量 UCI 基准或五篇本地论文全部算法的复现。

[完整配置统计](reproduction/artifacts/figure1_full_summary.json)、[保存模型重算证据](reproduction/artifacts/stage2_model_validation.json)、[图 1 结果](reproduction/图1完整CPU复现结果.md)、[作者全量配置盘点](reproduction/作者实验全量盘点.md)、[研究路线](reproduction/研究路线与阶段交付.md)。后面的第一阶段表保留历史快照。

## 2026-12-06 E0/E1 复核

- 图 1 的 SGD 在 `SSE/(2n)` 下有 **4/10 次优**（650、656、657、658）。四次训练准确率都是 **99.60%（249/250）**，目标比本批最佳 SGD 高 **42.6–44.0%**（不是相对全局最优）。
- 初始学习率 `lr=10` 下，`SSE/n` 对照臂 **10/10 发散**，未复现论文的 **1/10 发散**。后续统一采用 `SSE/(2n)`。
- 图 6 基于阶段二的 **50/50** 个图 1 运行记录；按上游规则实际绘制 **10 条曲线（9 SGD + 1 活动集 AL）**，不重跑训练。

[阶段三报告（Markdown）](reproduction/reports/阶段三_E0损失约定与图1复核_20261206.md) / [Word](reproduction/reports/阶段三_E0损失约定与图1复核_20261206.docx) / [PDF](reproduction/reports/阶段三_E0损失约定与图1复核_20261206.pdf)；[图 6 PNG](reproduction/artifacts/figure_6_cpu.png) / [复现与覆盖说明](reproduction/e0/04_figure6.md)；[GitHub 全量复现路线图](reproduction/artifacts/github_full_reproduction_flowchart.png)（路线图不是全量完成声明）。

## 第一阶段结果意味着什么

| 实验 | 配置 | 训练准确率 | 独立测试准确率 |
|---|---|---:|---:|
| 合成数据 | SGD seed 650 | 99.6% | 89.6% |
| 合成数据 | SGD seed 651 | 100% | 92.4% |
| 合成数据 | SGD seed 652 | 100% | 93.2% |
| 合成数据 | 随机采样凸 ReLU，500 个请求模式 | 100% | 92.4% |
| 合成数据 | SGD 模式发现 + 活动集凸 ReLU | 100% | 89.6% |
| UCI breast-cancer | Gated ReLU，验证集选择 λ=1e-5 | 98.69% | 64.91%（37/57） |
| UCI breast-cancer | 凸 ReLU，验证集选择 λ=0.01 | 66.81% | 68.42%（39/57） |

UCI 测试集的训练多数类基线是 **71.93%（41/57）**，本次两种模型都没有超过它。求解成功不能直接推出泛化性能好。合成数据不同方法也没有表现出凸方法统一优于 SGD 的结论。

## 在这台电脑上怎么打开、运行

项目文件夹是 D:\DeepSeek-studio\课题\scnn_experiments。用编辑器或 Codex 打开整个项目文件夹，先看本说明与实验报告。

在 PowerShell 中：

~~~powershell
Set-Location 'D:\DeepSeek-studio\课题\scnn_experiments'
# 当前电脑的环境已配置好；复用缓存结果并重新校验/导出：
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\run_cpu.ps1
# 确实要重新计算全部 17 组时：
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\run_cpu.ps1 -ForceRerun
# 校验当前所有本机成果与数据：
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\run_pipeline.ps1 -Action Validate
# 执行或续跑完整图 1 的 50 组配置：
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\run_pipeline.ps1 -Action RunStage2
# 在全部 50 组本机结果核验后，刷新第二阶段 Word/PDF（保留阶段一快照，本机需 Word）：
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\run_pipeline.ps1 -Action Validate -RefreshReports
# 在浏览器查看统一成果入口：
Invoke-Item .\课题成果入口.html
~~~

使用完整虚拟环境解释器路径即可运行，不必先激活环境。编辑器如需选择 Python，选项目里的 .venv311\Scripts\python.exe。

## 从 GitHub 在另一台 Windows 电脑重建

需要 Git、Python 3.11 和网络。当前版本快照使用 Python 3.11.9、NumPy 1.26.4、Torch 2.14.1+cpu、CVXPY 1.7.5；Git 依赖锁定到提交。完整包清单在 reproduction/requirements-win-cpu.lock.txt。

~~~powershell
git clone https://github.com/nibaplay/scnn_experiments.git
Set-Location scnn_experiments
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\setup_cpu.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduction\run_cpu.ps1
~~~

如果 Python 不在默认位置，setup_cpu.ps1 支持 -Python311 'C:\完整路径\python.exe'。setup 会安装锁定的依赖，并以 editable 模式安装项目；它不会运行大规模论文实验。这里的 lock 是本机版本快照，不是所有平台的 wheel 哈希锁。

## 数据需要你准备什么

本次不用提供个人数据。合成实验自动生成 250 个训练样本、250 个测试样本、50 维特征。官方小测试下载公开预处理 breast-cancer 数据：286 个样本、9 个特征。它与 Wisconsin breast cancer 不是同一个数据集。

prepare_data.py 从锁定 Git 提交下载四个小文件并验证 SHA256；已存在的正确文件可离线复用。两份额外镜像的主数据和元数据校验一致。这个校验不能证明它就是作者当年的数据副本；预处理本身可能影响公平比较，详见讲解。

若以后做 SAR/6G，需要另建任务与数据规范，包括测量算子、复数观测、噪声与缺失机制、真值和评价指标。这次分类仓库没有包含这些实验。

## 与上游的三处代码修复

1. 数据预处理：SCNN 的共享变换接收 NumPy 数组；转换后恢复所选 NumPy/Torch 后端，修复 Torch 的 axis 参数错误。
2. 活动集：load_dataset 返回两个值，修正调用处错误地解包三个值。
3. 平方损失：当前依赖的 squared_error 返回 SSE，而 Torch 封装只除以 n。加入 1/2 系数，使单输出实验使用 SSE/(2n)，与凸模型及本文讲解的目标一致；已比较实际目标值和自动微分梯度。这个修复会改变旧版本行为，不能拿修复前的失败结果作正式比较。

运行入口另外修正了缓存文件格式检查：Torch 模型保存为 model.pt，凸模型为 model.pkl，避免已完成 SGD 被误判为缺失。此项不改变数值算法。

修复没有替换论文算法。原始 figure_1 配置仍保留；第一阶段 figure_1_cpu 是 5 组子集，第二阶段 figure_1_cpu_full 保留作者全部 50 组组合和迭代预算，仅递归替换 CUDA 为 CPU。两阶段共用上述修复，完整配置与结果核验见单独的第二阶段统计。只检查了 CPU；没有验证 CUDA 路径。

## 文件组织和复现边界

- scripts/exp_configs/：上游实验配置，加本次 figure_1_cpu、figure_1_cpu_full、test_final_cpu。
- src/scaffold/：模型、数据、求解器接入，包含上述修复。
- reproduction/：运行脚本、数据清单、环境快照、中文说明。
- reproduction/artifacts/：适合 GitHub 查看与下载的图表、CSV、JSON、HTML。
- data/、results/、.venv311/、logs/：本地生成，Git 忽略。原始模型与 metrics.pkl 仅保存在本机，换电脑需运行脚本生成。

活动集原始 metrics 中的 time 仅覆盖最后的凸优化阶段，未计前置 SGD 模式发现。第二阶段另测的完整 runner 时间包含模式准备、求解与保存；进程墙钟还包含 Python 启动和导入。部分批次同时运行，因此这些时间不能直接用于宣称严格加速比。success=True 表示代码停止准则满足；有限随机模式不能自动证明全模式空间的最优性。图表已标明这些口径。

## 来源

- 作者实验仓库：https://github.com/pilancilab/scnn_experiments
- 作者算法库：https://github.com/pilancilab/scnn
- 论文固定版本：https://arxiv.org/abs/2202.01331v4（2025-04-08）
- 用户最初给出的 https://github.com/mertpilanci/scalable-convex-neural-networks 在本次核查时返回 404；找到相关作者仓库不等于证明原地址已迁移。

本 Fork 保留上游许可证；本地研究 PDF 和下载的论文原文不随本次提交上传。
