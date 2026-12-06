# E1 · 图 6 的 CPU 复现（零新跑）

日期：2026-12-06
数据：`results/figure_1_cpu_full/`（50 组，`metrics.pkl`）+ `reproduction/artifacts/figure1_full_metrics.csv`
脚本：`reproduction/make_figure_6_cpu.py`
配置一致性检查：`reproduction/e0/check_figure6_config.py`
输出：[figure_6_cpu.pdf](../artifacts/figure_6_cpu.pdf)、[figure_6_cpu.png](../artifacts/figure_6_cpu.png)、[figure_6_cpu_coverage.json](../artifacts/figure_6_cpu_coverage.json)

## 结论

- 图 6 是图 1 合成实验的**四联诊断图**：训练基目标、训练平方梯度范数、训练（非凸网络）准确率、测试（非凸网络）准确率，各画 9 条 SGD 曲线 + 1 条活动集 AL 曲线。
- 本机 50/50 个图 1 CPU run 全部在盘、全部能与 `figure_1_cpu_full` 配置哈希对上；按上游 `make_figures_1_6.py` 的 `keep` / `remove` / `filter_fn`，**图 6 实际只用 10 个 run**：9 个 SGD（650–654、656–659）+ 1 个 active-set AL（pattern seed 650）。其余 40 个被上游规则跳过，逐条原因见 `figure_6_cpu_coverage.json`。
- PDF、PNG 已生成，命令退出码 0；没有重跑训练、没有加载模型、没有请求 CUDA/MOSEK。
- 与上游代码的绘图配置逐项一致（15/15 项检查通过，见 `check_figure6_config.py`）。与论文原始图的差异主要来自 **CPU float32** 和 **SSE/(2n) 损失口径**，以及 x 轴实际是“记录点序号”而不是真正的 data passes；这些在 §4 逐条列出。

## 1. 图 6 画什么（对应上游行号）

本机 `scripts/make_figures_1_6.py` 与 ICML 2022 tag / upstream main 的 blob `9c184c7217964fd5abddd57c2ed54679a4cbbe93` 内容相同（工作副本只是 CRLF 换行），所以下面的行号就是上游行号。

### 1.1 四个面板

上游图 6 在 `make_figures_1_6.py:354-394` 定义：它 deepcopy 图 1 的 `plot_config`，只改 `name`、`metrics`（359-364）和 `fig_width`（366）。

| 面板 | metric | 上游行 | torch_sgd 的取值 | AL 的取值 | 尺度 | y 范围 | 列标题 | x 标签 |
|---:|---|---|---|---|---|---|---|---|
| 1 | `train_base_objective` | 359-364 | 回退到 `train_objective` | `train_base_objective` | linear-log（x log，y 线性） | [0, 0.051] | Training Objective | # Data Passes |
| 2 | `train_grad_norm` | 359-364 | `train_grad_norm` | `train_grad_norm` | **log-log**（x、y 都 log） | [1e-7, 0.01] | 无 | 无 |
| 3 | `train_nc_accuracy` | 359-364 | 回退到 `train_accuracy` | `train_nc_accuracy` | linear-log | [0.9, 1.01] | Training Accuracy | # Data Passes |
| 4 | `test_nc_accuracy` | 359-364 | 回退到 `test_accuracy` | `test_nc_accuracy` | linear-log | [0.88, 0.95] | 无 | 无 |

补充说明：

- 尺度表来自 `make_figures_1_6.py:281-285`：训练基目标/两种准确率设 `linear-log`；平方梯度范数设 **`log-log`**（`plot_constants.py:27` 原本是 `log-linear`，上游第 285 行显式覆盖为 `log-log`）。`plot_grid.py:164-172` 把 `linear-log` 解释为只对 x 取 log，把 `log-log` 解释为 x、y 都取 log。
- y 范围来自 `make_figures_1_6.py:287-292`；x 范围四格都是 `[5, 1500]`。因此序号 0–4 的初始点、以及超过 0.051 / 0.01 的初始目标/梯度会被裁掉——这是上游设置，不是本机改动。
- 列标题只有面板 1、3 有（`figure_labels["col_titles"]`，59-68）；x 标签只有面板 1、3 有（`figure_labels["x_labels"]`，60-63）。`settings["x_labels"]="bottom_row"`（74）只对“有标题文本的列”生效，`plot_grid.py:129-135` 对没有 key 的列写空字符串。
- `figure_labels["y_labels"] = {}`（64）且 `settings["y_labels"]="every_col"`（73）→ **四格都没有 y 轴标签**，这是上游脚本的原样行为。
- 上游 `settings["show_legend"]=False`（78）→ **没有图例**；`line_kwargs` 里的 `label` 数字不会显示。
- `train_base_objective` 对 torch 的回退逻辑在 `experiment_utils/files.py:152-155`；`nc_` 指标回退到非 `nc_` 名字在 `files.py:156-160`。在图 6 的四个指标里，torch run 的 `metrics.pkl` 只有 `train_objective` / `train_accuracy` / `test_accuracy`（没有 `train_base_objective` 或 `nc_` 键），所以三项都走回退；AL run 有 `train_base_objective` / `train_nc_accuracy` / `test_nc_accuracy`，直接取原值。

### 1.2 行、列、线和过滤

- 行：`row_key`（20-24）取 `model.regularizer.lambda`；图 6 所有 run 都是 `lambda=1e-4`，所以只有 **1 行**。
- 列：`metrics`（359-364）四项，所以是 **1×4 栅格**，不是 2×2。
- 线：`line_key_gen`（36-50）返回 `{method.name}_{seed}`；torch 用 `hidden_layers[0].seed`，AL 用 `sign_patterns.seed`。图 6 理论上 9 条 SGD + 1 条 AL，共 10 条。
- 过滤（`keep` / `remove` / `filter_fn`，96-121）：
  - `keep`：方法名 ∈ {`torch_sgd`, `augmented_lagrangian`}；`method.step_size` 存在时必须是 10；`data.d=50`；`regularizer.lambda=1e-4`。缺失的键按 `experiment_utils/configs.py:filter_dict_list` 的 `try/except: continue` 跳过，所以没有 `step_size` 的 AL 不会被这一条误杀。
  - `remove`：`seed=655`。这只命中 torch_sgd 655（AL 的 `exp.seed` 是 778，不是 pattern seed），所以 10 个 SGD 里去掉 1 个，剩 9 个。
  - `filter_fn`：AL 必须是 `n_samples=100` 且带 `active_set` 且 `sign_patterns.seed=650`；torch 必须是 ReLU 且 `p=100`。
- 线型/颜色（124-277）：SGD 为虚线，seed 650 用 `line_colors[10]`，651–659 用 `line_colors[1..9]`；AL 为实线 + X 标记、`markevery=0.1`，seed 650–659 用 `line_colors[0..9]`。`line_kwargs` 里虽然写了 10 条 AL，但 `filter_fn` 只留下 AL 650 一条，所以另外 9 条 AL 样式是未被使用的配置。

**为什么只留 1 条 AL？** 因为 `line_key_gen` 只用 `method.name + pattern seed`，随机 500/1000/10000 的 AL 和 active-set AL 会得到相同的 line key（例如都叫 `augmented_lagrangian_650`）；而 `repeat_key` 都是 `data.name="synthetic_classification"`。如果同时选中随机 AL 和 active-set AL，`configs.make_metric_grid` 会因为同一 `(row, metric, line, repeat)` 出现两次而直接报错。因此上游 `filter_fn` 必须把 AL 收窄到一类；它选择了 active-set，并且只选 pattern seed 650。

### 1.3 x 轴：记录点序号，不是真正的 data passes

- `processing_fns`（53-56）只有两个：
  - `utils.cum_sum(lambda key: key[1] == "time")`：只对 metric 名为 `time` 的数组做累加；图 6 的四个 metric 都不是 `time`，所以这一步是 **no-op**。
  - `utils.extend(1500, lambda key: True)`：所有不足 1500 点的数组用最后一个值补齐到 1500（`utils.py:163-214`）。
- 图 6 的 `plot_config` 没有 `x_key` / `x_vals`（304-321；368-383 传的是 `None`）。`plot_cell.make_convergence_plot` 在 `plot_cell.py:36-42` 用 `x=np.arange(len(y))`。
- 所以 x 是 **0..1499 的记录点序号**，不是 `metrics["time"]`，也不是真正的 epoch 数；标签 `# Data Passes` 只是上游给的文字。
- 对 SGD，`metrics` 每个 epoch 记一次，序列长度 = CSV `iterations_or_epochs` + 1（多一个初始点）。例如 seed 650：115 个点，CSV 114 epochs。
- 对 AL active-set，序列有 1110 个点，而 CSV `iterations_or_epochs` 是 1119（`return_value.pkl` 的 `total_inner_iterations`）；两者不是同一个计数，AL 的点更像是内层迭代记录。因此 AL 的“# Data Passes”并不可解释为数据遍历次数。
- 补齐到 1500 后，曲线末端是水平直线（最后值重复），这也是上游图 6 会出现的形状。

### 1.4 误差带

`metrics_fn=utils.quantile_metrics`（311）在每条线只有 1 个 repeat 时，`center`、`upper`、`lower` 三者完全相同；`plot_cell.py:44-50` 的 `fill_between` 宽度为 0。因此图 6 没有可见误差带——不是本机漏画，而是上游“每个 seed 只跑 1 次”的必然结果。

## 2. 数据映射

### 2.1 50 组 run 的构成

`figure_1_cpu_full` 是 `figure_1` 的 CPU 拷贝（`scripts/exp_configs/figure_1_cpu_full.py:1-20`），配置数、数据、种子、模式预算、迭代预算都不变，只把 `device: cuda` 改成 `cpu`。这 50 组是阶段二在损失 1/2 修复后跑出的完整图 1 结果，**不是** E0 的 20 组 SSE/(2n) vs SSE/n 配对；E1 不重跑、不合并 E0，只读这 50 组。

| 组 | method / model | `n_samples` | pattern seeds | run 数 |
|---|---|---|---:|---:|
| SGD | `torch_sgd` / `torch_mlp`，p=100 | — | 650–659（layer seed） | 10 |
| Random 500 | `augmented_lagrangian` / `al_mlp` | 500 | 650–659 | 10 |
| Random 1000 | `augmented_lagrangian` / `al_mlp` | 1000 | 650–659 | 10 |
| Random 10000 | `augmented_lagrangian` / `al_mlp` | 10000 | 650–659 | 10 |
| Active set | `augmented_lagrangian` / `al_mlp` | 100 | 650–659，带 `active_set` | 10 |
| **合计** | | | | **50** |

### 2.2 图 6 实际用到的 10 个 run

`reproduction/artifacts/figure_6_cpu_coverage.json` 保存了完整记录；以下是摘要。`points` 是补齐前的记录点数，`final` 是补齐前最后一个真实值。

| run_id | method | seed | points | final base objective | final grad norm | final train nc acc | final test nc acc |
|---|---|---|---:|---:|---:|---:|---:|
| `e40e19215e59c044f0364fdbd95315cb` | AL active set | pattern 650 | 1110 | 0.00524950 | 9.935e-07 | 1.0000 | 0.9120 |
| `55db791a1a434e185ef569a6dbd468cd` | SGD | 650 | 115 | 0.00694499 | 9.928e-07 | 0.9960 | 0.8960 |
| `7bf7e7584cd28b0448f629ab99dd1139` | SGD | 651 | 128 | 0.00504108 | 8.621e-07 | 1.0000 | 0.9240 |
| `3884d67c81dce9cd8121e4f1b256e78a` | SGD | 652 | 203 | 0.00498784 | 5.916e-07 | 1.0000 | 0.9320 |
| `930cad81069c76fac8e2ec356c312824` | SGD | 653 | 203 | 0.00484880 | 9.834e-07 | 1.0000 | 0.9240 |
| `f0cc94dc221e58399984d9cb7899fbdd` | SGD | 654 | 204 | 0.00485049 | 5.904e-07 | 1.0000 | 0.9240 |
| `a2830bdda4c32c39c96f8ddf8e7538ca` | SGD | 656 | 118 | 0.00691298 | 9.207e-07 | 0.9960 | 0.9240 |
| `827d6fccf04487f6f090d57794ede660` | SGD | 657 | 113 | 0.00697984 | 7.703e-07 | 0.9960 | 0.9240 |
| `85aa80b3a73ad81843fbaa4825a91b6c` | SGD | 658 | 114 | 0.00697448 | 8.146e-07 | 0.9960 | 0.9080 |
| `bb9f31cde86dd269d076ca1e2eeefb66` | SGD | 659 | 132 | 0.00502102 | 9.960e-07 | 1.0000 | 0.9240 |

这 10 组覆盖了 E0 审计里的两簇：650/656/657/658 是 4 个次优 SGD（99.6%，目标高约 42–44%），其余 5 条是好 SGD；AL 650 的目标 0.0052495 介于两者之间。图 6 不改变 E0 的结论，只是把同一批 run 画成四条曲线。

### 2.3 跳过的 40 个 run

| 类别 | 数量 | 跳过原因 |
|---|---:|---|
| Random 500 / 1000 / 10000 AL | 30 | `filter_fn` 要求 AL 同时满足 `n_samples=100`、`active_set`、`pattern_seed=650`；随机模式 run 没有 `active_set`，且 `n_samples` 不是 100 |
| Active-set AL，pattern seed 651–659 | 9 | `filter_fn` 只保留 `pattern_seed=650` |
| SGD seed 655 | 1 | 上游 `remove=[(("seed"), [655])]` 显式删除 |
| **合计** | **40** | |

逐 run 的 `run_id`、组别、描述和原因都在 `figure_6_cpu_coverage.json` 的 `skipped` 数组里；脚本运行时也会把 40 行逐条打印。50/50 的对应关系是：

- 50 个展开配置 ↔ 50 个结果目录：哈希全匹配，无缺失、无孤儿目录；
- 50 个 CSV 索引行 ↔ 50 个 run：`run_id` 集合完全一致；
- 10 个选中 run 的 `metrics.pkl` 末值按 §2.4 的映射与 CSV 的目标/梯度/准确率列逐项核对，**10/10 通过，最大相对差 0**。

### 2.4 指标到 CSV 的映射

CSV 是结果索引，不是绘图输入；脚本只拿它做覆盖率与末值交叉核对。两者的对应关系需要注意：

| 图 6 的 metric | torch_sgd 实际读的键 | AL 实际读的键 | CSV 列 | 说明 |
|---|---|---|---|---|
| `train_base_objective` | `train_objective` | `train_base_objective` | torch: `train_relu_objective` | AL 的 CSV `train_relu_objective` 实际存的是 `train_nc_objective`（0.00527154），**不是**图里画的 `train_base_objective`（0.00524950） |
| `train_grad_norm` | `train_grad_norm` | `train_grad_norm` | `train_gradient_norm_metric` | 本机是 `‖g‖²`，不是 `‖g‖` |
| `train_nc_accuracy` | `train_accuracy` | `train_nc_accuracy` | `train_accuracy` | AL 的 CSV 存非凸网络准确率 |
| `test_nc_accuracy` | `test_accuracy` | `test_nc_accuracy` | `test_accuracy` | |

AL 的 CSV `train_native_objective` 对应 `metrics["train_objective"]`（AL 目标，0.0061723），也不用于图 6 的 `train_base_objective`。如果以后要按 CSV 复算图 6 的目标曲线，必须用 `metrics.pkl` 的 `train_base_objective` / `train_objective`，不能直接用 `train_relu_objective`。

## 3. 与上游的差异

| 项 | 上游 `make_figures_1_6.py` | 本机 E1 | 影响 |
|---|---|---|---|
| 设备 | `figure_1` 配置 `device: cuda` | `figure_1_cpu_full` 配置 `device: cpu`；torch float32 CPU | 曲线逐点数值与 CUDA 不完全一致；不依赖 GPU |
| 配置/结果目录 | `EXPERIMENTS["figure_1"]`、`results/figure_1`（294-295） | `EXPERIMENTS["figure_1_cpu_full"]`、`results/figure_1_cpu_full` | 同一批 50 个作者配置，只换设备与目录；`results/figure_1` 本机不存在，上游脚本不能原样跑 |
| 损失约定 | 论文 Torch 臂的原始约定（本机审计认为是 SSE/n） | 本机已修复为 **SSE/(2n)**（`src/scaffold/torch_models.py:24-26,88`） | SGD 的数据项从 SSE/n 改为 SSE/(2n)，正则项不变；objective 与 grad norm 的数值口径都变了，图内比较仍成立，**不能拿绝对值和论文 Torch 臂直接比** |
| 输出 | 只存 `figures/figure_6.pdf`（392） | `reproduction/artifacts/figure_6_cpu.pdf` + `.png`，另存 coverage JSON | 版式相同；PNG 便于预览 |
| 运行方式 | 会先加载图 1 数据、画图 1，再画图 6 | 只读 50 个 `metrics.pkl`，不加载模型、不训练、不画图 1 | 秒级完成；无 CUDA/MOSEK |
| 全局设置对象 | 直接改 `defaults.DEFAULT_SETTINGS` 和 `plot_constants.log_scale` | 用 `deepcopy` 后改同样的键 | 对象值完全一致；`check_figure6_config.py` 的 15/15 检查确认无差异 |
| 线选择 | 9 SGD + 1 AL | 9 SGD + 1 AL | 与上游脚本一致；但见 §4 的“论文可能画 10 条 AL”提示 |
| x 轴 | 记录点序号 + 补到 1500 | 同上游 | 不是真正的 data passes；见 §4 |
| 误差带/图例/y 标签 | 1 repeat → 零宽误差带；无图例；无 y 标签 | 同上游 | 如果论文图有这些元素，它们不是这段代码产生的 |

**没有改的东西**：`results/e0_loss_pairs/`、`reproduction/e0/01-03`、`src/scaffold/torch_models.py`、`results/figure_1_cpu_full/` 均未改动；没有重跑任何训练；没有跑 E0、图 5、表 1。

## 4. 无法复现或需要解释的轴/指标

1. **真正的 “# Data Passes” 轴**：图 6 的 x 是 `np.arange(1500)` 的记录点序号，不是 `time` 或 epoch。SGD 还能近似解释为 epoch（初始点多 1 个），AL 的 1110 个点对应 1119 个 `total_inner_iterations`，不能当作数据遍历次数。要恢复真正的 data-pass 轴只能重跑并记录每步的 batch 消耗，本 E1 不做。
2. **论文 CUDA 原始曲线**：本机没有 `results/figure_1`，也没有 GPU；CPU float32 的轨迹与 CUDA 不会逐点相同。图 6 只能作为“本机 CPU 口径下的图 6”，不是论文像素级复刻。
3. **SSE/(2n) vs SSE/n**：E0 已冻结 SSE/(2n)。SGD 的 `train_base_objective`（实际是 `train_objective`）和 `train_grad_norm` 的绝对值与论文 Torch 臂不可直接比较；图内 9 条 SGD 与 1 条 AL 的相对关系仍可用。若导师要求与论文数值对齐，需要重跑 SSE/n 臂，不在 E1。
4. **AL 的目标口径**：图 6 画的是 `train_base_objective`（0.00524950），CSV 的 `train_relu_objective` 是 `train_nc_objective`（0.00527154）。两者相差 0.4%，不是同一个标量；不要拿 CSV 的目标列去核对图 6 的目标曲线。
5. **论文的 1/10 发散**：本机 50/50 全部 `success=True`，没有发散 run；图 6 也不展示发散。E0 已说明 SSE/n 下是 10/10 发散，不是 1/10；这个问题仍未解决。
6. **AL 线数**：上游 `line_kwargs` 写了 10 条 AL（650–659），但 `filter_fn` 只选 active-set 的 pattern seed 650。如果论文图 6 实际画了 10 条 AL，那是脚本之外的版本或手工改动；本机忠实复现的是**当前上游脚本**（已核对 ICML tag/upstream main 的 blob 相同）。若导师要 10 条 AL，需要把 `filter_fn` 改成“保留全部 active-set AL、继续排除随机 AL”，这会得到 9+10 条线，但会改变上游分组，属于 E1b。
7. **图例、y 轴标签、误差带**：上游代码里分别是 `show_legend=False`、`y_labels={}`、单 repeat；本机照做。论文若显示这些元素，不是这段 `make_figures_1_6.py` 直接生成的。
8. **梯度判据**：本机 `grad_norm` 是 `‖g‖²`（SCNN `metrics.py` 中的 `lab.sum(grad ** 2)`）。这与论文停止判据使用平方范数一致；不同损失约定下的曲线绝对值仍不宜直接对比。详见[损失约定审计](claude/02_loss_convention.md)。本修正只涉及指标解释，不改变图 6 数据或绘法。

## 5. 如何复算

在仓库根目录 `D:\DeepSeek-studio\课题\scnn_experiments`：

```powershell
.\.venv311\Scripts\python.exe reproduction\make_figure_6_cpu.py
.\.venv311\Scripts\python.exe reproduction\e0\check_figure6_config.py
```

第一条命令预期输出（节选）：

```text
expanded CPU configs : 50
run directories found: 50
matched run ids      : 50/50
used in Figure 6     : 10
skipped              : 40
...
selected-run CSV cross-checks: 10/10 passed; max relative difference 0.000e+00
metric grid: rows=1 [0.0001] | cols=4 [...]
lines per column: {'train_base_objective': 10, 'train_grad_norm': 10,
                   'train_nc_accuracy': 10, 'test_nc_accuracy': 10}
logged points per line after extend(1500): {...: [1500], ...}
...
DONE: 50/50 runs accounted for, 10 used, 40 skipped by upstream rules.
```

退出码 0；本机约 9.5 秒（含 Python 启动、导入和 PDF/PNG 各渲染一次）。第二条命令输出 15 项 `OK`、`selection=10 configs`，退出码 0。

输出尺寸：PNG 2400×600 px（100 dpi）；PDF MediaBox 1728×432 pt（24×6 in）——对应上游 `fig_width=6` × 4 列、`fig_height=6`。

环境：Python 3.11.9、matplotlib 3.11.2、CPU；不需要 CUDA、MOSEK、cvxpy 求解器、网络或任何训练数据下载。输入只读：`results/figure_1_cpu_full/**/metrics.pkl`、`config.json`、`reproduction/artifacts/figure1_full_metrics.csv`；输出只写 `reproduction/artifacts/`。

## 6. 验收对照

| 验收项 | 结果 |
|---|---|
| `python reproduction\make_figure_6_cpu.py` 退出码 0 | 通过 |
| PDF/PNG 生成 | `figure_6_cpu.pdf`（本次约 652 KB）、`figure_6_cpu.png`（本次约 324 KB） |
| 覆盖检查 50/50 | 50 个配置 ↔ 50 个目录 ↔ 50 行 CSV；10 用、40 跳过，逐条列出 |
| 轴/图例/分组与上游一致 | 15/15 配置检查通过；1×4 栅格、10 条线、无图例、无 y 标签、与上游相同的 limits 与 log 设置 |
| 不重跑训练 | 只读 `metrics.pkl`，未加载 `model.pkl`/`model.pt` |
| 不依赖 GPU/MOSEK | 配置全部 `device=cpu`；未实例化 cvxpy/MOSEK |
| 不改 E0 产物 | `results/e0_loss_pairs/`、`reproduction/e0/01-03`、`src/scaffold/torch_models.py` 未改动 |
