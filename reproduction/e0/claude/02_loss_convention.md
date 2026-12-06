# E0′-2 损失约定审计：冻结 SSE/(2n)

> 零新跑，仅读源码。路径前缀 `scnn/` = `.venv311/Lib/site-packages/scnn/`（pyscnn 0.0.10，安装提交 `9150402c`，见 §4 R3）。
> 记号：SSE = Σᵢ(ŷᵢ − yᵢ)²，n = 训练样本数（Figure 1 为 250），c = 输出维数。

## 1. 结论

| 路径 | 数据项 | 正则项 | 判定 |
|---|---|---|---|
| 凸 MLP（`ConvexMLP`） | SSE/(2n) | 组 L1：λ·Σ‖wᵢ‖ | **SSE/(2n)** |
| 增广拉格朗日（`AL_MLP`，Figure 1 凸组实际使用） | SSE/(2n) + δ/(2n)·罚项 | 组 L1 | **SSE/(2n)** |
| pyscnn L2 正则 | — | λ/2·‖w‖² | ½ 约定 |
| pyscnn Torch 封装（`SequentialWrapper`，上游默认） | **SSE/n** | λ/2·‖w‖² | 原为 SSE/n |
| 本仓库 Torch 模型（d987758 起） | SSE/(2n) | λ/2·‖w‖² | 已改成 SSE/(2n) |

**冻结：SSE/(2n) + λ/2·‖W‖²**（SGD 侧），与凸/AL 侧的 SSE/(2n) + λ·Σ‖wᵢ‖ 对应同一个非凸问题。
上游 Torch 封装的 SSE/n 不只是步长减半/加倍的问题：SSE/n + λ/2‖W‖² 等价于 SSE/(2n) + (λ/2)/2·‖W‖²，即**正则强度相对数据项减半，是另一个优化问题**，SGD 与凸解的目标值不可直接比较。

阶段二 50/50 结果（含本审计的 4/10）就是在 SSE/(2n) 下产生的：`figure_1_cpu_full` 原样沿用 `figure_1` 配置（`scripts/exp_configs/figure_1_cpu_full.py:7,20`），运行时 Torch 模型已硬编码 ½（HEAD `src/scaffold/torch_models.py:87-88`）。

## 2. 证据（逐项 文件:行号）

### 2.1 基础函数 `scnn/private/loss_functions.py`
- `:13-22` `squared_error` 返回 `lab.sum(residuals ** 2)`，**不含 ½**；`:16` 的 docstring 写 `(1/2)*||preds - y||_2^2`，与代码不符（文档错，代码是纯 SSE）。所以 ½ 必须由调用方补。
- `:75-78` `l2_penalty = (lam / 2) * lab.sum(w ** 2)` —— L2 带 ½。
- `:81-91` `group_l1_penalty = lam * Σ sqrt(Σ w²)` —— 组 L1 不带 ½（凸侧正则）。

### 2.2 归一化因子 `scnn/private/models/model.py`
- `:68-69` `_scaling(y, scaling)`：`scaling * self.c if scaling is not None else len(y)`。
- `:225` `Model.objective` 调 `_objective(..., scaling=y.shape[0])` ⇒ 凸路径分母为 n·c；`:228` 再加 `regularizer.penalty(w)`。
- Figure 1 标签被整形为 `(n, 1)`（`src/scaffold/datasets.py:113`），故 c = 1，n·c = n。

### 2.3 凸 MLP `scnn/private/models/convex/convex_mlp.py`
- `:100-122` `_objective`：`squared_error(...) / (2 * self._scaling(y, scaling))` ⇒ **SSE/(2n)**。
- `:147-149` `_grad`：`self._gradient(...) / self._scaling(y, scaling)` ⇒ 梯度为 Xᵀr/n，与 SSE/(2n) 自洽。

### 2.4 增广拉格朗日 `scnn/private/models/convex/al/al_mlp.py`
- `:192-194` `_objective`：`squared_error(...) / (2 * self._scaling(y, scaling))` ⇒ **SSE/(2n)**；`:196` 再加拉格朗日罚项。
- `:263-264` `lagrangian` 同样是 SSE/(2n)。
- `:47` `self.delta = delta / self.n`；`:122-126` 罚项 `delta * Σ max(gap + μ, 0)² / 2` ⇒ 罚项也按 ½·(1/n) 缩放，与数据项同一约定。
- Figure 1 凸组用 `al_mlp` + `group_l1`（`scripts/exp_configs/figure_1.py:42-56`）。

### 2.5 L2 正则 `scnn/private/models/regularizers/l2.py`
- `:12-15` docstring `f(w) = (lambda/2) * ||w||_2^2`；`:24` `penalty` 调 `l2_penalty`（带 ½）；`:39` `grad = lam * w`，与 ½ 自洽。
- Figure 1 SGD 组用 `l2`，λ = 1e-4（`scripts/exp_configs/figure_1.py:10,67-70`）。

### 2.6 Torch 封装 `scnn/private/models/non_convex/torch/sequential_wrapper.py`
- `:25` 构造参数默认 `loss_fn=loss_fns.squared_error`（纯 SSE）。
- `:64-66` 注释 “hard-code squared loss with weight decay”；`obj = self.loss_fn(...) / self._scaling(y, scaling)`，`objective()` 的 `scaling` 默认 None ⇒ `_scaling` 返回 `len(y)` = n ⇒ **上游默认 SSE/n**（无 ½）。
- `:68-74` 逐层加 `penalty`（L2 即 λ/2·‖·‖²）。
- `:105` `grad()` 对同一 `objective` 反传 ⇒ 梯度与 objective 约定一致。

### 2.7 本仓库 `src/scaffold/torch_models.py`
- 上游原版（提交 `5833349`）`:82-83`：`SequentialWrapper(*torch_layers, loss_fn=loss_fns.squared_error, ...)` ⇒ SSE/n。
- 复现提交 `d987758`（HEAD）：新增 `:24-26` `half_squared_error = 0.5 * squared_error`，`:87-88` **硬编码** `loss_fn=half_squared_error` ⇒ SSE/(2n)。
- 当前工作区（未提交改动）：`:86-95` 改为读 `model_config.get("loss", "half_squared_error")`，`"squared_error"` 作为敏感性臂，其他值报错；`:98-100` 传入封装。默认值仍是 SSE/(2n)。

### 2.8 配置
- `scripts/exp_configs/figure_1.py:60-71` `torch_relu_mlp` 不含任何损失键 ⇒ 走默认（当前 = SSE/(2n)）。
- `scripts/exp_configs/figure_1_cpu.py:9` 设置 `exp["model"]["loss_convention"] = "half_squared_error"`——**全仓库无任何代码读取 `loss_convention`**（`grep` 仅此一处命中；读取方用的是 `"loss"`，见 2.7）。见 R2。
- `scripts/exp_configs/figure_1.py:73-80` SGD：`step_size 10`、`batch_size 0.1`、`max_epochs 1000`、`term_criterion grad_norm`、步长每 100 epoch 减半。

### 2.9 报告用指标（不影响训练，但影响读表）
- `scnn/private/metrics.py:226-230` `squared_error` 指标 = SSE/n（**无 ½**）——第三种口径，仅用于报告。
- `scnn/private/metrics.py:231-234` `grad_norm` 指标 = `lab.sum(grad ** 2)` = **‖g‖²**，不是 ‖g‖。CSV 列 `train_gradient_norm_metric` 来自它（`reproduction/summarize_stage2.py:75`）。

## 3. 冻结规则

1. SGD 侧目标：SSE/(2n) + λ/2·Σ‖W_ℓ‖²；凸/AL 侧：SSE/(2n) + λ·Σ‖wᵢ‖（pyscnn 原样）。
2. 所有新配置显式写 `model["loss"] = "half_squared_error"`（真正被读取的键），不写 `loss_convention`。
3. SSE/n 只作为显式标注的敏感性臂（`model["loss"] = "squared_error"`），不得与凸目标同表比较绝对值。
4. 读表时：`objective` 列是 SSE/(2n) 口径；`squared_error` 列是 SSE/n 口径；`grad_norm` 列是 ‖g‖²。

## 4. 风险登记

| # | 风险 | 证据 | 影响 | 建议 |
|---|---|---|---|---|
| R1 | **½ 全局硬编码/全局默认** | HEAD `torch_models.py:87-88`；工作区 `:89` 默认 `half_squared_error` | 改变的是所有 Torch 实验（不止图 1；`torch_mlp` 还出现在 `scripts/exp_configs/figure_4.py`、`table_3_final.py`、`table_3_gs.py`、`table_4_cifar_baselines.py`、`defaults.py`），与上游作者代码（SSE/n）的行为不同；相当于问题本身变了（见 §1），也等效把 SGD 步长减半。作者原论文数字若由 SSE/n 跑出，我们的 SGD 结果在定义上与之不同 | 报告中显式声明“偏离上游：SSE/n→SSE/(2n)”；工作区改动需提交，确保 HEAD 与运行时一致 |
| R2 | **`loss_convention` 死键** | `figure_1_cpu.py:9` 写入；`torch_models.py:89` 只读 `"loss"` | 读配置的人会以为它在控制约定；若默认值将来改回 SSE/n，此配置会静默跑错约定。死键也进入配置哈希（`experiment_utils/configs.py:15-33` 对全部键做 md5），使 `figure_1_cpu` 与 `figure_1` 的运行 ID 不同 | 改成 `"loss"` 或删除；在 `get_torch_mlp` 里对未知键报错 |
| R3 | **pyscnn 未锁提交** | `pyproject.toml:33` `pyscnn @ git+https://...scnn#egg=pyscnn`（无 `@commit`）；实际装的是 `9150402c98e68dc3555564d2747b02b74b82e86f`（`pyscnn-0.0.10.dist-info/direct_url.json`；`reproduction/requirements-win-cpu.lock.txt:29` 已锁同一提交） | 按 `pyproject.toml` 重装会拿到 scnn 最新 main，上述所有行号/约定可能变化 | 以 lock 文件为准；在 `pyproject.toml` 写死 `@9150402c…` |
| R4 | **梯度判据 ‖g‖ vs ‖g‖²** | `scnn/private/methods/termination_criteria.py:150` `lab.sum(grad ** 2) <= self.tol`；`src/scaffold/termination_criteria.py:14,26-27` `TOL = 1e-6` | 实际停止条件是 ‖g‖² ≤ 1e-6，即 **‖g‖ ≤ 1e-3**。若论文/读者理解为 ‖g‖ ≤ 1e-6，则判据松 1000 倍（范数意义）。10 个 SGD 种子均在 112–203 epoch 因此判据停止（‖g‖² ≈ 5.9e-7–1.0e-6），4 个次优种子停得最早（112–117）。另外 ½ 约定使梯度也减半，同一 tol 下比 SSE/n 更早停 | 报告与表头统一写“‖g‖²”；若要排除“停早导致次优”，可另跑更紧 tol（属新跑，不在 E0′） |
| R5 | 多分类时两侧分母不同（图 1 不受影响） | `model.py:225` 凸侧 scaling = n·c；`sequential_wrapper.py:66` Torch 侧 scaling = None → n | c > 1 的数据集上，凸侧是 SSE/(2nc)，Torch 侧是 SSE/(2n)，目标值差 c 倍 | 图 6/UCI 多分类比较前单独核对 |
| R6 | docstring 与代码不符 | `loss_functions.py:16` 写 ½，`:21-22` 无 ½ | 容易误判“基础函数已含 ½”而重复乘 ½ | 以代码为准；本文件已按代码判定 |
