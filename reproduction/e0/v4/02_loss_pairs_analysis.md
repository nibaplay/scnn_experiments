# E0 v4 · 独立复算与失败模式判定

执行者：lead（实现子代理）。本文是我**从原始 metrics 重新分析**的结果，不是对 GPT 报告的复述。
输入只读：`results/e0_loss_pairs_gpt/e0_loss_pairs_gpt/*/`（20 个 run）、`src/scaffold/*`、`.venv311/Lib/site-packages/scnn/**`、`reproduction/e0/gpt/*`、`reproduction/artifacts/figure1_full_metrics.csv`。
产物全部写在 `reproduction/e0/v4/`。未跑训练、未装依赖、未碰 `results/e0_loss_pairs`、`reproduction/e0/01-03`（本仓库无该目录）、`reproduction/e0/claude|gpt`。

## 1. 结论摘要

- **20/20 覆盖**：10 seeds × {half_squared_error, squared_error}，全部有 config/metrics/return_value。
- **half（SSE/(2n)）**：**10/10 success**；按统一目标 SSE/(2n)+L2 判，**4/10 次优** = **650 / 656 / 657 / 658**（比最佳 half 高 42.8%–43.9%，训练准确率均 99.6%）。
- **full（SSE/n）**：**0/10 success，10/10 发散**（650–659 全部），在 4–9 个记录点内出现 NaN / +Inf / 1e16–1e17。
- 最佳 half 统一目标 = **0.004850597120821476**（seed 654）。
- 论文的「9 收敛 + 1 发散」在**两个臂里都没有出现**：half 是 10 收敛（含 4 次优），full 是 10 发散。

## 2. 口径证据（train_squared_error = SSE/n，不是原始 SSE）

统一目标定义为 **SSE/(2n) + L2**，其中 L2 = (λ/2)·‖w‖²。证据分两层，先代码、后数值，均是我从安装的 SCNN 源码逐行读出，不是照抄 GPT。

### 2.1 代码证据

| 事实 | 出处 | 说明 |
|---|---|---|
| `train_squared_error` 记录的是 `squared_error(model(X), y) / y.shape[0]` | `scnn/private/metrics.py:226-230` | 即 **SSE / n**，除的是训练样本数 n |
| `squared_error(preds, y)` 返回 `lab.sum((y-preds)**2)` | `scnn/private/loss_functions.py:13-22` | **原始 SSE**（注意 docstring 写的是 1/2·‖·‖²，但代码没有 1/2、也没有 /n） |
| `half_squared_error = 0.5 * squared_error` | `src/scaffold/torch_models.py:24-26` | 论文口径的 half |
| torch 目标 = `loss_fn(f(X), y) / self._scaling(y)` | `scnn/private/models/non_convex/torch/sequential_wrapper.py:66` | 目标也除以 n |
| `_scaling(y)` 在 scaling=None 时返回 `len(y)` = n | `scnn/private/models/model.py:68-69` | 所以 objective(half)=SSE/(2n)+L2，objective(full)=SSE/n+L2 |
| L2 惩罚 = `(lam/2)*sum(w**2)` | `regularizers/l2.py:24` → `loss_functions.l2_penalty`（`loss_functions.py:75-78`） | L2 项 |

因此：`train_squared_error` 指标**已经是 SSE/n**。half 臂的统一目标就是记录的 objective；full 臂的统一目标 = objective − 0.5·train_squared_error。

### 2.2 数值证据（从记录值反推，10/10 通过）

在每个 seed 的**同一初始化点**上，half 与 full 的数据 X、y 相同（data_seed=951 固定、unitize_columns 无随机），因此应满足：

1. `obj_full[0] − obj_half[0] == 0.5 · train_squared_error[0]`（数据项 2:1）；
2. `obj_half[0] − 0.5·sse[0] == obj_full[0] − 1.0·sse[0]`（两侧解出的 L2 相等）。

若 `train_squared_error` 是**原始 SSE**，第 1 条会差 250 倍、第 2 条会差 ~‖SSE‖/2 量级，必然失败。实测两条全部通过（详见 `analyze.py` 的 `verify_metric_semantics`，10/10 PASS）：

```
seed  obj_half[0]  obj_full[0]   sse[0]     full-half   0.5*sse[0]   L2(half)     L2(full)
650   0.5007463    0.9998233     0.9981540  0.4990770   0.4990770    0.00166923   0.00166923
654   0.5006500    0.9996130     0.9979251  0.4989625   0.4989625    0.00168738   0.00168741
…
```

以 seed 650 为例：`obj_full[0] − obj_half[0] = 0.9998233 − 0.5007463 = 0.4990770`，恰等于 `0.5 × 0.9981540`；两侧 L2 都是 `0.00166923`。这只有 `train_squared_error = SSE/n` 才成立。

> 注：654–659 的 L2(half) 与 L2(full) 有 ~2e-5 相对差的微小不一致（见第 5 节运行间差异），远小于本判据的判别量级，不影响口径结论。

## 3. 逐种子结果（统一目标 = SSE/(2n)+L2）

| seed | half 状态 | half 统一目标 | gap vs 最佳 | half train acc | half grad_norm | half 记录点 | full 状态 | full 统一目标 | full 记录点 |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| 650 | 次优 | 0.006944988 | 43.18% | 99.60% | 9.93e-07 | 115 | 发散 | 3690.2266 | 5 |
| 651 | 成功 | 0.005041081 | 3.93% | 100% | 8.62e-07 | 128 | 发散 | NaN | 7 |
| 652 | 成功 | 0.004985685 | 2.78% | 100% | 5.89e-07 | 203 | 发散 | NaN | 6 |
| 653 | 成功 | 0.005072909 | 4.58% | 100% | 9.38e-07 | 113 | 发散 | NaN | 7 |
| 654 | 成功 | 0.004850597 | 0.00% | 100% | 5.69e-07 | 204 | 发散 | NaN | 7 |
| 655 | 成功 | 0.005038092 | 3.87% | 100% | 8.50e-07 | 123 | 发散 | NaN | 7 |
| 656 | 次优 | 0.006926557 | 42.80% | 99.60% | 9.87e-07 | 116 | 发散 | +Inf | 7 |
| 657 | 次优 | 0.006981058 | 43.92% | 99.60% | 8.80e-07 | 113 | 发散 | 5.957e16 | 4 |
| 658 | 次优 | 0.006974436 | 43.79% | 99.60% | 8.06e-07 | 114 | 发散 | NaN | 9 |
| 659 | 成功 | 0.005020849 | 3.51% | 100% | 9.96e-07 | 132 | 发散 | 1.516e17 | 6 |

完整字段（含 layer_seed、lr、λ、epochs、test acc、regularizer、grad_norm 等）见 `02_loss_pairs_analysis.csv`。

**口径说明**：
- `success` 读 `return_value.pkl` 的 `success`（torch_loop 的 grad_norm 终止准则 tol=1e-6 满足即 True）。
- `发散` 用我自己的判据：`success=False` **且** 记录目标非有限或超过初始值的 1000 倍（对应 `torch_loop.py:170-174` 的 `objective > 1000*f0 or torch.isnan(objective)`）。与 GPT 的「任意记录点 blow-up」判据在本数据上结果一致（10/10）。
- `记录点` = `len(train_objective)`，含初始点，即 epochs+1。

## 4. 失败模式分类

| 模式 | half (SSE/(2n)) | full (SSE/n) | 说明 |
|---:|---:|---:|---|
| 收敛到次优驻点 | 4/10 | 0/10 | 650/656/657/658；train acc 99.6%；目标高 42.8%–43.9% |
| 收敛到好点 | 6/10 | 0/10 | train acc 100%；gap 0–4.6% |
| 发散 | 0/10 | 10/10 | 4–9 记录点内 NaN/+Inf/1e16–1e17 |
| 论文「9 收敛 + 1 发散」 | 未出现 | 未出现 | 两臂都不是 9+1 |

结论：**4/10 次优集合（650/656/657/658）稳定**，与 GPT、旧 E0、图 1 审计的分簇一致；**SSE/n 在 lr=10 下是 10/10 发散而非 1/10**。

## 5. 运行间差异

1. **half/full 初始化并非逐位一致（对部分 seed）**：初始 SSE/n 在 10 个 seed 上 bit 级相同，但初始 L2 在 **654–659** 上有 ~2e-5 相对差（650–653 完全一致）。这来自 `get_torch_mlp` 中**未显式播种的输出层 `torch.nn.Linear`**（隐藏层用 `manual_seed(layer_seed)` 是确定的；输出层吃全局 torch RNG）。对 dead-ReLU 单元，输出权重的差异只改 ‖w‖²、不改预测，所以「SSE 同、L2 异」。量级 ~2e-5，不改变任何分类。
2. **对图 1 已发布审计**：seed 653 的 half 目标从图 1 的 0.004848803 变为 0.005072909（**+4.62%**）；其余 9 个 seed 最大绝对相对差 **0.196%**。4/10 分簇不变，但单种子绝对值不逐位可复现（SGD 轨迹对 batch 顺序/float32 累加敏感，653 处在好点簇边界）。数据本身确定（data_seed=951 + 无随机 unitize），故差异不在数据。
3. **对旧 E0**：20/20 个 raw objective 数值与旧 CSV 相同（NaN 同类）；差异只在下文的 full 统一目标口径。

以上我均未重跑训练，故「逐位差异的确切来源」我给出的是基于代码的可信机制（未播种输出层 + 轨迹敏感），并明确标注为推断，不假装已定位到某一行。

## 6. 决策

1. **冻结 SSE/(2n)**（即 `half_squared_error` = `0.5·SSE/n`）作为本机统一比较口径；`squared_error` 只保留为敏感性对照，不进主表。
2. **不追 1/10 发散**：20 组已证明改损失约定得到的是 10/10 发散，不是论文的 1/10；继续换 seed/网格是在无判据下烧机时，应先与导师确认。
3. 若导师坚持追，**最小臂 = SSE/n × lr∈{5, 1} × 10 seeds**（20 组，几分钟），只回答「更小步长能否让 SSE/n 收敛到次优点」，不扩大到 60 组。

## 7. 与 GPT 报告的对照

**同意（且我独立复算确认）**：
- 4/10 次优 = 650/656/657/658；full 10/10 发散；最佳 half = 0.0048505971。
- `train_squared_error` 已经是 SSE/n；统一目标 = SSE/(2n)+L2。
- half 臂统一目标 = 记录值；full 臂 = objective − 0.5·train_squared_error。

**「旧 E0 把已经 SSE/n 的 train_squared_error 又除了一次 n」——成立，我已独立验证**：
旧 `reproduction/e0/analyze_loss_pairs.py:58-60` 写的是 `data_half = 0.5*sse/N_TRAIN`、`data_full = sse/N_TRAIN`（`N_TRAIN=250`），而 `sse` 已经是 SSE/n，于是又除了 250。以 seed 650 full 为例：旧 CSV 的 `unified_objective_half_sq = 7365.396044921875`，正好等于 `7380.15576171875 − 0.5×7379.8583984375/250`；正确值应为 `7380.15576171875 − 0.5×7379.8583984375 = 3690.2265625`。
**影响范围**：只有旧 CSV 里 **full 臂的 `unified_objective_half_sq` 列**（有限值被抬高，如 7365.4 vs 3690.2、1.189e17 vs 5.957e16、3.025e17 vs 1.516e17）。**不影响**：half 臂统一目标（= objective，天然正确）、half 的 4/10 次优分类、full 的 10/10 发散计数（旧判据里 `success=False` 已足够判发散）。

**方法差异（非错误）**：
- GPT 用 `check_loss_scaling.py` 现场重建模型验证 2:1；我改用**记录值恒等式**（`obj_full−obj_half == 0.5·sse`、两侧 L2 相等）验证口径，并用代码行 + 全精度数值双重证据。
- 发散判据：GPT 查「任意记录点」blow-up，我查「末值」blow-up + 非有限；本数据结果一致（10/10）。

**未发现 GPT 结论层面的错误**。唯一可补充的是我在第 5 节定位到「未播种输出层」这一初始化不确定源（GPT 写的是『未定位跨运行差异的原因』）。

## 8. 复现

```powershell
.\.venv311\Scripts\python.exe .\reproduction\e0\v4\analyze.py
```

产物：`reproduction/e0/v4/analyze.py`、`reproduction/e0/v4/02_loss_pairs_analysis.csv`、`reproduction/e0/v4/02_loss_pairs_analysis.md`。
