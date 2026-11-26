"""Export trusted local experiment outputs to portable CSV/JSON/plots/report."""
from pathlib import Path
import csv
import html
import json
import math
import pickle
import platform
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reproduction/artifacts"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {"test": 10, "test_final_cpu": 2, "figure_1_cpu": 5}
rows, traces = [], []

def number(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    return float(arr) if arr.size == 1 else arr.tolist()

def last(metrics, key):
    values = metrics.get(key, [])
    return number(values[-1]) if len(values) else None

for group, expected in GROUPS.items():
    paths = sorted((ROOT / "results" / group).glob("*/config.json"))
    if len(paths) != expected:
        raise RuntimeError(f"{group}: expected {expected} completed configurations, found {len(paths)}")
    for path in paths:
        config = json.loads(path.read_text())
        # These pickle files were produced locally by our own experiment runs.
        metrics = pickle.loads((path.parent / "metrics.pkl").read_bytes())
        status = pickle.loads((path.parent / "return_value.pkl").read_bytes())
        active = bool(config.get("active_set"))
        model = config["model"]["name"]
        label = (f"SGD seed {config['seed']}" if model == "torch_mlp" else
                 "C-ReLU active set" if active else
                 "C-ReLU sampled" if model == "al_mlp" else "Gated ReLU")
        row = {
            "experiment": group, "run_id": path.parent.name, "label": label,
            "model": model, "lambda": config["model"]["regularizer"]["lambda"],
            "seed": config["seed"], "active_set": active,
            "patterns_requested": config["model"].get("sign_patterns", {}).get("n_samples"),
            "success": bool(status.get("success")),
            "objective": last(metrics, "train_objective"),
            "train_accuracy": last(metrics, "train_nc_accuracy" if model != "torch_mlp" else "train_accuracy"),
            "evaluation_accuracy": last(metrics, "test_nc_accuracy" if model != "torch_mlp" else "test_accuracy"),
            "evaluation_split": "validation" if group == "test" else "test",
            "gradient_norm_metric": last(metrics, "train_grad_norm"),
            "constraint_gap": last(metrics, "train_constraint_gaps"),
            "group_sparsity": last(metrics, "group_sparsity"),
            "optimization_seconds": float(np.asarray(metrics.get("time", [])).sum()),
            "iterations_or_epochs": status.get("total_inner_iterations", status.get("iterations", status.get("epochs"))),
        }
        for key in ["objective", "train_accuracy", "evaluation_accuracy", "gradient_norm_metric", "constraint_gap"]:
            if row[key] is not None and not math.isfinite(row[key]):
                raise RuntimeError(f"Nonfinite final metric in {path}: {key}")
        rows.append(row)
        traces.append({"summary": row, "config": config, "exit_status": status,
                       "metrics": {k: [number(v) for v in values] for k, values in metrics.items()}})
import lab
from scaffold.datasets import load_dataset
lab.set_backend("numpy")
lab.set_device("cpu")
lab.set_dtype("float64")
train, held_out = load_dataset({"name": "breast-cancer", "split_seed": 1995, "use_valid": False})
classes, counts = np.unique(train[1], return_counts=True)
majority = classes[np.argmax(counts)]
baseline = {"rule": "predict_training_majority_class", "train_n": len(train[1]),
            "test_n": len(held_out[1]), "predicted_class": float(majority),
            "test_correct": int(np.sum(held_out[1] == majority)),
            "test_accuracy": float(np.mean(held_out[1] == majority))}
(OUT / "majority_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
for selected in [r for r in rows if r["experiment"] == "test_final_cpu"]:
    validation = [r for r in rows if r["experiment"] == "test" and r["model"] == selected["model"]]
    best = sorted(validation, key=lambda r: (-r["evaluation_accuracy"], r["lambda"]))[0]
    assert selected["lambda"] == best["lambda"], "Held-out parameters must follow validation selection"

rows.sort(key=lambda r: (r["experiment"], r["model"], r["lambda"], r["seed"], r["active_set"]))
with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(OUT / "metrics_and_configs.json").write_text(json.dumps(traces, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
colors = {"Gated ReLU": "#2878B5", "C-ReLU sampled": "#DF6A32"}
fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), constrained_layout=True)
for model, label in [("convex_mlp", "Gated ReLU"), ("al_mlp", "C-ReLU sampled")]:
    data = sorted([r for r in rows if r["experiment"] == "test" and r["model"] == model], key=lambda r: r["lambda"])
    x = [r["lambda"] for r in data]
    axes[0].semilogx(x, [100*r["train_accuracy"] for r in data], "o--", color=colors[label], alpha=.5, label=label+" train")
    axes[0].semilogx(x, [100*r["evaluation_accuracy"] for r in data], "s-", color=colors[label], label=label+" validation")
    axes[1].semilogx(x, [100*r["group_sparsity"] for r in data], "o-", color=colors[label], label=label)
    axes[2].loglog(x, [max(r["optimization_seconds"],1e-6) for r in data], "o-", color=colors[label], label=label)
for ax in axes:
    ax.set_xlabel("Regularization lambda")
    ax.grid(alpha=.2)
axes[0].set_ylabel("Accuracy (%)"); axes[0].set_ylim(-3, 103); axes[0].legend(fontsize=8)
axes[1].set_ylabel("Zero groups (%)"); axes[1].legend(fontsize=8)
axes[2].set_ylabel("Optimization time (seconds)"); axes[2].legend(fontsize=8)
fig.suptitle("Official test sweep | breast-cancer | 184 train / 45 validation / 57 held out", fontsize=13)
fig.savefig(OUT / "uci_validation.png", dpi=165);plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), constrained_layout=True)
synthetic = sorted([t for t in traces if t["summary"]["experiment"] == "figure_1_cpu"], key=lambda t: t["summary"]["label"])
palette = {t["summary"]["label"]: plt.get_cmap("tab10")(i) for i, t in enumerate(synthetic)}
for trace in synthetic:
    r, m = trace["summary"], trace["metrics"]
    time = np.cumsum(m["time"])
    style = "--" if r["model"] == "torch_mlp" else "-"
    label = r["label"]
    obj_key = "train_nc_objective" if r["model"] != "torch_mlp" else "train_objective"
    acc_key = "train_nc_accuracy" if r["model"] != "torch_mlp" else "train_accuracy"
    for ax, key, mult in [(axes[0,0], obj_key, 1), (axes[0,1], acc_key, 100), (axes[1,0], "train_grad_norm", 1)]:
        vals = np.asarray(m[key]); size = min(len(time),len(vals))
        ax.plot(time[:size], vals[:size]*mult, style, label=label, color=palette[label], linewidth=1.5)
for ax in [axes[0,0],axes[0,1],axes[1,0]]:
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("Logged optimization phase time (seconds, symlog)");ax.grid(alpha=.2)
axes[0,0].set_yscale("log");axes[0,0].set_ylabel("Regularized objective in ReLU form")
axes[0,0].legend(fontsize=8)
axes[0,1].set_ylabel("Training accuracy (%)");axes[0,1].set_ylim(40,102)
axes[1,0].set_yscale("log");axes[1,0].set_ylabel("Recorded gradient norm metric")
labels = [t["summary"]["label"].replace(" ","\n",1) for t in synthetic]
vals = [100*t["summary"]["evaluation_accuracy"] for t in synthetic]
axes[1,1].bar(range(len(vals)),vals,color=[palette[t["summary"]["label"]] for t in synthetic])
axes[1,1].set_xticks(range(len(vals)),labels,fontsize=8);axes[1,1].set_ylim(75,100);axes[1,1].set_ylabel("Held-out test accuracy (%)")
for i,v in enumerate(vals):axes[1,1].text(i,v+.6,f"{v:.1f}",ha="center",fontsize=9)
fig.suptitle("Figure 1 CPU subset | original data dimensions | 3 SGD seeds",fontsize=14)
fig.supxlabel("Active-set curves show the final convex phase only; discovery time is excluded. Timings are descriptive.",fontsize=9)
fig.savefig(OUT / "synthetic_cpu.png", dpi=165);plt.close(fig)

header = ["Experiment", "Model", "lambda", "Train", "Evaluation", "Split", "Converged"]
def table_items():
    for r in rows:
        yield [r["experiment"],r["label"],f"{r['lambda']:g}",f"{100*r['train_accuracy']:.2f}%",f"{100*r['evaluation_accuracy']:.2f}%",r["evaluation_split"],str(r["success"])]
md = ["# 本机复现实验结果", "", "运行日期：2026-11-26。共 17 组正式记录；原始探索失败输出另行保留。", "",
      "这是官方小测试和图 1 的 CPU 子集，不是论文全部实验的完整复现。", "",
      "| " + " | ".join(header) + " |", "|" + "---|"*len(header)]
for values in table_items():md.append("| " + " | ".join(values) + " |")
md += ["", "## 如何解释", "",
       f"- 多数类基线：仅根据 229 个训练标签选择多数类 -1，在留出集得到 {baseline['test_correct']}/{baseline['test_n']}={100*baseline['test_accuracy']:.2f}%。两种模型本次测试分数均低于该基线，不能声称分类性能优越。",
       "- test 使用 184 个训练样本、45 个验证样本；57 个测试样本没有参与该阶段选参。",
       "- test_final_cpu 按验证准确率为两种模型分别选择 lambda，再使用 229 个样本重新训练，报告 57 个留出样本的测试结果。",
       "- 数据来自格式匹配且经三个镜像校验一致的预处理集合，尚未证明与作者实际使用的副本完全相同；预处理特征已在源文件中编码和缩放。",
       "- lambda=0.1 时权重全零；库采用 sign(0)=0，而标签为 -1/+1，因此记录的准确率为 0。它表示退化解，不是程序没运行。",
       "- 图 1 子集保留 n=250、n_test=250、d=50、真实隐藏单元 100、lambda=1e-4；用 CPU，随机凸模型只采样 500 个模式，SGD 仅运行 3 个种子。",
       "- active set 会先训练 SGD 收集激活模式，再优化凸模型；图中和 CSV 的其时间只包含最后的凸优化阶段，不能据此声称端到端更快。",
       "- success=True 只表示满足代码停止条件；随机模式子集的最优值不自动等于所有激活模式下的全局最优值。",
       "- 不同模型的参数化、模式数量和正则项有区别，不能只按目标函数数字直接给所有模型排序。", "",
       "![验证集结果](artifacts/uci_validation.png)", "", "![合成数据结果](artifacts/synthetic_cpu.png)", ""]
(ROOT / "reproduction/实验结果.md").write_text("\n".join(md), encoding="utf-8")
trs = "".join("<tr>"+"".join("<td>"+html.escape(v)+"</td>" for v in vs)+"</tr>" for vs in table_items())
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>凸 ReLU 网络实验结果</title><style>body{max-width:1140px;margin:36px auto;padding:0 24px;font:16px/1.7 'Microsoft YaHei',sans-serif;color:#182230;background:#f7f9fc}h1{font-size:32px}p{max-width:950px}img{width:100%;background:white;border-radius:12px;margin:16px 0}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:9px 12px;border-bottom:1px solid #e0e6ee;text-align:left}th{background:#eaf0f8}.note{padding:16px;background:#eaf0f8;border-radius:9px}</style><h1>凸 ReLU 网络：本机复现结果</h1><p>2026-11-26 · 官方测试 10 组 + 留出评估 2 组 + 合成数据 5 组</p><p class="note">当前结果属于小实验与图 1 的 CPU 子集。数据来源、CPU 适配、损失函数缩放修复和活动集时间口径均已记录在中文说明中。</p><h2>乳腺癌数据：验证集与稀疏性</h2><img src="uci_validation.png"><h2>图 1 的 CPU 子集</h2><img src="synthetic_cpu.png"><p>活动集曲线仅包含最后的凸求解阶段，未计入前置 SGD 发现模式的时间。请勿把该时间作为端到端速度比较。</p><p class="note">独立测试集：Gated ReLU 37/57=64.91%，C-ReLU 39/57=68.42%；训练集多数类基线为 41/57=71.93%。本次两种模型均未超过基线。</p><h2>全部正式记录</h2><div style="overflow:auto"><table><thead><tr>"""+"".join("<th>"+x+"</th>" for x in header)+"</tr></thead><tbody>"+trs+"</tbody></table></div><p>可读原始记录：metrics.csv、metrics_and_configs.json。详细解释见上一级目录的实验结果.md与研究资料与实验讲解.md。</p></html>"
(OUT / "实验结果.html").write_text(page, encoding="utf-8")
print(f"Exported {len(rows)} records, 2 figures and an offline HTML report to {OUT}")
print("All solver success flags:", all(r["success"] for r in rows))
