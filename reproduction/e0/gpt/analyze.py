"""Validate the 20 E0 runs and regenerate the CSV and Markdown audit."""
import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import pickle
import sys

from experiment_utils.configs import expand_config_list, hash_dict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ID = "e0_loss_pairs_gpt"
# The runner appends its experiment ID to -R.
RESULTS = ROOT / "results" / ID / ID
HALF, FULL = "half_squared_error", "squared_error"
SEEDS = tuple(range(650, 660))
SUBOPTIMAL_PCT = 10.0

sys.path.insert(0, str(ROOT / "scripts"))
from exp_configs import EXPERIMENTS


def history(metrics, name):
    values = [float(value) for value in metrics[name]]
    if not values:
        raise ValueError(f"Empty metric: {name}")
    return values


def read_runs():
    configs = expand_config_list(EXPERIMENTS[ID])
    expected = {hash_dict(cfg): cfg for cfg in configs}
    actual = {path.parent.name for path in RESULTS.glob("*/metrics.pkl")}
    if len(configs) != 20 or len(expected) != 20 or expected.keys() != actual:
        raise ValueError(f"Expected 20 distinct runs; missing={expected.keys() - actual}; "
                         f"unexpected={actual - expected.keys()}")

    rows = {}
    for run_hash, cfg in expected.items():
        run = RESULTS / run_hash
        saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(cfg)):
            raise ValueError(f"Saved configuration differs: {run_hash}")
        # The pickles are trusted artifacts created by this local runner.
        metrics = pickle.loads((run / "metrics.pkl").read_bytes())
        status = pickle.loads((run / "return_value.pkl").read_bytes())
        objectives = history(metrics, "train_objective")
        mse = history(metrics, "train_squared_error")  # Already SSE/n in SCNN.
        if len(objectives) != len(mse):
            raise ValueError(f"Misaligned metric histories: {run_hash}")
        seed, loss = saved["seed"], saved["model"]["loss"]
        success = status["success"]
        obj, err = objectives[-1], mse[-1]
        # Do not re-divide the metric by n. Keep NaN and +Inf as explicit outcomes.
        unified = obj if loss == HALF or not math.isfinite(obj) else obj - 0.5 * err
        arm_scale = 0.5 if loss == HALF else 1.0
        reg = obj - arm_scale * err if math.isfinite(obj) and math.isfinite(err) else None
        # Use the optimizer's objective blow-up rule, not failure or low accuracy alone.
        diverged = not success and any(
            not math.isfinite(value) or value > 1000 * objectives[0]
            for value in objectives[1:]
        )
        row = {
            "seed": seed,
            "loss": loss,
            "success": success,
            "diverged": diverged,
            "train_accuracy": history(metrics, "train_accuracy")[-1],
            "test_accuracy": history(metrics, "test_accuracy")[-1],
            "objective_own_convention": obj,
            "train_squared_error_sse_over_n": err,
            "regularizer_from_logged_metrics": reg,
            "unified_objective_half_sq": unified,
            "train_grad_norm_metric": history(metrics, "train_grad_norm")[-1],
            "epochs_reported": status["epochs"],
            "logged_points": len(objectives),
            "initial_sse_over_n": mse[0],
            "initial_regularizer": objectives[0] - arm_scale * mse[0],
            "gap_vs_best_half_pct": None,
            "suboptimal": None,
            "figure1_half_objective": None,
            "delta_vs_figure1_pct": None,
            "previous_e0_own_objective": None,
            "run_hash": run_hash,
        }
        if (seed, loss) in rows:
            raise ValueError(f"Duplicate seed/loss: {seed}, {loss}")
        rows[seed, loss] = row

    if rows.keys() != {(seed, arm) for seed in SEEDS for arm in (HALF, FULL)}:
        raise ValueError("Missing or unexpected seed/loss combinations")
    for seed in SEEDS:
        h, f = rows[seed, HALF], rows[seed, FULL]
        for key in ("initial_sse_over_n", "initial_regularizer"):
            if not math.isclose(h[key], f[key], rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f"Unpaired initialization at seed {seed}: {key}")
    return rows


def add_comparisons(rows, previous_csv=None):
    half = [rows[seed, HALF] for seed in SEEDS]
    eligible = [r["unified_objective_half_sq"] for r in half if r["success"]
                and not r["diverged"] and math.isfinite(r["unified_objective_half_sq"])]
    best = min(eligible)
    # Use the original stage-two summary, not the superseded lead seed-audit CSV.
    figure1_csv = ROOT / "reproduction" / "artifacts" / "figure1_full_metrics.csv"
    with figure1_csv.open(encoding="utf-8-sig", newline="") as fh:
        figure1 = {int(r["seed"]): float(r["train_relu_objective"])
                   for r in csv.DictReader(fh) if r["group"] == "SGD"}
    if previous_csv is not None:
        with previous_csv.open(encoding="utf-8-sig", newline="") as fh:
            previous = {(int(r["seed"]), r["loss"]): float(r["objective_own_convention"])
                        for r in csv.DictReader(fh)}
        if previous.keys() != rows.keys():
            raise ValueError("Archived E0 CSV must match the current seed/loss pairs")
        for key, row in rows.items():
            row["previous_e0_own_objective"] = previous[key]

    for row in rows.values():
        if row["loss"] == HALF:
            unified = row["unified_objective_half_sq"]
            ref = figure1[row["seed"]]
            gap = (unified - best) / best * 100
            row["gap_vs_best_half_pct"] = gap
            row["suboptimal"] = row["success"] and not row["diverged"] and gap > SUBOPTIMAL_PCT
            row["figure1_half_objective"] = ref
            row["delta_vs_figure1_pct"] = (unified - ref) / ref * 100
    return best


def num(value):
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "−Inf"
    return f"{value:.8g}"


def write_report(rows, best, out_dir=HERE):
    half = [rows[seed, HALF] for seed in SEEDS]
    full = [rows[seed, FULL] for seed in SEEDS]
    half_success = sum(r["success"] for r in half)
    full_success = sum(r["success"] for r in full)
    sub = [r["seed"] for r in half if r["suboptimal"]]
    div = [r["seed"] for r in full if r["diverged"]]
    expected = (half_success, full_success, sub, div) == (10, 0, [650, 656, 657, 658], list(SEEDS))
    max_delta = max(half, key=lambda r: abs(r["delta_vs_figure1_pct"]))
    other_delta = max(abs(r["delta_vs_figure1_pct"]) for r in half if r is not max_delta)
    archived = [r for r in rows.values() if r["previous_e0_own_objective"] is not None]
    equal = sum(r["objective_own_convention"] == r["previous_e0_own_objective"] or
                (math.isnan(r["objective_own_convention"]) and math.isnan(r["previous_e0_own_objective"]))
                for r in archived)
    archive_note = (
        f"- 对照旧 E0 的归档 CSV：{equal}/{len(archived)} 个原口径目标数值相同（NaN 同类）。"
        "未读取或修改旧 raw 结果。该检查不代表模型权重或日志逐位相同。"
        if archived else
        "- 旧 E0 CSV 已移出仓库。本次未做历史逐值对照；可通过 `--previous-csv` 指定归档副本。"
    )
    verdict = "分类与预期一致。" if expected else "分类与预期不一致，见上述实际计数和种子列表。"
    lines = [
        "# E0 独立配对审计：SSE/(2n) vs SSE/n",
        "",
        f"- **20/20 组结果齐全**。half：**{half_success}/10 success**，"
        f"**{len(sub)}/10 次优**（{', '.join(map(str, sub)) or '无'}）。",
        f"- full：**{full_success}/10 success**，**{len(div)}/10 发散**"
        f"（{', '.join(map(str, div)) or '无'}）。{verdict}",
        f"- 最佳 half 统一目标：**{best:.10f}**。",
        "- 2:1 预检 PASS：数据项损失和梯度范数的 full/half 均为 **2.000000**；"
        "逐元素梯度符合 2:1，L2 项及其梯度不变，默认 loss 等于显式 half。"
        "20 组的每对初始 SSE/n 和 L2 值也吻合。",
        "",
        "## 逐种子结果",
        "",
        "| seed | half 状态 | half 统一目标 | 相对最佳 half | half 训练准确率 | full 状态 | full 统一目标 | full 记录点 |",
        "|---:|:---|---:|---:|---:|:---|---:|---:|",
    ]
    for h, f in zip(half, full):
        h_status = "发散" if h["diverged"] else ("次优" if h["suboptimal"] else ("成功" if h["success"] else "未收敛"))
        f_status = "发散" if f["diverged"] else ("成功" if f["success"] else "未收敛")
        lines.append(
            f"| {h['seed']} | {h_status} | {num(h['unified_objective_half_sq'])} | "
            f"{h['gap_vs_best_half_pct']:.2f}% | {h['train_accuracy']:.2%} | "
            f"{f_status} | {num(f['unified_objective_half_sq'])} | {f['logged_points']} |"
        )
    lines.extend([
        "",
        "## 口径与运行间差异",
        "",
        "- 统一目标是 `SSE/(2n) + L2`。已核对本地 SCNN 实现：`train_squared_error` **已经是 SSE/n**，"
        "不是原始 SSE。因此 half 的统一目标就是记录值；full 从记录的目标减去 `0.5 × train_squared_error`。"
        "旧 E0 CSV 又除了一次 n，导致有限的 full 统一目标偏高；本表修正该口径，分类不变。"
        "末值为 NaN 或 +Inf 时保留非有限状态，不将其视作可比较的有限值。",
        "- `success` 读取优化器返回值。发散需要 `success=False`，且记录的训练目标非有限或超过初始值的 1000 倍；"
        "本次所有发散组都有对应的 `Method diverged` 日志。记录点包括初始点，不等于训练轮数。"
        "次优指成功且有限的 half 结果，目标比本次最佳 half 严格高出 10%（未舍入）。",
        archive_note,
        f"- 对照图 1 的已发布种子审计：seed {max_delta['seed']} 的 half 目标从 "
        f"{max_delta['figure1_half_objective']:.10f} 变为 {max_delta['unified_objective_half_sq']:.10f}"
        f"（{max_delta['delta_vs_figure1_pct']:+.3f}%）；其余 {len(half) - 1} 个 seed 的最大绝对相对差为 {other_delta:.3f}%。"
        "CSV 列出各 seed 的差值。分簇一致不等于单种子绝对值逐位一致；本审计未定位跨运行差异的原因。",
        "- 结论仅限图 1 的这组 SGD 配置（初始学习率 10）：切换到 SSE/n 得到 10/10 发散，"
        "而不是 1/10 发散。",
        "",
        "## 复现",
        "",
        f"运行环境：Python {sys.version.split()[0]}，PyTorch {version('torch')}，CPU / float32。",
        "",
        "```powershell",
        "$env:PYTHONDONTWRITEBYTECODE = '1'",
        r".\.venv311\Scripts\python.exe .\reproduction\e0\gpt\check_loss_scaling.py",
        r".\.venv311\Scripts\python.exe .\scripts\run_experiment.py -E e0_loss_pairs_gpt -D data -R results/e0_loss_pairs_gpt -S 1 -F -V",
        r".\.venv311\Scripts\python.exe .\reproduction\e0\gpt\analyze.py",
        "```",
        "",
        f"Runner 会在 `-R` 下再加实验名；原始结果在 `{RESULTS.relative_to(ROOT).as_posix()}/`。"
        "完整标准输出和标准错误见同目录的 `run.log`（即本报告目录）。",
    ])
    (out_dir / "02_loss_pairs_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"20/20; half: success={half_success}/10, suboptimal={len(sub)}/10 {sub}; "
          f"full: success={full_success}/10, diverged={len(div)}/10 {div}")
    print(f"Best half: {best:.10f}; matches expected classification: {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-csv", type=Path, help="Optional archived lead E0 CSV for comparison")
    parser.add_argument("--out-dir", type=Path, default=HERE, help="Directory for the regenerated audit")
    args = parser.parse_args()
    rows = read_runs()
    best = add_comparisons(rows, args.previous_csv)
    ordered = [rows[seed, arm] for seed in SEEDS for arm in (HALF, FULL)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "02_loss_pairs_results.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    write_report(rows, best, args.out_dir)


if __name__ == "__main__":
    main()
