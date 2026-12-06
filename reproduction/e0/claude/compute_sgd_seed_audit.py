"""E0' zero-new-run audit: which Figure 1 SGD seeds are suboptimal?

Reads the stage-2 Figure 1 metrics (no training, no new runs), takes the 10
SGD (torch_mlp) seeds, uses the best SGD training objective as reference and
flags a seed as suboptimal when its relative gap exceeds the threshold
(default 10%).

Outputs (next to this script unless --out-dir is given):
    01_sgd_seed_audit.csv
    01_sgd_seed_audit.md

After writing, the script re-reads both files and checks that every row/cell
agrees, then asserts the expected E0' result unless --no-expect is passed.

Usage (from the repository root):
    .venv311/Scripts/python.exe reproduction/e0/claude/compute_sgd_seed_audit.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_METRICS = REPO / "reproduction" / "artifacts" / "figure1_full_metrics.csv"

EXPECTED_SUBOPTIMAL = [650, 656, 657, 658]
EXPECTED_N = 10

COLUMNS = [
    "seed",
    "success",
    "train_accuracy_pct",
    "objective",
    "gap_vs_best_pct",
    "grad_norm_sq_metric",
    "epochs",
    "test_accuracy_pct",
    "suboptimal",
]

HEADERS_MD = [
    "seed",
    "success",
    "train accuracy (%)",
    "objective",
    "gap vs best (%)",
    "grad metric ‖g‖²",
    "epochs",
    "test accuracy (%)",
    "suboptimal (>10%)",
]


def load_sgd_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == "SGD"]
    rows.sort(key=lambda r: int(r["seed"]))
    return rows


def audit(rows: list[dict], threshold: float) -> tuple[list[dict], dict]:
    objectives = [float(r["train_relu_objective"]) for r in rows]
    best = min(objectives)
    best_seed = int(rows[objectives.index(best)]["seed"])
    out = []
    for r, obj in zip(rows, objectives):
        gap = obj / best - 1.0
        out.append(
            {
                "seed": int(r["seed"]),
                "success": r["success"] == "True",
                "train_accuracy_pct": 100.0 * float(r["train_accuracy"]),
                "objective": obj,
                "gap_vs_best_pct": 100.0 * gap,
                "grad_norm_sq_metric": float(r["train_gradient_norm_metric"]),
                "epochs": int(r["iterations_or_epochs"]),
                "test_accuracy_pct": 100.0 * float(r["test_accuracy"]),
                "suboptimal": gap > threshold,
            }
        )
    sub = [x for x in out if x["suboptimal"]]
    ok = [x for x in out if not x["suboptimal"]]
    summary = {
        "n": len(out),
        "best_seed": best_seed,
        "best_objective": best,
        "threshold_pct": 100.0 * threshold,
        "suboptimal_seeds": [x["seed"] for x in sub],
        "n_suboptimal": len(sub),
        "n_success": sum(x["success"] for x in out),
        "clusters": [cluster("near-best (≤ threshold)", ok), cluster("suboptimal (> threshold)", sub)],
    }
    return out, summary


def cluster(name: str, xs: list[dict]) -> dict:
    def rng(key: str, fmt: str) -> str:
        if not xs:
            return "—"
        lo, hi = min(x[key] for x in xs), max(x[key] for x in xs)
        return format(lo, fmt) if lo == hi else f"{format(lo, fmt)}–{format(hi, fmt)}"

    return {
        "name": name,
        "n": len(xs),
        "seeds": ", ".join(str(x["seed"]) for x in xs),
        "train_acc": rng("train_accuracy_pct", ".2f"),
        "objective": rng("objective", ".6f"),
        "gap": rng("gap_vs_best_pct", ".2f"),
        "epochs": rng("epochs", "d"),
        "test_acc": rng("test_accuracy_pct", ".1f"),
    }


def fmt_row(x: dict) -> list[str]:
    """Single source of formatting, shared by CSV and Markdown."""
    return [
        str(x["seed"]),
        str(x["success"]),
        f"{x['train_accuracy_pct']:.2f}",
        f"{x['objective']:.9f}",
        f"{x['gap_vs_best_pct']:.2f}",
        f"{x['grad_norm_sq_metric']:.3e}",
        str(x["epochs"]),
        f"{x['test_accuracy_pct']:.2f}",
        "yes" if x["suboptimal"] else "no",
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for x in rows:
            w.writerow(fmt_row(x))


def write_md(path: Path, rows: list[dict], summary: dict, source: Path, digest: str) -> None:
    s = summary
    lines = [
        "# E0′ SGD 种子审计（零新跑，自动生成）",
        "",
        f"- 数据源：`{source.relative_to(REPO).as_posix()}`（sha256 `{digest[:16]}…`）",
        f"- 生成脚本：`{Path(__file__).resolve().relative_to(REPO).as_posix()}`",
        f"- 参照：最佳 SGD 目标 = {s['best_objective']:.9f}（seed {s['best_seed']}）",
        f"- 判据：gap = objective / best − 1 > {s['threshold_pct']:.0f}% 判为次优",
        "- `objective` = `train_relu_objective`（Torch 封装的正则化训练目标，即 SSE/(2n) + λ/2·‖W‖²）",
        "- `grad metric ‖g‖²` = `train_gradient_norm_metric`，pyscnn 的 `grad_norm` 指标是梯度平方和",
        "",
        f"**结果：次优 {s['n_suboptimal']}/{s['n']}，种子 {', '.join(map(str, s['suboptimal_seeds']))}；"
        f"success {s['n_success']}/{s['n']}。**",
        "",
        "## 逐种子表",
        "",
        "| " + " | ".join(HEADERS_MD) + " |",
        "|" + "|".join(["---:"] * len(HEADERS_MD)) + "|",
    ]
    for x in rows:
        lines.append("| " + " | ".join(fmt_row(x)) + " |")
    lines += [
        "",
        "## 分簇",
        "",
        "| 簇 | 数量 | 种子 | train acc (%) | objective | gap (%) | epochs | test acc (%) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for c in s["clusters"]:
        lines.append(
            f"| {c['name']} | {c['n']} | {c['seeds']} | {c['train_acc']} | {c['objective']} | "
            f"{c['gap']} | {c['epochs']} | {c['test_acc']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def check_consistency(csv_path: Path, md_path: Path) -> int:
    with csv_path.open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.reader(f))[1:]
    md_lines = md_path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(md_lines) if l.startswith("| seed |")) + 2
    md_rows = []
    for l in md_lines[start:]:
        if not l.startswith("|"):
            break
        md_rows.append([c.strip() for c in l.strip("|").split("|")])
    assert csv_rows == md_rows, "CSV and Markdown tables disagree"
    return len(csv_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--threshold", type=float, default=0.10)
    ap.add_argument("--no-expect", action="store_true", help="skip the 4/10 assertion")
    args = ap.parse_args()

    metrics = args.metrics.resolve()
    digest = hashlib.sha256(metrics.read_bytes()).hexdigest()
    rows, summary = audit(load_sgd_rows(metrics), args.threshold)

    out_dir = args.out_dir.resolve()
    csv_path = out_dir / "01_sgd_seed_audit.csv"
    md_path = out_dir / "01_sgd_seed_audit.md"
    write_csv(csv_path, rows)
    write_md(md_path, rows, summary, metrics, digest)
    n_checked = check_consistency(csv_path, md_path)

    print(f"source sha256 {digest}")
    print(f"best SGD objective {summary['best_objective']:.9f} (seed {summary['best_seed']})")
    for x in rows:
        flag = "SUBOPTIMAL" if x["suboptimal"] else ""
        print(
            f"  seed {x['seed']}: obj {x['objective']:.6f} gap {x['gap_vs_best_pct']:6.2f}% "
            f"train {x['train_accuracy_pct']:.2f}% epochs {x['epochs']:>3} {flag}"
        )
    print(
        f"suboptimal {summary['n_suboptimal']}/{summary['n']}: {summary['suboptimal_seeds']}; "
        f"CSV==MD on {n_checked} rows"
    )
    for p in (csv_path, md_path):
        try:
            shown = p.relative_to(REPO).as_posix()
        except ValueError:
            shown = str(p)
        print(f"wrote {shown}")

    if not args.no_expect:
        assert summary["n"] == EXPECTED_N, summary["n"]
        assert summary["suboptimal_seeds"] == EXPECTED_SUBOPTIMAL, summary["suboptimal_seeds"]
        sub = [x for x in rows if x["suboptimal"]]
        # 249/250 = 99.60%; stored as float32 0.99599999 (shows as 99.59% if truncated).
        assert all(math.isclose(x["train_accuracy_pct"], 99.6, abs_tol=0.01) for x in sub)
        assert all(42.0 <= x["gap_vs_best_pct"] <= 44.5 for x in sub)
        print("expectation check passed: 4/10 = seeds 650/656/657/658")


if __name__ == "__main__":
    main()
