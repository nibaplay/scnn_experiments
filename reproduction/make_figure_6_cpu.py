"""Recreate paper Figure 6 from the 50/50 CPU runs of Figure 1.

Figure 6 is the four-panel diagnostic companion to Figure 1.  The upstream
script ``scripts/make_figures_1_6.py`` builds both figures from the same
experiment list and the same filtering rules; only the metrics and the figure
width change between Figure 1 and Figure 6 (upstream lines 354-394).

This script reuses the upstream plotting machinery (experiment_utils.files,
experiment_utils.plotting.plot_grid, plot_cell.make_convergence_plot) and the
Figure 6 configuration copied verbatim from the upstream script, but points it
at the local CPU results:

    results/figure_1_cpu_full/            (metrics.pkl, read-only)
    reproduction/artifacts/figure1_full_metrics.csv (provenance, read-only)

No model is trained or reloaded, no CUDA device is requested, and no MOSEK /
cvxpy solver is instantiated.  The only outputs are

    reproduction/artifacts/figure_6_cpu.pdf
    reproduction/artifacts/figure_6_cpu.png
    reproduction/artifacts/figure_6_cpu_coverage.json

Run from the repository root:

    .venv311\\Scripts\\python.exe reproduction\\make_figure_6_cpu.py
"""

import csv
import json
import math
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from experiment_utils import configs, files, utils  # noqa: E402
from experiment_utils.plotting import defaults, plot_cell, plot_grid  # noqa: E402
import plot_constants as constants  # noqa: E402
from exp_configs import EXPERIMENTS  # noqa: E402

# ---------------------------------------------------------------------------
# Paths: read-only inputs and write-only artifacts.
# ---------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results" / "figure_1_cpu_full"
METRICS_CSV = REPO_ROOT / "reproduction" / "artifacts" / "figure1_full_metrics.csv"
ARTIFACT_DIR = REPO_ROOT / "reproduction" / "artifacts"
PDF_PATH = ARTIFACT_DIR / "figure_6_cpu.pdf"
PNG_PATH = ARTIFACT_DIR / "figure_6_cpu.png"
COVERAGE_PATH = ARTIFACT_DIR / "figure_6_cpu_coverage.json"

# ===========================================================================
# The block below is copied from scripts/make_figures_1_6.py.
# Upstream line references are given next to each piece so the two files can
# be diffed by eye.  Content is intentionally bit-for-bit identical except
# for the data source and save paths at the bottom of this file.
# ===========================================================================

# upstream lines 20-26
row_key = (
    lambda config: config["model"]["regularizer"]["lambda"]
    if "regularizer" in config["model"]
    else config["model"]["weight_decay"]
)

repeat_key = ("data", "name")


# upstream lines 36-50
def line_key_gen(exp_dict):
    """Load line key."""
    method = exp_dict["method"]
    model = exp_dict["model"]
    key = method["name"]

    if model["name"] == "torch_mlp":
        if model["hidden_layers"][0]["name"] == "relu":
            seed = model["hidden_layers"][0]["seed"]
        else:
            seed = model["hidden_layers"][0]["sign_patterns"]["seed"]
    else:
        seed = model["sign_patterns"]["seed"]

    return f"{key}_{seed}"


# upstream lines 53-56
processing_fns = [
    utils.cum_sum(lambda key: key[1] == "time"),
    utils.extend(1500, lambda key: True),
]

lambda_to_try = [1e-4]
# upstream lines 59-70
figure_labels = {
    "x_labels": {
        "train_base_objective": "# Data Passes",
        "train_nc_accuracy": "# Data Passes",
    },
    "y_labels": {},
    "col_titles": {
        "train_base_objective": "Training Objective",
        "train_nc_accuracy": "Training Accuracy",
    },
    # "row_titles": {lam: "lambda = " + str(round(lam, 4)) for lam in lambda_to_try},
}

# upstream lines 72-83.  deepcopy avoids mutating the library-wide defaults.
settings = deepcopy(defaults.DEFAULT_SETTINGS)
settings["y_labels"] = "every_col"
settings["x_labels"] = "bottom_row"
settings["legend_cols"] = 14
settings["fig_height"] = 6
settings["fig_width"] = 5
settings["show_legend"] = False
settings["bottom_margin"] = 0.12
settings["alpha"] = 0.75
settings["wspace"] = 0.18
settings["axis_labels_fs"] = 26
settings["tick_fs"] = 18

# upstream lines 86-90
methods_to_plot = [
    "torch_sgd",
    "fista",
    "augmented_lagrangian",
]

# upstream lines 92-104
n_samples_to_plot = 100
d = 50
keep = [
    (("method", "name"), ["torch_sgd", "augmented_lagrangian"]),
    (("method", "step_size"), [10]),
    (("data", "d"), [d]),
    (("model", "regularizer", "lambda"), lambda_to_try),
]

remove = [(("seed"), [655])]
line_key = line_key_gen


# upstream lines 107-121
def filter_fn(exp_dict):
    model = exp_dict["model"]
    model_name = model["name"]

    if model_name in ["convex_mlp", "al_mlp"]:
        return (
            model["sign_patterns"]["n_samples"] == n_samples_to_plot
            and "active_set" in exp_dict
            and model["sign_patterns"]["seed"] == 650
        )
    elif (
        model_name == "torch_mlp"
        and model["hidden_layers"][0]["name"] == "relu"
    ):
        return model["hidden_layers"][0]["p"] == 100


# upstream lines 124-277, verbatim.
marker_size = 16
line_width = 5.5
line_kwargs = {
    "torch_sgd_650": {
        "c": constants.line_colors[10],
        "label": "1",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_651": {
        "c": constants.line_colors[1],
        "label": "2",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_652": {
        "c": constants.line_colors[2],
        "label": "3",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_653": {
        "c": constants.line_colors[3],
        "label": "4",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_654": {
        "c": constants.line_colors[4],
        "label": "5",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_655": {
        "c": constants.line_colors[5],
        "label": "6",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_656": {
        "c": constants.line_colors[6],
        "label": "7",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_657": {
        "c": constants.line_colors[7],
        "label": "8",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_658": {
        "c": constants.line_colors[8],
        "label": "9",
        "linestyle": "--",
        "linewidth": line_width,
    },
    "torch_sgd_659": {
        "c": constants.line_colors[9],
        "linestyle": "--",
        "linewidth": line_width,
        "label": "10",
    },
    "augmented_lagrangian_650": {
        "c": constants.line_colors[0],
        "label": "1",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_651": {
        "c": constants.line_colors[1],
        "label": "2",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_652": {
        "c": constants.line_colors[2],
        "label": "3",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_653": {
        "c": constants.line_colors[3],
        "label": "4",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_654": {
        "c": constants.line_colors[4],
        "label": "5",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_655": {
        "c": constants.line_colors[5],
        "label": "6",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_656": {
        "c": constants.line_colors[6],
        "label": "7",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_657": {
        "c": constants.line_colors[7],
        "label": "8",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_658": {
        "c": constants.line_colors[8],
        "label": "9",
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "linewidth": line_width,
    },
    "augmented_lagrangian_659": {
        "c": constants.line_colors[9],
        "linestyle": "-",
        "marker": "X",
        "markersize": marker_size,
        "markevery": 0.1,
        "label": "10",
        "linewidth": line_width,
    },
}

# upstream lines 279-292
figure_labels["title"] = ""
figure_labels = deepcopy(figure_labels)
log_scale = deepcopy(constants.log_scale)
log_scale["train_nc_accuracy"] = "linear-log"
log_scale["test_nc_accuracy"] = "linear-log"
log_scale["train_nc_objective"] = "linear-log"
log_scale["train_base_objective"] = "linear-log"
log_scale["train_grad_norm"] = "log-log"

limits = {
    "train_base_objective": ([5, 1500], [0.0, 0.051]),
    "train_nc_accuracy": ([5, 1500], [0.9, 1.01]),
    "train_grad_norm": ([5, 1500], [1e-7, 0.01]),
    "test_nc_accuracy": ([5, 1500], (0.88, 0.95)),
}

# upstream lines 304-321 (the Figure 1 plot_config) and 354-364 (Figure 6).
# Figure 6 only overrides `name`, `metrics`, and `fig_width`.
plot_config = {
    "name": "figure_6",
    "row_key": row_key,
    "metrics": [
        "train_base_objective",
        "train_grad_norm",
        "train_nc_accuracy",
        "test_nc_accuracy",
    ],
    "line_key": line_key,
    "repeat_key": repeat_key,
    "metrics_fn": utils.quantile_metrics,
    "keep": keep,
    "remove": remove,
    "filter_fn": filter_fn,
    "processing_fns": processing_fns,
    "figure_labels": figure_labels,
    "line_kwargs": line_kwargs,
    "log_scale": log_scale,
    "limits": limits,
    "settings": settings,
}
plot_config["settings"]["fig_width"] = 6

# The only data-source change relative to upstream: CPU results directory and
# CPU configuration list instead of `results/figure_1` / EXPERIMENTS["figure_1"].
config_list = EXPERIMENTS["figure_1_cpu_full"]
results_dir = str(RESULTS_DIR)

# ===========================================================================
# Coverage / provenance checks (not part of the upstream plotting logic).
# ===========================================================================


def _run_id(exp):
    return configs.hash_dict(exp)


def _describe(exp):
    model = exp["model"]
    if model["name"] == "torch_mlp":
        layer = model["hidden_layers"][0]
        return "torch_sgd seed=%s (torch_mlp p=%s)" % (exp["seed"], layer["p"])
    if model["name"] == "al_mlp":
        return (
            "al_mlp n_samples=%s pattern_seed=%s active_set=%s exp_seed=%s"
            % (
                model["sign_patterns"]["n_samples"],
                model["sign_patterns"]["seed"],
                "active_set" in exp,
                exp["seed"],
            )
        )
    return "%s %s" % (exp["method"]["name"], model["name"])


def _skip_reason(exp):
    model = exp["model"]
    if exp["seed"] == 655 and model["name"] == "torch_mlp":
        return "remove=[(('seed'), [655])]: upstream drops this SGD seed"
    if model["name"] == "al_mlp":
        if "active_set" not in exp:
            return (
                "filter_fn: random-pattern al_mlp (n_samples=%s) does not satisfy "
                "n_samples==100 AND active_set AND pattern_seed==650"
                % model["sign_patterns"]["n_samples"]
            )
        return (
            "filter_fn: active-set al_mlp pattern_seed=%s, upstream keeps only "
            "pattern_seed==650" % model["sign_patterns"]["seed"]
        )
    return "filtered by upstream keep/remove/filter_fn"


def _final_metric(metrics, names):
    for name in names:
        if name in metrics:
            return float(metrics[name][-1]), name
    raise KeyError("none of %s in metrics" % names)


def _close(a, b, rel_tol=1e-6, abs_tol=1e-12):
    if math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol):
        return True
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # ----- 1. Enumerate the local runs and match them to configs. -----
    expanded = configs.expand_config_list(config_list)
    by_id = {_run_id(exp): exp for exp in expanded}
    if len(expanded) != 50 or len(by_id) != 50:
        raise SystemExit(
            "expected 50 expanded CPU configs, got %d (%d unique)"
            % (len(expanded), len(by_id))
        )

    saved = {
        p.name
        for p in RESULTS_DIR.iterdir()
        if p.is_dir() and (p / "config.json").exists() and (p / "metrics.pkl").exists()
    }
    all_dirs = {p.name for p in RESULTS_DIR.iterdir() if p.is_dir()}
    incomplete = sorted(all_dirs - saved)
    missing = sorted(set(by_id) - saved)
    orphan = sorted(saved - set(by_id))
    if incomplete or missing or orphan:
        print(
            "COVERAGE FAILED: %d incomplete dirs, %d expected runs missing, %d orphan dirs"
            % (len(incomplete), len(missing), len(orphan))
        )
        for rid in incomplete:
            print("  incomplete:", rid)
        for rid in missing:
            print("  missing:", rid, _describe(by_id[rid]))
        for rid in orphan:
            print("  orphan :", rid)
        raise SystemExit(1)

    # Light sanity check that each directory really belongs to its config.
    for rid, exp in by_id.items():
        with open(RESULTS_DIR / rid / "config.json") as f:
            saved_cfg = json.load(f)
        if (
            saved_cfg["method"]["name"] != exp["method"]["name"]
            or saved_cfg["model"]["name"] != exp["model"]["name"]
            or saved_cfg["seed"] != exp["seed"]
        ):
            raise SystemExit("config mismatch in %s" % rid)
        if saved_cfg.get("device") != "cpu":
            raise SystemExit("run %s is not a CPU run" % rid)

    # ----- 2. Apply the exact upstream Figure 6 predicates. -----
    selected = configs.filter_dict_list(
        expanded, keep=keep, remove=remove, filter_fn=filter_fn
    )
    used = {_run_id(exp): exp for exp in selected}
    skipped = {rid: exp for rid, exp in by_id.items() if rid not in used}

    print("=" * 78)
    print("Figure 6 CPU coverage check")
    print("=" * 78)
    print("expanded CPU configs : %d" % len(expanded))
    print("run directories found: %d" % len(all_dirs))
    print("matched run ids      : %d/%d" % (len(saved & set(by_id)), len(expanded)))
    print("used in Figure 6     : %d" % len(used))
    print("skipped              : %d" % len(skipped))
    print()
    print("USED RUNS (%d):" % len(used))
    for rid in sorted(used, key=lambda r: (by_id[r]["method"]["name"], by_id[r]["seed"])):
        print("  %-32s  %s  [%s]" % (rid, _describe(by_id[rid]), by_id[rid]["method"]["name"]))
    print()
    print("SKIPPED RUNS (%d):" % len(skipped))
    for rid in sorted(skipped):
        print("  %-32s  %-70s  %s" % (rid, _describe(skipped[rid]), _skip_reason(skipped[rid])))

    # Grouped summary for the report.
    groups = {
        "random-pattern AL (n_samples 500/1000/10000)": 0,
        "active-set AL with pattern_seed != 650": 0,
        "SGD seed 655 removed by upstream": 0,
        "other": 0,
    }
    for exp in skipped.values():
        model = exp["model"]
        if model["name"] == "al_mlp" and "active_set" not in exp:
            groups["random-pattern AL (n_samples 500/1000/10000)"] += 1
        elif model["name"] == "al_mlp":
            groups["active-set AL with pattern_seed != 650"] += 1
        elif exp["seed"] == 655:
            groups["SGD seed 655 removed by upstream"] += 1
        else:
            groups["other"] += 1
    print()
    print("SKIP SUMMARY:")
    for key, value in groups.items():
        if value:
            print("  %-55s %d" % (key, value))

    # ----- 3. Cross-check the selected runs against the CSV index. -----
    with open(METRICS_CSV, newline="", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    csv_by_id = {row["run_id"]: row for row in csv_rows}
    if len(csv_rows) != 50 or set(csv_by_id) != set(by_id):
        raise SystemExit(
            "CSV coverage mismatch: %d rows, %d unique; expected the same 50 run ids"
            % (len(csv_rows), len(csv_by_id))
        )
    print()
    print("CSV provenance: %d/50 rows, all run ids match the 50 result directories" % len(csv_rows))

    max_rel = 0.0
    for rid in sorted(used):
        exp = used[rid]
        row = csv_by_id[rid]
        with open(RESULTS_DIR / rid / "metrics.pkl", "rb") as f:
            metrics = pickle.load(f)

        checks = []
        if exp["model"]["name"] == "torch_mlp":
            obj, obj_key = _final_metric(metrics, ["train_objective"])
            checks.append(("train_objective vs train_relu_objective", obj, float(row["train_relu_objective"])))
            acc, acc_key = _final_metric(metrics, ["train_accuracy"])
            checks.append(("train_accuracy vs CSV train_accuracy", acc, float(row["train_accuracy"])))
            test_acc, test_key = _final_metric(metrics, ["test_accuracy"])
            checks.append(("test_accuracy vs CSV test_accuracy", test_acc, float(row["test_accuracy"])))
        else:
            obj, obj_key = _final_metric(metrics, ["train_nc_objective"])
            checks.append(("train_nc_objective vs train_relu_objective", obj, float(row["train_relu_objective"])))
            native, native_key = _final_metric(metrics, ["train_objective"])
            checks.append(("train_objective vs train_native_objective", native, float(row["train_native_objective"])))
            acc, acc_key = _final_metric(metrics, ["train_nc_accuracy"])
            checks.append(("train_nc_accuracy vs CSV train_accuracy", acc, float(row["train_accuracy"])))
            test_acc, test_key = _final_metric(metrics, ["test_nc_accuracy"])
            checks.append(("test_nc_accuracy vs CSV test_accuracy", test_acc, float(row["test_accuracy"])))

        grad, grad_key = _final_metric(metrics, ["train_grad_norm"])
        checks.append(("train_grad_norm vs CSV grad metric", grad, float(row["train_gradient_norm_metric"])))

        for label, got, want in checks:
            if not _close(got, want):
                raise SystemExit(
                    "CSV/metrics mismatch for %s (%s): %r vs %r"
                    % (rid, label, got, want)
                )
            if want != 0:
                max_rel = max(max_rel, abs(got - want) / abs(want))

        if row["success"] != "True":
            raise SystemExit("selected run %s is not marked success" % rid)

    print("selected-run CSV cross-checks: %d/10 passed; max relative difference %.3e"
          % (len(used), max_rel))

    # ----- 4. Load the metric grid exactly like upstream. -----
    metric_grid = files.load_and_clean_experiments(
        config_list,
        results_dir,
        metrics=plot_config["metrics"],
        row_key=plot_config["row_key"],
        line_key=plot_config["line_key"],
        repeat_key=plot_config["repeat_key"],
        metric_fn=plot_config["metrics_fn"],
        keep=plot_config.get("keep", []),
        remove=plot_config.get("remove", []),
        filter_fn=plot_config.get("filter_fn", None),
        transform_fn=plot_config.get("transform_fn", None),
        processing_fns=plot_config.get("processing_fns", None),
        x_key=plot_config.get("x_key", None),
        x_vals=plot_config.get("x_vals", None),
    )

    rows = list(metric_grid.keys())
    cols = list(metric_grid[rows[0]].keys())
    lines_per_col = {col: len(metric_grid[rows[0]][col]) for col in cols}
    points_per_line = {}
    for col in cols:
        points_per_line[col] = sorted(
            {len(v["center"]) for v in metric_grid[rows[0]][col].values()}
        )
    print()
    print("metric grid: rows=%d %s | cols=%d %s" % (len(rows), rows, len(cols), cols))
    print("lines per column: %s" % lines_per_col)
    print("logged points per line after extend(1500): %s" % points_per_line)
    if len(rows) != 1 or cols != plot_config["metrics"]:
        raise SystemExit("unexpected Figure 6 grid shape")
    if any(n != 10 for n in lines_per_col.values()):
        raise SystemExit("expected 10 lines in every Figure 6 panel")
    if any(pts != [1500] for pts in points_per_line.values()):
        raise SystemExit("expected 1500 padded points in every Figure 6 series")

    # ----- 5. Draw and save (PDF and PNG; upstream saves PDF only). -----
    def draw_and_save(path):
        plot_grid.plot_grid(
            plot_fn=plot_config.get("plot_fn", plot_cell.make_convergence_plot),
            results=metric_grid,
            figure_labels=plot_config["figure_labels"],
            line_kwargs=plot_config["line_kwargs"],
            limits=plot_config["limits"],
            log_scale=plot_config["log_scale"],
            base_dir=str(path),
            settings=plot_config["settings"],
        )
        plt.close("all")

    draw_and_save(PDF_PATH)
    draw_and_save(PNG_PATH)

    if not PDF_PATH.exists() or PDF_PATH.stat().st_size == 0:
        raise SystemExit("failed to write %s" % PDF_PATH)
    if not PNG_PATH.exists() or PNG_PATH.stat().st_size == 0:
        raise SystemExit("failed to write %s" % PNG_PATH)

    # ----- 6. Persist the coverage record. -----
    coverage = {
        "figure": "figure_6",
        "source_config": "exp_configs.figure_1_cpu_full:EXPERIMENTS['figure_1_cpu_full']",
        "results_dir": str(RESULTS_DIR.relative_to(REPO_ROOT)),
        "metrics_csv": str(METRICS_CSV.relative_to(REPO_ROOT)),
        "expanded_configs": len(expanded),
        "run_directories": len(all_dirs),
        "used_run_count": len(used),
        "skipped_run_count": len(skipped),
        "used": [
            {
                "run_id": rid,
                "group": csv_by_id[rid]["group"],
                "method": used[rid]["method"]["name"],
                "model": used[rid]["model"]["name"],
                "seed": used[rid]["seed"],
                "pattern_seed": used[rid]["model"].get("sign_patterns", {}).get("seed"),
                "active_set": "active_set" in used[rid],
            }
            for rid in sorted(used)
        ],
        "skipped": [
            {
                "run_id": rid,
                "group": csv_by_id[rid]["group"],
                "description": _describe(exp),
                "reason": _skip_reason(exp),
            }
            for rid, exp in sorted(skipped.items())
        ],
        "skip_summary": groups,
        "metrics": plot_config["metrics"],
        "lines_per_column": lines_per_col,
        "logged_points_per_line": points_per_line,
        "outputs": [
            str(PDF_PATH.relative_to(REPO_ROOT)),
            str(PNG_PATH.relative_to(REPO_ROOT)),
        ],
    }
    with open(COVERAGE_PATH, "w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2, ensure_ascii=False)

    print()
    print("wrote %s (%d bytes)" % (PDF_PATH.relative_to(REPO_ROOT), PDF_PATH.stat().st_size))
    print("wrote %s (%d bytes)" % (PNG_PATH.relative_to(REPO_ROOT), PNG_PATH.stat().st_size))
    print("wrote %s" % COVERAGE_PATH.relative_to(REPO_ROOT))
    print("DONE: 50/50 runs accounted for, %d used, %d skipped by upstream rules." % (len(used), len(skipped)))


if __name__ == "__main__":
    main()
