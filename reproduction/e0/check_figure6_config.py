"""Check that Figure 6 CPU reuses the upstream Figure 6 configuration.

The upstream script ``scripts/make_figures_1_6.py`` builds Figure 1 and Figure 6
in one module, so it cannot be imported without also trying to load the CUDA
Figure 1 results.  This checker executes only the configuration half of that
module (everything before the first data load), applies the Figure 6-only
``fig_width = 6`` override from upstream line 366, and compares the resulting
objects with the copies in ``reproduction/make_figure_6_cpu.py``.

Run:

    .venv311\\Scripts\\python.exe reproduction\\e0\\check_figure6_config.py

Exit code 0 means every checked axis/filter/style setting is identical.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from experiment_utils import configs  # noqa: E402
from exp_configs import EXPERIMENTS  # noqa: E402

UPSTREAM = SCRIPTS_DIR / "make_figures_1_6.py"
FIG6_CPU = REPO_ROOT / "reproduction" / "make_figure_6_cpu.py"


def load_upstream_config():
    source = UPSTREAM.read_text(encoding="utf-8-sig").splitlines()
    # Stop before the first data-loading call (upstream line 325).
    stop = next(
        i
        for i, line in enumerate(source)
        if line.startswith("metric_grid = files.load_and_clean_experiments(")
    )
    namespace = {"__name__": "upstream_figure_1_6_config", "__file__": str(UPSTREAM)}
    exec(compile("\n".join(source[:stop]), str(UPSTREAM), "exec"), namespace)
    # Figure 6 only changes the width (upstream line 366).
    namespace["settings"]["fig_width"] = 6
    return namespace


def load_figure6_cpu_module():
    spec = importlib.util.spec_from_file_location("figure6_cpu", FIG6_CPU)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    upstream = load_upstream_config()
    local = load_figure6_cpu_module()
    expanded = configs.expand_config_list(EXPERIMENTS["figure_1_cpu_full"])

    checks = {
        "line_kwargs": upstream["line_kwargs"] == local.line_kwargs,
        "limits": upstream["limits"] == local.limits,
        "keep": upstream["keep"] == local.keep,
        "remove": upstream["remove"] == local.remove,
        "settings": dict(upstream["settings"]) == dict(local.settings),
        "figure_labels": upstream["figure_labels"] == local.figure_labels,
        "log_scale": dict(upstream["constants"].log_scale) == dict(local.log_scale),
        "repeat_key": upstream["repeat_key"] == local.repeat_key,
        "lambda_to_try": upstream["lambda_to_try"] == local.lambda_to_try,
        "n_samples_to_plot": (
            upstream["n_samples_to_plot"] == local.n_samples_to_plot
        ),
        "row_key": all(
            upstream["row_key"](exp) == local.row_key(exp) for exp in expanded
        ),
        "line_key": all(
            upstream["line_key"](exp) == local.line_key(exp) for exp in expanded
        ),
        "filter_fn": all(
            upstream["filter_fn"](exp) == local.filter_fn(exp) for exp in expanded
        ),
    }

    upstream_selection = configs.filter_dict_list(
        expanded,
        keep=upstream["keep"],
        remove=upstream["remove"],
        filter_fn=upstream["filter_fn"],
    )
    local_selection = configs.filter_dict_list(
        expanded, keep=local.keep, remove=local.remove, filter_fn=local.filter_fn
    )
    checks["selection"] = [
        configs.hash_dict(exp) for exp in upstream_selection
    ] == [configs.hash_dict(exp) for exp in local_selection]

    # processing_fns are closures; compare their outputs on representative data.
    processing_ok = True
    for length in (1, 7, 1499, 1500, 1501):
        array = np.arange(length, dtype=float)
        for key in (("row", "time"), ("row", "train_base_objective")):
            for index in (0, 1):
                a = upstream["processing_fns"][index](array.copy(), key)
                b = local.processing_fns[index](array.copy(), key)
                processing_ok = processing_ok and np.array_equal(a, b)
    checks["processing_fns"] = processing_ok

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print("%-18s %s" % (name, "OK" if ok else "MISMATCH"))
    print(
        "upstream Figure 6 config: %d checks, %d failed; selection=%d configs"
        % (len(checks), len(failed), len(local_selection))
    )
    if failed:
        raise SystemExit("Figure 6 configuration differs from upstream: %s" % failed)


if __name__ == "__main__":
    main()
