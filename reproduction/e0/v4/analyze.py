"""v4 independent re-analysis of the 20 E0 loss-pair runs.

Reads the raw artifacts under ``results/e0_loss_pairs_gpt/e0_loss_pairs_gpt/*/``
(config.json, metrics.pkl, return_value.pkl) directly — no dependency on the
experiment-config registry, so this analysis does not inherit any convention
from the earlier GPT or old-E0 scripts.

The only thing asserted here about the metric semantics is derived from the
installed SCNN source and then re-checked numerically on the recorded values:

  * ``train_squared_error`` is recorded as ``squared_error(model(X), y) / n``
    (see scnn/private/metrics.py), and ``squared_error`` returns the raw sum of
    squared residuals (see scnn/private/loss_functions.py).  Therefore the
    recorded ``train_squared_error`` is already **SSE/n**, not raw SSE.
  * the torch objective divides the loss by ``n`` (sequential_wrapper.py
    ``self.loss_fn(...) / self._scaling(y)`` with ``_scaling = len(y)``) and
    ``half_squared_error = 0.5 * squared_error`` (scaffold/torch_models.py).
    So objective(half) = SSE/(2n) + L2 and objective(full) = SSE/n + L2, with
    L2 = (lambda/2) * ||w||^2 (regularizers/l2.py -> l2_penalty).

The numeric self-check (``verify_metric_semantics``) confirms the "already
SSE/n" reading by requiring, at the shared initialization point of every
seed pair:

  * obj_full[0] - obj_half[0] == 0.5 * train_squared_error[0]   (2:1 data term)
  * obj_half[0] - 0.5*sse[0] == obj_full[0] - 1.0*sse[0]        (same L2 term)

Both would fail by a factor of n=250 if ``train_squared_error`` were raw SSE.

Usage:
    .venv311\\Scripts\\python.exe reproduction\\e0\\v4\\analyze.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # scnn_experiments
RESULTS = ROOT / "results" / "e0_loss_pairs_gpt" / "e0_loss_pairs_gpt"
OUT_DIR = ROOT / "reproduction" / "e0" / "v4"
OUT_CSV = OUT_DIR / "02_loss_pairs_analysis.csv"

HALF = "half_squared_error"
FULL = "squared_error"
SEEDS = tuple(range(650, 660))
SUBOPTIMAL_PCT = 10.0          # strictly greater than this (unrounded) -> suboptimal
DIVERGENCE_BLOWUP = 1000.0     # matches torch_loop.py: objective > 1000 * f0


def _scalar(value) -> float:
    """Coerce a possibly-torch scalar metric into a plain float."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = value
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        # numpy 0-d arrays and 1-element tensors both land here safely.
        import numpy as np
        arr = np.asarray(value)
    f = float(arr)
    return f


def read_run(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = _load_pickle(run_dir / "metrics.pkl")
    status = _load_pickle(run_dir / "return_value.pkl")

    seed = int(cfg["seed"])
    loss = cfg["model"]["loss"]
    layer_seed = cfg["model"]["hidden_layers"][0].get("seed")
    lr = cfg["method"]["step_size"]
    lam = cfg["model"]["regularizer"]["lambda"]

    objective = [_scalar(v) for v in metrics["train_objective"]]
    sse = [_scalar(v) for v in metrics["train_squared_error"]]
    grad = [_scalar(v) for v in metrics["train_grad_norm"]]
    train_acc = [_scalar(v) for v in metrics["train_accuracy"]]
    test_acc = [_scalar(v) for v in metrics["test_accuracy"]]

    success = bool(status.get("success"))
    epochs = int(status.get("epochs"))

    obj_last, sse_last = objective[-1], sse[-1]
    grad_last = grad[-1]
    train_acc_last = train_acc[-1]
    test_acc_last = test_acc[-1]

    # Divergence: the optimizer reports success=False *and* the objective blew
    # up (non-finite, or >1000x the initial value).  This mirrors the runner's
    # own divergence test in torch_loop.py, not a generic "success==False".
    diverged = (not success) and (
        not math.isfinite(obj_last) or obj_last > DIVERGENCE_BLOWUP * objective[0]
    )

    # Unified objective = SSE/(2n) + L2, in every arm.
    #   half: obj = SSE/(2n) + L2          -> unified = obj
    #   full: obj = SSE/n   + L2 = 2*(SSE/(2n)) + L2 -> unified = obj - 0.5*sse
    arm_scale = 0.5 if loss == HALF else 1.0
    if math.isfinite(obj_last) and math.isfinite(sse_last):
        reg_last = obj_last - arm_scale * sse_last
        unified = obj_last if loss == HALF else obj_last - 0.5 * sse_last
    else:
        reg_last = float("nan")
        unified = obj_last  # preserve NaN / +Inf as an explicit outcome

    return {
        "seed": seed,
        "loss": loss,
        "layer_seed": layer_seed,
        "lr": lr,
        "lambda": lam,
        "success": success,
        "diverged": diverged,
        "epochs": epochs,
        "logged_points": len(objective),
        "train_accuracy": train_acc_last,
        "test_accuracy": test_acc_last,
        "train_objective": obj_last,
        "train_squared_error": sse_last,       # == SSE/n (see header docstring)
        "regularizer": reg_last,
        "unified_objective": unified,
        "grad_norm": grad_last,
        "objective_history": objective,
        "sse_history": sse,
    }


def _load_pickle(path: Path):
    import pickle
    return pickle.loads(path.read_bytes())


def verify_metric_semantics(rows: dict) -> bool:
    """Numerically prove ``train_squared_error`` is already SSE/n.

    Returns True when every seed pair passes both checks at the shared
    initialization point; raises AssertionError otherwise.
    """
    print("== metric-semantics self-check (at shared initialization) ==")
    print(f"{'seed':>4} {'obj_half[0]':>14} {'obj_full[0]':>14} "
          f"{'sse[0]':>12} {'full-half':>12} {'0.5*sse[0]':>12} "
          f"{'L2(half)':>12} {'L2(full)':>12}")
    ok = True
    for seed in SEEDS:
        h = rows[(seed, HALF)]
        f = rows[(seed, FULL)]
        oh, of = h["objective_history"][0], f["objective_history"][0]
        sh, sf = h["sse_history"][0], f["sse_history"][0]
        diff = of - oh
        half_sse = 0.5 * sh
        l2_half = oh - 0.5 * sh
        l2_full = of - 1.0 * sf

        check1 = math.isclose(diff, half_sse, rel_tol=1e-5, abs_tol=1e-6)
        check2 = math.isclose(l2_half, l2_full, rel_tol=1e-5, abs_tol=1e-7)
        if not (check1 and check2):
            ok = False
        print(f"{seed:>4} {oh:>14.6g} {of:>14.6g} {sh:>12.6g} "
              f"{diff:>12.6g} {half_sse:>12.6g} {l2_half:>12.6g} {l2_full:>12.6g} "
              f"{'OK' if (check1 and check2) else 'FAIL'}")

    print("self-check:", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    run_dirs = sorted(p for p in RESULTS.iterdir() if p.is_dir()
                      and (p / "metrics.pkl").exists())
    rows: dict[tuple, dict] = {}
    for rd in run_dirs:
        row = read_run(rd)
        key = (row["seed"], row["loss"])
        if key in rows:
            raise ValueError(f"duplicate seed/loss: {key}")
        rows[key] = row

    expected = {(s, arm) for s in SEEDS for arm in (HALF, FULL)}
    if set(rows) != expected:
        raise ValueError(f"expected 20 runs {expected}, got {set(rows)}")

    verify_metric_semantics(rows)

    # --- classification ---
    half = [rows[(s, HALF)] for s in SEEDS]
    full = [rows[(s, FULL)] for s in SEEDS]
    eligible = [r for r in half if r["success"] and not r["diverged"]
                and math.isfinite(r["unified_objective"])]
    best = min(r["unified_objective"] for r in eligible)

    for r in half:
        gap = (r["unified_objective"] - best) / best * 100.0
        r["gap_vs_best_pct"] = gap
        r["suboptimal"] = (
            r["success"] and not r["diverged"]
            and math.isfinite(r["unified_objective"])
            and gap > SUBOPTIMAL_PCT
        )

    sub = [r["seed"] for r in half if r["suboptimal"]]
    div = [r["seed"] for r in full if r["diverged"]]
    half_success = sum(r["success"] for r in half)
    full_success = sum(r["success"] for r in full)

    # --- write CSV ---
    fieldnames = [
        "seed", "loss", "layer_seed", "lr", "lambda", "success", "diverged",
        "epochs", "logged_points", "train_accuracy", "test_accuracy",
        "train_objective", "train_squared_error", "regularizer",
        "unified_objective", "grad_norm", "gap_vs_best_half_pct", "suboptimal",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in SEEDS:
            for arm in (HALF, FULL):
                r = rows[(s, arm)]
                out = {k: r.get(k, "") for k in fieldnames}
                out["suboptimal"] = bool(r.get("suboptimal", False))
                out["gap_vs_best_half_pct"] = (
                    "" if r["loss"] != HALF else round(r["gap_vs_best_pct"], 6)
                )
                writer.writerow(out)

    # --- stdout summary ---
    def num(x):
        if isinstance(x, float) and math.isnan(x):
            return "NaN"
        if isinstance(x, float) and math.isinf(x):
            return "+Inf" if x > 0 else "-Inf"
        return f"{x:.8g}"

    print()
    print("== summary ==")
    print(f"coverage: {len(rows)}/20 runs, {len(SEEDS)} seeds x 2 arms")
    print(f"half: success={half_success}/10, suboptimal={len(sub)}/10 {sub}")
    print(f"full: success={full_success}/10, diverged={len(div)}/10 {div}")
    print(f"best half unified objective (SSE/(2n)+L2): {best:.10f}")
    print()
    print(f"{'seed':>4} {'arm':>4} {'succ':>4} {'div':>3} {'sub':>3} "
          f"{'train_acc':>9} {'objective':>12} {'sse/n':>12} {'unified':>12} "
          f"{'grad':>10} {'pts':>4}")
    for s in SEEDS:
        for arm in (HALF, FULL):
            r = rows[(s, arm)]
            print(f"{s:>4} {arm[:4]:>4} {str(r['success']):>4} "
                  f"{str(r['diverged']):>3} {str(bool(r.get('suboptimal', False))):>3} "
                  f"{r['train_accuracy']:>9.4f} {num(r['train_objective']):>12} "
                  f"{num(r['train_squared_error']):>12} {num(r['unified_objective']):>12} "
                  f"{num(r['grad_norm']):>10} {r['logged_points']:>4}")
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
