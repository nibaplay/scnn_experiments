"""Check the actual E0 model's loss and gradient scaling at identical weights."""
from copy import deepcopy
from pathlib import Path
import sys

import torch
import lab
from experiment_utils.configs import expand_config_list
from scnn.private.models import L2Regularizer
from scaffold.datasets import load_dataset
from scaffold.torch_models import get_torch_mlp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from exp_configs import EXPERIMENTS


def main():
    pairs = expand_config_list(EXPERIMENTS["e0_loss_pairs_gpt"])
    half_cfg, full_cfg = [c for c in pairs if c["seed"] == 650]
    default_cfg = deepcopy(half_cfg["model"])
    del default_cfg["loss"]
    seed = half_cfg["seed"] + half_cfg["repeat"]
    lab.set_backend(half_cfg["backend"])
    lab.set_device(half_cfg["device"])
    lab.set_dtype(half_cfg["dtype"])
    lab.set_seeds(seed)
    train, _ = load_dataset(half_cfg["data"], str(ROOT / "data"))
    X, y = train
    lam = half_cfg["model"]["regularizer"]["lambda"]
    reg = L2Regularizer(lam)

    def model(cfg):
        return get_torch_mlp(lab.np_rng, cfg, train, None, reg)

    half = model(half_cfg["model"])
    full = model(full_cfg["model"])
    default = model(default_cfg)
    full.load_state_dict(half.state_dict())
    default.load_state_dict(half.state_dict())

    with torch.no_grad():
        expected_half = (half(X) - y).square().sum() / (2 * X.shape[0])
        half_data, full_data = [
            m.objective(X, y, ignore_regularizer=True) for m in (half, full)
        ]
        half_obj, full_obj = [m.objective(X, y) for m in (half, full)]
        expected_penalty = lam / 2 * half.weights.square().sum()
        torch.testing.assert_close(half_data, expected_half)
        torch.testing.assert_close(half_obj - half_data, expected_penalty)
        torch.testing.assert_close(full_obj - full_data, expected_penalty)
        torch.testing.assert_close(full_obj - half_obj, half_data)
        torch.testing.assert_close(default.objective(X, y), half_obj, rtol=0, atol=0)

    half_grad, full_grad = [
        m.grad(X, y, ignore_regularizer=True) for m in (half, full)
    ]
    half_reg_grad = half.grad(X, y) - half_grad
    full_reg_grad = full.grad(X, y) - full_grad
    expected_reg_grad = lam * half.weights.detach()
    torch.testing.assert_close(full_grad, 2 * half_grad, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(half_reg_grad, expected_reg_grad, rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(full_reg_grad, expected_reg_grad, rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(default.grad(X, y), half.grad(X, y), rtol=0, atol=0)

    loss_ratio = float(full_data / half_data)
    grad_ratio = float(full_grad.norm() / half_grad.norm())
    assert abs(loss_ratio - 2.0) < 5e-7
    assert abs(grad_ratio - 2.0) < 5e-7
    print(f"Data loss (full / half): {loss_ratio:.6f}")
    print(f"Data gradient norm (full / half): {grad_ratio:.6f}; elementwise scaling PASS")
    print("L2 value and gradient unchanged; default equals explicit half: PASS")
    print("E0 preflight PASS")


if __name__ == "__main__":
    main()
