"""Check the backend normalization and loss conventions used in the real runs."""
import logging
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lab
import numpy as np
import torch
from scaffold.datasets import load_dataset
from scaffold.models import get_model
from exp_configs.figure_1_cpu import sgd_runs
from experiment_utils.configs import expand_config_list

config = sgd_runs[0]["data"]
outputs = {}
for backend in ("numpy", "torch"):
    lab.set_backend(backend)
    lab.set_device("cpu")
    lab.set_dtype("float64")
    train, test = load_dataset(config)
    outputs[backend] = tuple(lab.to_np(v) for v in train + test)
    np.testing.assert_allclose(np.linalg.norm(outputs[backend][0], axis=0), 1, atol=1e-10)
for a, b in zip(outputs["numpy"], outputs["torch"]):
    np.testing.assert_allclose(a, b, atol=1e-10)

lab.set_backend("torch")
lab.set_dtype("float32")
lab.set_seeds(651)
train, _ = load_dataset(config)
model = get_model(logging.getLogger("verify"), lab.np_rng, train, expand_config_list([sgd_runs[0]])[0]["model"])
torch.set_grad_enabled(True)
pred = model(train[0])
expected = ((pred - train[1]) ** 2).sum() / (2 * len(train[1]))
actual = model.objective(*train, ignore_regularizer=True)
torch.testing.assert_close(actual, expected)
model.zero_grad()
actual.backward()
a = torch.cat([p.grad.flatten() for p in model.parameters()])
model.zero_grad()
expected = ((model(train[0]) - train[1]) ** 2).sum() / (2 * len(train[1]))
expected.backward()
b = torch.cat([p.grad.flatten() for p in model.parameters()])
torch.testing.assert_close(a, b)
print("PASS: NumPy/Torch normalization, split shapes, half-squared loss and gradients.")
