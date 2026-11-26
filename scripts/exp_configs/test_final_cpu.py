"""Selected validation parameters; refit on training+validation, then test once."""
from copy import deepcopy
from exp_configs.test import Gated_EXPs, Relu_EXPs

runs = []
# Chosen solely by validation accuracy from the official test sweep.
for base, lam in ((Gated_EXPs, 1e-5), (Relu_EXPs, 1e-2)):
    exp = deepcopy(base)
    exp["data"]["use_valid"] = False
    exp["model"]["regularizer"]["lambda"] = lam
    runs.append(exp)

EXPERIMENTS = {"test_final_cpu": runs}
