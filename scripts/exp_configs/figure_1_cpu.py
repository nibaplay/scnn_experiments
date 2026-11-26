"""CPU subset of Figure 1; original dimensions/budgets, fewer patterns/seeds."""
from copy import deepcopy
from exp_configs.figure_1 import torch_exp, convex_exp

sgd_runs = []
for seed in (650, 651, 652):
    exp = deepcopy(torch_exp)
    exp["device"] = "cpu"
    exp["model"]["loss_convention"] = "half_squared_error"
    exp["seed"] = seed
    for layer in exp["model"]["hidden_layers"]:
        layer[0]["seed"] = seed
    sgd_runs.append(exp)

sampled = deepcopy(convex_exp)
sampled["device"] = "cpu"
sampled["model"]["sign_patterns"].update(n_samples=500, seed=650)

active = deepcopy(sampled)
active["seed"] = 650
active["model"]["sign_patterns"]["n_samples"] = 100
active["active_set"] = deepcopy(sgd_runs[0])

EXPERIMENTS = {"figure_1_cpu": sgd_runs + [sampled, active]}
