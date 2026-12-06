"""E0 paired audit: Figure-1 CPU SGD, with only the loss convention varied."""
from copy import deepcopy

from exp_configs.figure_1_cpu_full import EXPERIMENTS as FIGURE_1_CPU

SGD = [
    config for config in FIGURE_1_CPU["figure_1_cpu_full"]
    if config["model"]["name"] == "torch_mlp"
]
assert len(SGD) == 10 and len({config["seed"] for config in SGD}) == 10

PAIRS = []
for config in SGD:
    for loss in ("half_squared_error", "squared_error"):
        arm = deepcopy(config)
        arm["model"]["loss"] = loss
        PAIRS.append(arm)

EXPERIMENTS = {"e0_loss_pairs_gpt": PAIRS}
