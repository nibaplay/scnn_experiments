"""All 50 author Figure 1 configurations, with CUDA replaced by CPU.

Data, seeds, pattern budgets and optimizer iteration budgets are unchanged.
The repository-wide half-squared-loss correction is recorded in the report.
"""
from copy import deepcopy
from exp_configs.figure_1 import EXPERIMENTS as ORIGINAL


def cpu_copy(value):
    if isinstance(value, dict):
        return {k: ('cpu' if k == 'device' and v == 'cuda' else cpu_copy(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return deepcopy(value)


EXPERIMENTS = {'figure_1_cpu_full': cpu_copy(ORIGINAL['figure_1'])}
