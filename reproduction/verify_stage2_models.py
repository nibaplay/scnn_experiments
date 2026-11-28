"""Recompute Figure 1 metrics from saved local model artifacts without fitting.

Torch state dictionaries and locally produced convex pickles are handled through
separate loading paths. Constraint and mapping residuals are descriptive; they
are not certificates of the optimum over every possible activation pattern.
"""
import argparse
from datetime import datetime
import hashlib
import json
import logging
import math
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import lab
import numpy as np
import torch
from experiment_utils.configs import expand_config_list, hash_dict
from exp_configs.figure_1_cpu_full import EXPERIMENTS
from scaffold.datasets import load_dataset
from scaffold.models import get_model
from scnn.private.models.solution_mappings import get_nc_formulation


def scalar(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return float(np.asarray(value).item())


def check_close(actual, expected, name, rtol=3e-4, atol=3e-6):
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError(f'{name}: nonfinite value')
    if not np.isclose(actual, expected, rtol=rtol, atol=atol):
        raise ValueError(f'{name}: recomputed {actual}, logged {expected}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    lab.set_backend('torch'); lab.set_device('cpu'); lab.set_dtype('float32')
    configs = expand_config_list(EXPERIMENTS['figure_1_cpu_full'])
    runs, missing, failures = [], [], []
    for index, config in enumerate(configs):
        directory = ROOT/'results/figure_1_cpu_full'/hash_dict(config)
        is_torch = config['model']['name'] == 'torch_mlp'
        model_path = directory/('model.pt' if is_torch else 'model.pkl')
        if not all(path.exists() for path in (model_path, directory/'metrics.pkl', directory/'return_value.pkl', directory/'config.json')):
            missing.append(index)
            continue
        try:
            if json.loads((directory/'config.json').read_text(encoding='utf-8')) != json.loads(json.dumps(config)):
                raise ValueError('Saved configuration mismatch')
            lab.set_seeds(config['seed'] + config['repeat'])
            train, test = load_dataset(config['data'], str(ROOT/'data'))
            metrics = pickle.loads((directory/'metrics.pkl').read_bytes())
            if is_torch:
                model = get_model(logging.getLogger('verify_saved'), lab.np_rng, train, config['model'])
                state = torch.load(model_path, map_location='cpu', weights_only=True)
                model.load_state_dict(state, strict=True)
                evaluated = model
            else:
                model = pickle.loads(model_path.read_bytes())
                evaluated = get_nc_formulation(model, remove_sparse=True)
            record = {'index': index, 'run_id': hash_dict(config), 'model_file': model_path.name,
                      'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                      'metrics_sha256': hashlib.sha256((directory/'metrics.pkl').read_bytes()).hexdigest()}
            objective_key = 'train_objective' if is_torch else 'train_nc_objective'
            objective = scalar(evaluated.objective(*train))
            check_close(objective, scalar(metrics[objective_key][-1]), 'regularized ReLU objective')
            record['train_relu_objective'] = objective
            for split_name, data in (('train', train), ('test', test)):
                evaluated.train() if split_name == 'train' else evaluated.eval()
                prediction = evaluated(data[0])
                accuracy = scalar((torch.sign(prediction) == data[1]).float().sum()/len(data[1]))
                suffix = 'accuracy' if is_torch else 'nc_accuracy'
                check_close(accuracy, scalar(metrics[split_name+'_'+suffix][-1]), split_name+' accuracy', rtol=0, atol=1e-6)
                half_mse = scalar(torch.sum((prediction-data[1])**2)/(2*len(data[1])))
                if not math.isfinite(half_mse):
                    raise ValueError('Nonfinite prediction loss')
                record[split_name+'_accuracy'] = accuracy
                record[split_name+'_half_mse'] = half_mse
                if split_name == 'train':
                    check_close(scalar(evaluated.objective(*data, ignore_regularizer=True)), half_mse, 'half-squared loss convention')
            if not is_torch:
                model.train(); evaluated.train()
                raw_prediction = model(train[0])
                record['train_mapping_max_absolute_difference'] = scalar(torch.max(torch.abs(raw_prediction-evaluated(train[0]))))
                e_gap, i_gap = model.constraint_gaps(train[0])
                square_gap = scalar(lab.sum(e_gap**2 + lab.smax(i_gap, 0)**2))
                check_close(square_gap, scalar(metrics['train_constraint_gaps'][-1]), 'squared constraint residual', rtol=5e-3, atol=1e-8)
                record['constraint_squared_sum'] = square_gap
                record['constraint_positive_max'] = scalar(torch.max(torch.clamp_min(i_gap, 0)))
                # The training convex expression need not equal its ReLU mapping
                # exactly at a finite constraint tolerance.
                record['stored_patterns'] = int(model.p)
                record['nonzero_weight_groups'] = int(torch.count_nonzero(torch.linalg.vector_norm(model.weights, dim=-1)).item())
            record['passed'] = True
            runs.append(record)
        except Exception as error:
            failures.append({'index': index, 'error': type(error).__name__+': '+str(error)})
    report = {'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
              'expected_configs': len(configs), 'checked_configs': len(runs)+len(failures),
              'passed_configs': len(runs), 'complete': not missing and not failures,
              'missing_indices': missing, 'failures': failures,
              'scope': 'Reload saved local models and recompute regularized ReLU objective, train/test accuracy and half-squared loss; convex constraints and training prediction mapping residuals are recorded.',
              'limit': 'Numerical consistency check only. Finite constraint residuals and success flags do not certify the optimum over all activation patterns.',
              'tolerances': {'objective_and_loss': {'relative':3e-4,'absolute':3e-6},
                             'accuracy': {'relative':0,'absolute':1e-6},
                             'constraint_squared_sum': {'relative':5e-3,'absolute':1e-8}},
              'runs': runs}
    if report['complete']:
        note_path = ROOT/'reproduction/图1完整CPU复现结果.md'
        if note_path.exists():
            note = note_path.read_text(encoding='utf-8').split('\n## 保存模型重载核验')[0]
            convex = [r for r in runs if 'constraint_squared_sum' in r]
            note += ('\n\n## 保存模型重载核验\n\n'
                     f"{len(runs)}/50 个模型从本地保存文件重载，正则化 ReLU 目标、训练测试准确率和半平方损失核对通过。"
                     f"40 个凸模型的约束正部残差平方和最大为 {max(r['constraint_squared_sum'] for r in convex):.6g}；"
                     f"还原前后训练预测最大绝对差为 {max(r['train_mapping_max_absolute_difference'] for r in convex):.6g}。"
                     '有限约束容差下不能声称逐值精确等价。\n\n'
                     '逐模型证据与模型、指标 SHA256 见 artifacts/stage2_model_validation.json。\n')
            note_path.write_text(note, encoding='utf-8')
    destination = ROOT/'reproduction/artifacts/stage2_model_validation.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'runs'}, ensure_ascii=False, indent=2))
    if failures or (missing and not args.allow_partial):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
