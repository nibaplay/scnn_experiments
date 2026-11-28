"""Inventory author config grids without running their optimization jobs."""
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
from collections import Counter
import cvxpy
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from experiment_utils.configs import expand_config_list
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'reproduction/artifacts'
EXTRA = {'figure_1_cpu.py','figure_1_cpu_full.py','test_final_cpu.py'}
DEPENDENCIES = {
 'table_2_final': ['table_2_gs', 'extract_table_2_best_params.py'],
 'table_3_nc_relu_gs': ['table_3_relu_gs', 'replace src_dir with local result directory'],
 'table_3_grelu_final': ['table_3_grelu_gs','extract_table_3_best_params.py'],
 'table_3_relu_final': ['table_3_relu_gs','extract_table_3_best_params.py'],
 'table_3_relu_support': ['table_3_relu_gs','extract_table_3_best_params.py'],
 'table_3_nc_relu_final': ['table_3_relu_support','table_3_nc_relu_gs','extract_table_3_best_params.py','replace src_dir with local result directory'],
 'figure_4_nc_relu': ['figure_4_relu','replace src_dir with local result directory'],
}
def names(value):
    if isinstance(value, dict):
        return [value.get('name', 'unnamed')]
    if isinstance(value, (list,tuple)):
        return [n for v in value for n in names(v)]
    return [str(value)]

def nested_values(value, key):
    if isinstance(value, dict):
        if key in value:yield value[key]
        for child in value.values():yield from nested_values(child, key)
    elif isinstance(value,(list,tuple)):
        for child in value:yield from nested_values(child, key)

records = []
for path in sorted((ROOT/'scripts/exp_configs').glob('*.py')):
    if path.stem == '__init__':
        continue
    spec = importlib.util.spec_from_file_location('inventory_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, raw in module.EXPERIMENTS.items():
        items = expand_config_list(raw)
        datasets = sorted({x['data']['name'] for x in items})
        synth = {'synthetic_classification','synthetic_regression','sparse_regression'}
        def available(n):
            if n in synth:return True
            if n=='mnist':return all((ROOT/'data/pytorch/MNIST/raw'/f).exists() for f in ('train-images-idx3-ubyte','train-labels-idx1-ubyte','t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte'))
            if n=='cifar_10':return all((ROOT/'data/pytorch/cifar-10-batches-py'/f).exists() for f in ('test_batch',*[f'data_batch_{i}' for i in range(1,6)]))
            return (ROOT/'data/uci/datasets'/n/(n+'.txt')).exists()
        missing = [n for n in datasets if not available(n)]
        devices = sorted({x.get('device','cpu') for x in items})
        flags = []
        if missing: flags.append('缺少部分数据')
        if 'cuda' in devices: flags.append('原配置使用 CUDA 当前需适配或 GPU 环境')
        if name in DEPENDENCIES: flags.append('依赖前序结果')
        required_solvers=sorted({solver.upper() for item in items for solver in nested_values(item,'solver') if isinstance(solver,str)})
        missing_solvers=sorted(set(required_solvers)-set(cvxpy.installed_solvers()))
        licensed_solvers=sorted(set(required_solvers)&{'MOSEK','GUROBI'})
        author_paths=sorted({value for item in items for value in nested_values(item,'src_dir') if isinstance(value,str) and value.startswith('/scratch/')})
        if author_paths: flags.append('配置含作者绝对路径 需替换为本机前序结果')
        if missing_solvers: flags.append('缺少求解器 '+', '.join(missing_solvers))
        if licensed_solvers: flags.append('相应对比需有效许可证 '+', '.join(licensed_solvers))
        records.append({'experiment':name,'source':str(path.relative_to(ROOT)).replace('\\','/'),
            'author_configuration':path.name not in EXTRA,'expanded_count':len(items),
            'datasets':datasets,'missing_datasets':missing,'devices':devices,
            'model_types':sorted({n for x in items for n in names(x['model'])}),
            'methods':sorted({n for x in items for n in names(x['method'])}),
            'prerequisites':DEPENDENCIES.get(name,[]),'required_cvxpy_solvers':required_solvers,
            'missing_cvxpy_solvers':missing_solvers,'licensed_solvers':licensed_solvers,
            'author_absolute_paths':author_paths,'conditions':flags,
            'local_completed_records':len(list((ROOT/'results'/name).glob('*/return_value.pkl')))})
missing = sorted({d for r in records if r['author_configuration'] for d in r['missing_datasets']})
report = {'date':datetime.now().astimezone().date().isoformat(),'count_definition':'Expanded configuration combinations; regularization paths can contain additional optimization solves. This is not a run count.',
    'author_group_count':sum(r['author_configuration'] for r in records),
    'author_expanded_configs':sum(r['expanded_count'] for r in records if r['author_configuration']),
    'installed_cvxpy_solvers':cvxpy.installed_solvers(),'missing_author_datasets':missing,
    'author_explicit_solvers':sorted({solver for record in records if record['author_configuration'] for solver in record['required_cvxpy_solvers']}),
    'solver_scope_note':'The expanded author experiments explicitly use MOSEK. ECOS and Gurobi also occur in defaults.py, but that template expands to no named experiment.',
    'experiments':records}
(ART/'experiment_inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 作者实验全量盘点','',f"日期：{report['date']}。仅展开配置并核对依赖，不表示下表实验已运行。",
       f"作者配置共 {report['author_group_count']} 个命名实验，展开 {report['author_expanded_configs']:,} 组。部分正则化路径配置内部还有多个求解步骤，因此实际求解次数可能更多。",'',
       '| 实验名称 | 展开配置数 | 数据集数 | 当前条件 |','|---|---:|---:|---|']
for r in records:
    if r['author_configuration']:
        lines.append(f"| {r['experiment']} | {r['expanded_count']:,} | {len(r['datasets'])} | {'；'.join(r['conditions']) or '可在当前 CPU 环境评估'} |")
lines += ['', '## 缺少的数据', '', ', '.join(missing) or '无', '', '## 必须遵循的顺序', '']
for name, need in DEPENDENCIES.items(): lines.append(f"- {name}：先完成 {' → '.join(need)}。")
lines += ['', '## 当前求解器', '', ', '.join(report['installed_cvxpy_solvers']), '',
          '已展开的作者网格中，图 4 的 CVXPY 对照和表 1 部分分解明确使用 MOSEK，需安装及有效许可证。Gurobi 与 ECOS 出现在 defaults.py 的通用模板，当前已展开的命名实验没有要求它们。改用其他求解器属于实验变更，应单列结果。',
          'CUDA 是原配置的软件要求；部分实验可以改用 CPU，因此不能把独立显卡写成所有实验的硬性要求。',
          'UCI 文件必须满足当前加载器的元数据与预处理格式。换成 sklearn 的同名数据集不保证等价。',
          '完整数据集名单、源文件、前序依赖与本机已有记录数见 artifacts/experiment_inventory.json。','']
(ROOT/'reproduction/作者实验全量盘点.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='experiments'},ensure_ascii=False,indent=2))
