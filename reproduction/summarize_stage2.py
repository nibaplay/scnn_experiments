"""Audit all Figure 1 CPU outputs and publish comparable, explicitly scoped metrics."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from experiment_utils.configs import expand_config_list,hash_dict
from exp_configs.figure_1 import EXPERIMENTS as AUTHOR
from exp_configs.figure_1_cpu_full import EXPERIMENTS as CPU,cpu_copy
ART=ROOT/'reproduction/artifacts'

def plain(obj):return json.loads(json.dumps(obj))
def scalar(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    arr=np.asarray(value)
    if arr.size!=1:raise ValueError('Expected scalar metric')
    return float(arr.item())
def last(metrics,key):
    values=metrics.get(key,[])
    return scalar(values[-1]) if len(values) else None

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
    expected=expand_config_list(CPU['figure_1_cpu_full'])
    author=expand_config_list(AUTHOR['figure_1'])
    assert len(author)==len(expected)==50
    assert plain(cpu_copy(author))==plain(expected),'CPU configurations changed beyond device substitution'
    manifest=json.loads((ART/'stage2_execution.json').read_text(encoding='utf-8'))
    secondary_path=ART/'stage2_active_execution.json'
    secondary=json.loads(secondary_path.read_text(encoding='utf-8')) if secondary_path.exists() else {'runs':{}}
    rows=[];traces=[];missing=[];issues=[]
    for i,config in enumerate(expected):
        run_id=hash_dict(config);directory=ROOT/'results/figure_1_cpu_full'/run_id
        execution=manifest['runs'].get(str(i),{})
        alternate=secondary['runs'].get(str(i),{})
        metrics_path=directory/'metrics.pkl'
        if alternate.get('metrics_sha256') and metrics_path.exists() and hashlib.sha256(metrics_path.read_bytes()).hexdigest()!=alternate['metrics_sha256']:
            alternate={}
        if (execution.get('state')!='completed' or execution.get('cached')) and alternate.get('state')=='completed' and not alternate.get('cached'):
            execution=alternate
        if execution.get('state')!='completed' or not (directory/'metrics.pkl').exists():
            missing.append(i);continue
        model_filename='model.pt' if config['model']['name']=='torch_mlp' else 'model.pkl'
        assert all((directory/name).exists() for name in ('config.json','metrics.pkl','return_value.pkl',model_filename)), f'Incomplete result artifacts at {i}'
        saved=json.loads((directory/'config.json').read_text(encoding='utf-8'))
        assert saved==plain(config),f'Configuration mismatch at {i}'
        assert execution['run_id']==run_id
        assert not execution.get('cached'),f'Original execution time lost to cache at {i}'
        # Only locally generated pickle files are loaded.
        digest=hashlib.sha256((directory/'metrics.pkl').read_bytes()).hexdigest()
        if execution.get('metrics_sha256'):assert execution['metrics_sha256']==digest,f'Measurement/result fingerprint mismatch at {i}'
        metrics=pickle.loads((directory/'metrics.pkl').read_bytes())
        status=pickle.loads((directory/'return_value.pkl').read_bytes())
        model_name=config['model']['name'];active=bool(config.get('active_set'))
        pattern=config['model'].get('sign_patterns',{})
        group='SGD' if model_name=='torch_mlp' else 'Active set' if active else f"Random {pattern['n_samples']}"
        objective_key='train_objective' if model_name=='torch_mlp' else 'train_nc_objective'
        acc_suffix='accuracy' if model_name=='torch_mlp' else 'nc_accuracy'
        row={'index':i,'run_id':run_id,'metrics_sha256':digest,'group':group,'model':model_name,'seed':config['seed'],
             'effective_global_seed':config['seed']+config['repeat'],
             'pattern_seed':pattern.get('seed'),'patterns_requested':pattern.get('n_samples'),
             'active_set':active,'success':bool(status.get('success')),
             'train_relu_objective':last(metrics,objective_key),'train_native_objective':last(metrics,'train_objective'),
             'train_accuracy':last(metrics,'train_'+acc_suffix),'test_accuracy':last(metrics,'test_'+acc_suffix),
             'train_gradient_norm_metric':last(metrics,'train_grad_norm'),
             'constraint_gap_metric':last(metrics,'train_constraint_gaps'),
             'active_groups':last(metrics,'active_neurons'),'zero_group_fraction':last(metrics,'group_sparsity'),
             'logged_solver_seconds':sum(scalar(x) for x in metrics['time']),
             'runner_and_serialization_seconds':execution['runner_and_serialization_seconds'],
             'process_wall_seconds':execution['process_wall_seconds'],
             'worker_peak_rss_bytes':execution['memory']['peak_rss_bytes'],
             'worker_peak_commit_bytes':execution['memory']['peak_commit_bytes'],
             'monitor_version':execution.get('monitor_version','launcher_only_v1'),
             'execution_manifest':'stage2_active_execution.json' if execution is alternate else 'stage2_execution.json',
             'iterations_or_epochs':status.get('total_inner_iterations',status.get('iterations',status.get('epochs')))}
        for key in ('train_relu_objective','train_native_objective','train_accuracy','test_accuracy','train_gradient_norm_metric','constraint_gap_metric','logged_solver_seconds','runner_and_serialization_seconds','process_wall_seconds'):
            if row[key] is not None:assert math.isfinite(row[key]),f'Nonfinite {key} at {i}'
        for key in ('train_accuracy','test_accuracy'):assert 0<=row[key]<=1
        assert row['worker_peak_rss_bytes']>50*1024**2,'Worker memory counter appears to describe only the launcher'
        if not row['success']:issues.append({'index':i,'exit_status':status})
        # Actual stored pattern count; unlike requested patterns, includes discovery additions.
        if model_name!='torch_mlp':
            model=pickle.loads((directory/'model.pkl').read_bytes())
            row['stored_patterns']=int(model.p)
            del model
        else:row['stored_patterns']=None
        rows.append(row)
        traces.append((row,metrics,objective_key))
    if missing and not args.allow_partial:raise RuntimeError(f'Incomplete Figure 1: {len(rows)}/50; missing indices {missing}')
    fields=list(rows[0]) if rows else []
    with (ART/'figure1_full_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    grouped=[]
    order=['SGD','Random 500','Random 1000','Random 10000','Active set']
    stat_keys=['test_accuracy','train_accuracy','train_relu_objective','runner_and_serialization_seconds','process_wall_seconds','logged_solver_seconds','worker_peak_rss_bytes','worker_peak_commit_bytes','stored_patterns']
    for group in order:
        part=[r for r in rows if r['group']==group]
        if not part:continue
        item={'group':group,'n':len(part),'successful':sum(r['success'] for r in part)}
        for key in stat_keys:
            vals=[r[key] for r in part if r[key] is not None]
            if vals:item[key]={'mean':float(np.mean(vals)),'sample_std':float(np.std(vals,ddof=1)) if len(vals)>1 else None,'min':min(vals),'max':max(vals)}
        grouped.append(item)
    parallel_batches=any(r['execution_manifest']=='stage2_active_execution.json' for r in rows)
    legacy_monitor=any(r['monitor_version']=='launcher_only_v1' for r in rows)
    notes=[
        'Data seed 951 is shared by all configurations: 250 train, 250 test, 50 input features, 100 teacher units, kappa 10, lambda 1e-4, float32 CPU, four numeric threads.',
        'Only device CUDA -> CPU is changed in the full author grid; the separately documented repository half-squared-loss and interface fixes apply.',
        'Ten pattern seeds or SGD initialization seeds are algorithmic repetitions on ONE fixed data draw, not ten independent data splits.',
        'The author active-set configuration keeps outer seed 778 and repeat 1 in all ten runs. The runner seeds discovery from that outer configuration. Only the initial sampler seed varies; these are NOT ten independent SGD discovery runs.',
        'runner_and_serialization_seconds measures data loading, pattern discovery/sampling, optimizer, metric logging, model conversion and saving, after Python imports. process_wall_seconds additionally includes interpreter startup/imports and parent sampling overhead.',
        'logged_solver_seconds is the sum of saved iteration times. Active-set metrics contain only the final convex phase and exclude SGD discovery.',
        'worker_peak_rss_bytes is PeakWorkingSetSize queried inside the actual worker; peak_commit is PeakPagefileUsage and is a different counter. Neither is total system RAM usage.',
        ('The first execution parent sampled only the Windows venv launcher (~4 MiB), so its memory-limit enforcement did not cover the worker. Do NOT report sampled_process_peak_rss_bytes as experiment memory for v1 records. A process-tree monitor was subsequently corrected and independently checked.' if legacy_monitor else 'All selected execution records use the process-tree parent monitor; memory table uses worker self-reported peaks.'),
        'success means the configured stopping procedure reports success; finite sampled patterns do not establish the optimum over all possible patterns. Hardware/precision/algorithm fixes prevent a claim of exact paper numbers.',
        ('The active-set batch was executed concurrently in a separate measured process while the random-10000 batch ran. Each worker used four threads; overlap and changing workstation load limit between-group latency comparisons.' if parallel_batches else 'Selected records come from the primary batch; shared workstation background load still limits between-group latency comparisons.'),
        'Timings were measured on this shared workstation and include logging overhead; they are descriptive, without confidence claims for speedups.'
    ]
    report={'date':datetime.now().astimezone().date().isoformat(),'generated_at':datetime.now().astimezone().isoformat(timespec='seconds'),'complete':not missing,'expected_configs':50,'completed_configs':len(rows),'successful_configs':sum(r['success'] for r in rows),'missing_indices':missing,'issues':issues,
            'parallel_batches':parallel_batches,'legacy_parent_monitor_records':sum(r['monitor_version']=='launcher_only_v1' for r in rows),
            'configuration_contract':'All 50 configurations match the expanded author Figure 1 after recursive CUDA-to-CPU substitution only.',
            'statistics':'Arithmetic mean and sample standard deviation ddof=1. All completed runs included; n reported per group.',
            'groups':grouped,'runs':rows,'notes':notes}
    (ART/'figure1_full_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=dict(zip(order,['#565F70','#2978B4','#20A293','#7966AB','#D47932']))
    fig,axes=plt.subplots(2,2,figsize=(12,8.0),constrained_layout=True)
    labels=[r['group'] for r in grouped];xx=np.arange(len(labels))
    for ax,key,mult,ylabel in [(axes[0,0],'test_accuracy',100,'Test accuracy (%)'),(axes[0,1],'train_relu_objective',1,'Regularized objective in ReLU form'),(axes[1,0],'runner_and_serialization_seconds',1,'Runner and serialization (seconds)'),(axes[1,1],'worker_peak_rss_bytes',1/1024**2,'Worker peak working set (MiB)')]:
        means=[r[key]['mean']*mult for r in grouped];std=[(r[key]['sample_std'] or 0)*mult for r in grouped]
        ax.bar(xx,means,yerr=std,capsize=4,color=[colors[x] for x in labels],width=.65)
        ax.set_xticks(xx,[x.replace(' ','\n') for x in labels],fontsize=9);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        if key=='test_accuracy':ax.set_ylim(70,101)
        if key in ('train_relu_objective','runner_and_serialization_seconds'):ax.set_yscale('log')
    fig.suptitle(f'Figure 1 CPU | {len(rows)}/50 configurations | mean and sample SD',fontsize=14)
    fig.supxlabel('One fixed synthetic data draw. Active-set discovery seed is shared in the author configuration.',fontsize=9)
    fig.savefig(ART/'figure1_full_summary.png',dpi=175);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),constrained_layout=True)
    shown=set()
    for row,metrics,obj in traces:
        t=np.cumsum([scalar(x) for x in metrics['time']])
        for ax,key in [(axes[0],obj),(axes[1],'train_grad_norm')]:
            vals=[scalar(x) for x in metrics[key]];n=min(len(t),len(vals))
            ax.plot(t[:n],vals[:n],color=colors[row['group']],alpha=.45,linewidth=.8,label=row['group'] if ax is axes[0] and row['group'] not in shown else None)
        shown.add(row['group'])
    for ax,ylabel in zip(axes,['Regularized objective in ReLU form','Recorded squared gradient / mapping metric']):
        ax.set_xscale('symlog',linthresh=.01);ax.set_yscale('log');ax.set_xlabel('Logged solver phase (seconds, symlog)');ax.set_ylabel(ylabel);ax.grid(alpha=.2)
    axes[0].legend(fontsize=9)
    fig.suptitle('Figure 1 CPU | every completed trajectory')
    fig.supxlabel('Active-set time excludes discovery; gradient metrics differ by solver. Curves are not end-to-end speed comparisons.',fontsize=9)
    fig.savefig(ART/'figure1_full_curves.png',dpi=175);plt.close(fig)
    lines=['# 图 1 完整配置的 CPU 复现结果','',f"日期 {report['date']}；完成 {len(rows)}/50 组，success 标记 {report['successful_configs']}/{len(rows)}。",'',
           '保留作者图 1 的全部配置组合与迭代预算，将 CUDA 改为 CPU；使用已记录的三处接口与损失修复。不是论文全部图表的复现。','',
           '| 方法 | 组数 | 测试准确率 均值 ± 标准差 | ReLU 目标 均值 ± 标准差 | 完整 runner 秒 | 工作集峰值 MiB 均值 |','|---|---:|---:|---:|---:|---:|']
    for g in grouped:
        def fmt(k,mult=1,dec=2):
            s=g[k];return f"{s['mean']*mult:.{dec}f} ± {(s['sample_std'] or 0)*mult:.{dec}f}"
        lines.append(f"| {g['group']} | {g['n']} | {fmt('test_accuracy',100)}% | {fmt('train_relu_objective',1,6)} | {fmt('runner_and_serialization_seconds')} | {fmt('worker_peak_rss_bytes',1/1024**2)} |")
    lines+=['','标准差使用 ddof=1；是同一份数据上的算法随机性，不是跨数据划分的泛化不确定性。作者活动集十组共享发现阶段种子，只改变初始随机采样种子，不能称为十次独立 SGD 发现。','',
            '![分组结果](artifacts/figure1_full_summary.png)','![完整轨迹](artifacts/figure1_full_curves.png)','',
            '## 时间与内存口径','',
            '活动集与部分 10000 模式实验在同机并行，各使用 4 个数值线程；方法间墙钟比较受到并行负载影响，不据此宣称严格加速比。完整 runner 包含加载数据、模式发现或采样、求解、指标计算和结果保存，排除 Python 启动与导入。进程墙钟另含启动与导入。保存的 solver time 仅为迭代阶段，活动集不含发现阶段。','',
            '工作集峰值来自真实工作进程内部的 Windows PeakWorkingSetSize。首轮父进程监测只看到了虚拟环境启动器，约 4 MiB 的那个值不能作为实验内存，首轮内存限额也未覆盖真实子进程。进程树监测已修正并另行验证。','',
            '## 结果边界','',
            'success 为求解代码的停止标记，有限模式的成功求解不证明全模式空间全局最优。固定测试数据、单输出平方损失、CPU float32 与已修复的损失约定均限制了结论范围。','',
            '逐配置数据见 artifacts/figure1_full_metrics.csv；完整配置核查与口径说明见 artifacts/figure1_full_summary.json。']
    (ROOT/'reproduction/图1完整CPU复现结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('runs','notes','groups')},ensure_ascii=False,indent=2))
    for group in grouped:print(group['group'],group['n'],group['test_accuracy'])
if __name__=='__main__':main()
