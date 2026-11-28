"""Build a local, dependency-free entry point from verified result artifacts."""
from pathlib import Path
import html
import json
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'reproduction/artifacts'
summary_path=ART/'figure1_full_summary.json'
summary=json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else None
names={'SGD':'SGD 两层网络','Random 500':'随机模式 500','Random 1000':'随机模式 1000','Random 10000':'随机模式 10000','Active set':'SGD 发现活动集'}
rows=''
if summary:
    for g in summary['groups']:
        a=g['test_accuracy'];t=g['runner_and_serialization_seconds'];m=g['worker_peak_rss_bytes']
        accuracy=f"{100*a['mean']:.2f}% ± {100*a['sample_std']:.2f}%" if a['sample_std'] is not None else f"{100*a['mean']:.2f}%（单次结果，标准差不适用）"
        rows+=f"<tr><td>{names[g['group']]}</td><td>{g['n']}</td><td>{accuracy}</td><td>{t['mean']:.1f}</td><td>{m['mean']/1024**2:.1f}</td></tr>"
status=f"图 1 已完成 {summary['completed_configs']}/50 组配置" if summary else '第一阶段实验已完成'
report_links=[]
index=['# 阶段报告索引','','报告按可核验的完成阶段生成，不自动发送给导师。','','| 阶段 | 冻结范围 | 可交付文件 |','|---|---|---|']
for stage,prefix,scope in [
    ('阶段一','阶段一_环境文献与小规模复现_','文献与环境、17 组小规模实验、已知限制'),
    ('阶段二','阶段二_图1完整配置与数据验证_','图 1 全部 50 组 CPU 配置、50 个保存模型重算、统计与成本、82 个 UCI 数据集验证')]:
    candidates=sorted((ROOT/'reproduction/reports').glob(prefix+'*.pdf'))
    if not candidates:continue
    pdf=candidates[-1];stem=pdf.stem
    if not all(pdf.with_suffix(ext).exists() for ext in ('.docx','.md')):continue
    base='reproduction/reports/'+stem
    report_links.append(f'<article><h3>{stage}报告</h3><p>{scope}</p><a href="{base}.pdf">阅读 PDF</a><a href="{base}.docx">编辑 Word</a><a href="{base}.md">Markdown</a></article>')
    index.append(f'| {stage} | {scope} | [PDF]({stem}.pdf) / [Word]({stem}.docx) / [Markdown]({stem}.md) |')
index+=['','第一阶段保留首轮快照，后续结果写入第二阶段。第一阶段表中的求解器条件由第二阶段配置审计细化：本次已展开的作者网格明确要求 MOSEK，Gurobi 和 ECOS 只见于通用模板。未来研究阶段尚未执行，不预生成虚构成果。',
        '','每份报告包括本阶段结论、实验与数据范围、固定条件、实际结果、成本、失败或限制、下一步与需要导师讨论的事项。后续阶段的完成标准见 ../研究路线与阶段交付.md。',
        '','通过 reproduction/run_pipeline.ps1 -Action Validate -RefreshReports 从已核验的统计重新生成报告。文档构建使用独立文档 Python 与本机 Word，数值实验使用项目 .venv311。']
(ROOT/'reproduction/reports/阶段报告索引.md').write_text('\n'.join(index)+'\n',encoding='utf-8')
display_date=datetime.now().astimezone().strftime('%Y 年 %m 月 %d 日')
content=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两层 ReLU 凸优化课题成果入口</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f8;color:#182332;font-family:"Microsoft YaHei",Arial,sans-serif;line-height:1.75}}main{{max-width:1150px;margin:auto;padding:42px 28px 60px}}h1{{font-size:30px;line-height:1.4;margin:8px 0 12px}}h2{{font-size:21px;margin:32px 0 12px}}h3{{font-size:18px;margin:0 0 8px}}p{{margin:8px 0 14px}}.eyebrow{{font-size:14px;color:#526376}}.status{{background:#e6f2ee;padding:10px 16px;border-radius:8px;display:inline-block}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}}article,.panel{{background:white;border:1px solid #dce2e8;border-radius:10px;padding:22px}}a{{color:#145b9d;text-decoration:none;overflow-wrap:anywhere}}article a{{display:inline-block;margin-right:20px;font-weight:600}}a:hover{{text-decoration:underline}}table{{width:100%;border-collapse:collapse;background:white;font-size:14px}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dce2e8}}th{{background:#e8edf3}}.scroll{{overflow:auto}}.note{{color:#526376;font-size:14px}}img{{max-width:100%;height:auto;background:white;border-radius:8px}}code{{font-family:Consolas,monospace;font-size:14px}}pre{{background:#eaf0f5;padding:16px;overflow:auto;border-radius:8px;line-height:1.65}}.links{{display:grid;gap:9px}}footer{{margin-top:35px;color:#526376;font-size:13px}}@media print{{body{{background:white}}main{{max-width:none;padding:0}}article,.panel{{break-inside:avoid}}a{{color:inherit}}}}
</style></head><body><main>
<div class="eyebrow">课题实验记录 · {display_date}</div><h1>两层 ReLU 凸优化课题成果入口</h1>
<p>从研究资料、作者代码到可核验的本机实验。本页用于查看结果、准备导师汇报和重新运行。</p><p class="status">{status}</p>
<h2>交给导师的阶段报告</h2><div class="cards">{''.join(report_links)}</div>
<p class="note">报告按真实完成的阶段冻结。后续阶段继续使用结论、方法、证据、限制、下一步的结构；文件不会自动发送给导师。</p>
<h2>实验结果</h2><div class="scroll"><table><thead><tr><th>方法</th><th>配置数</th><th>测试准确率 均值 ± 样本标准差</th><th>完整 runner 秒 均值</th><th>工作集峰值 MiB 均值</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">同一个 data_seed 951；标准差描述算法随机性。活动集共享发现阶段种子。部分批次并行，不能据此宣称严格加速比。完整 runner 包含模式准备、求解与保存，排除 Python 导入；内存来自真实工作进程。</p>
<img src="reproduction/artifacts/figure1_full_summary.png" alt="图 1 配置的分组结果和成本">
<h2>如何打开和重跑</h2><div class="panel"><p>用 Codex 或编辑器打开整个 scnn_experiments 文件夹，Python 解释器选择 <code>.venv311/Scripts/python.exe</code>。已配置的环境可以直接使用。</p>
<pre>powershell -NoProfile -ExecutionPolicy Bypass -File ./reproduction/run_pipeline.ps1 -Action Validate
powershell -NoProfile -ExecutionPolicy Bypass -File ./reproduction/run_pipeline.ps1 -Action RunStage2</pre>
<p class="note">Validate 校验依赖、数据与现有本机结果；RunStage2 执行或续跑实验。新电脑的 results 不随 Git 上传，需要重跑才会有本机原始模型。重建环境见 README_中文.md。</p></div>
<h2>资料与证据</h2><div class="panel links">
<a href="README_中文.md">中文项目说明</a><a href="reproduction/研究资料与实验讲解.md">五篇资料和实验原理讲解</a><a href="reproduction/图1完整CPU复现结果.md">图 1 结果与解释</a><a href="reproduction/作者实验全量盘点.md">作者全部配置及前序依赖</a><a href="reproduction/研究路线与阶段交付.md">研究路线与阶段报告规则</a><a href="reproduction/artifacts/figure1_full_metrics.csv">逐配置 CSV</a><a href="reproduction/artifacts/figure1_full_summary.json">配置核查与完整统计 JSON</a><a href="reproduction/artifacts/stage2_model_validation.json">50 个保存模型的预测与目标重算</a><a href="reproduction/artifacts/实验结果.html">第一阶段 17 组结果</a></div>
<h2>复现范围与后续条件</h2><div class="panel"><p>目前交付图 1 的 CPU 配置复现、官方小测试、线性基线和数据准备。作者全库 26 个命名实验展开 105149 组配置；MNIST、CIFAR、全量 UCI 基准以及 SAR 和 6G 应用尚未完成。</p><p>当前小规模研究无需先更换显卡。图 4 的 CVXPY 对照和表 1 部分锥分解明确需要 MOSEK 及有效许可证；扩展到 SAR 或 6G 时需要明确的物理任务、数据协议和评价指标。公开镜像不保证与作者原始预处理副本逐值一致。</p></div>
<footer>原始模型在 results，数据在 data，Python 环境在 .venv311；这些保留本机。报告和可读结果随个人 Fork 交付，原始论文不上传。</footer>
</main></body></html>'''
(ROOT/'课题成果入口.html').write_text(content,encoding='utf-8')
print('Built local dashboard')
