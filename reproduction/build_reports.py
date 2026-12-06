"""Build evidence-based advisor reports with bundled Python and python-docx.

The first-stage report is a fixed 17-run snapshot. Later reports read completed
stage summaries and frozen audit results. PDFs are exported from these same DOCX files by Word.
"""
import argparse
import json
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reproduction/reports'
OUT.mkdir(exist_ok=True)
ART=ROOT/'reproduction/artifacts'


def text(s):return {'kind':'text','text':s}
def table(headers,rows,widths):return {'kind':'table','headers':headers,'rows':rows,'widths':widths}
def heading(s):return {'kind':'heading','text':s}
def image(name,caption):return {'kind':'image','name':name,'caption':caption}
def links(*items):return {'kind':'links','items':items}
def command(s):return {'kind':'command','text':s}


def font(run,size=None,bold=None):
    run.font.name='Microsoft YaHei'
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    if size:run.font.size=Pt(size)
    if bold is not None:run.bold=bold
    run.font.color.rgb=RGBColor(0,0,0)


def hyperlink(paragraph,label,target):
    element=OxmlElement('w:hyperlink')
    element.set(qn('r:id'),paragraph.part.relate_to(target,RT.HYPERLINK,is_external=True))
    run=paragraph.add_run(label)
    font(run)
    run.font.color.rgb=RGBColor(0x14,0x5B,0x9D)
    run.underline=True
    element.append(run._element)
    paragraph._p.append(element)

def build(stem,title,subtitle,pages):
    doc=Document()
    sec=doc.sections[0]
    sec.page_height=Cm(29.7); sec.page_width=Cm(21)
    sec.top_margin=Cm(1.9); sec.bottom_margin=Cm(1.8)
    sec.left_margin=Cm(2.0); sec.right_margin=Cm(2.0)
    normal=doc.styles['Normal']
    normal.font.name='Microsoft YaHei';normal.font.size=Pt(10.5)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    normal.paragraph_format.line_spacing=1.22
    normal.paragraph_format.space_after=Pt(7)
    for style_name,sz in [('Title',22),('Heading 1',14),('Heading 2',12)]:
        st=doc.styles[style_name];st.font.name='Microsoft YaHei';st.font.size=Pt(sz);st.font.color.rgb=RGBColor(0,0,0)
        st.element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
        for border in list(st.element.xpath('.//w:pBdr')):
            border.getparent().remove(border)
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    font(footer.add_run('课题阶段成果  |  '),8)
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    markdown=['# '+title,'',subtitle,'']
    doc.add_paragraph(title,'Title')
    doc.add_paragraph(subtitle)
    for i,page in enumerate(pages):
        if i:doc.add_page_break()
        for item in page:
            if item['kind']=='heading':
                doc.add_paragraph(item['text'],'Heading 1');markdown+=['## '+item['text'],'']
            elif item['kind']=='text':
                p=doc.add_paragraph(item['text'])
                for r in p.runs:font(r)
                markdown += [item['text'],'']
            elif item['kind']=='links':
                p=doc.add_paragraph()
                for j,(label,target) in enumerate(item['items']):
                    if j:p.add_run(' / ')
                    hyperlink(p,label,target)
                markdown += [' / '.join(f'[{label}]({target})' for label,target in item['items']),'']
            elif item['kind']=='command':
                p=doc.add_paragraph()
                for line in item['text'].splitlines():
                    if p.runs:p.runs[-1].add_break()
                    r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(9)
                markdown += ['```powershell',item['text'],'```','']
            elif item['kind']=='table':
                t=doc.add_table(rows=1,cols=len(item['headers']));t.style='Table Grid';t.autofit=False
                for column,width in zip(t.columns,item['widths']):column.width=Cm(width)
                borders=OxmlElement('w:tblBorders')
                for edge in ('top','left','bottom','right','insideH','insideV'):
                    border=OxmlElement('w:'+edge)
                    for attr,value in (('val','single'),('sz','4'),('color','D9D9D9')):border.set(qn('w:'+attr),value)
                    borders.append(border)
                t._tbl.tblPr.append(borders)
                for j,(cell,h) in enumerate(zip(t.rows[0].cells,item['headers'])):
                    cell.width=Cm(item['widths'][j]);cell.text=h;cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    for r in cell.paragraphs[0].runs:font(r,9.2,True)
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8EEF5');cell._tc.get_or_add_tcPr().append(shade)
                repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
                for row in item['rows']:
                    cells=t.add_row().cells
                    for j,(cell,value) in enumerate(zip(cells,row)):
                        cell.width=Cm(item['widths'][j]);cell.text=str(value);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                        for p in cell.paragraphs:
                            p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
                            for r in p.runs:font(r,9.2)
                    no_split=OxmlElement('w:cantSplit');t.rows[-1]._tr.get_or_add_trPr().append(no_split)
                markdown += ['| '+' | '.join(item['headers'])+' |','|'+'---|'*len(item['headers'])]
                markdown += ['| '+' | '.join(map(str,row))+' |' for row in item['rows']]+['']
            elif item['kind']=='image':
                path=ART/item['name']
                if path.exists():
                    picture=doc.add_picture(str(path),width=Cm(16.7))
                    picture._inline.docPr.set('descr',item['caption'])
                    doc.paragraphs[-1].paragraph_format.keep_with_next=True
                    p=doc.add_paragraph(item['caption'])
                    for r in p.runs:font(r,9)
                    markdown += ['!['+item['caption']+'](../artifacts/'+item['name']+')','']
    doc.core_properties.title=title
    doc.core_properties.subject='导师阶段汇报与可复现证据'
    doc.core_properties.author='课题实验记录'
    doc.save(OUT/(stem+'.docx'))
    (OUT/(stem+'.md')).write_text('\n'.join(markdown),encoding='utf-8')
    print('Built',stem)


def stage1():
    inv=json.loads((ART/'experiment_inventory.json').read_text(encoding='utf-8'))
    pages=[[
        heading('本阶段结论'),
        text('本阶段已建立两层 ReLU 凸优化课题的本地研究与复现入口，完成五篇资料的整理、独立 Python 环境、公开数据校验及 17 组小规模实验。结果证明当前代码能够在本机 CPU 上运行，但尚不足以认定凸方法在泛化性能或端到端速度上优于 SGD。'),
        text('汇报日期为 2026 年 11 月 27 日。本报告冻结记录 2026 年 11 月 26 日完成的 17 组实验；正在扩大的图 1 实验在下一阶段单独报告，避免把计划写成成果。'),
        heading('已完成的工作与证据'),
        table(['工作','已完成内容','证据'],[
            ['文献整理','五篇 PDF 可读；两份 CAJ 有对应 PDF；全文提取已保存','文献清单.json 与研究资料与实验讲解.md'],
            ['环境配置','Python 3.11.9 独立环境与 CPU 依赖；依赖一致性通过','requirements-win-cpu.lock.txt 与 environment.json'],
            ['代码修复','数据后端转换、活动集解包、平方损失缩放三处兼容问题','verify_contracts.py 与 Git 提交'],
            ['实验运行','官方小测试 10 组、留出评估 2 组、图 1 子集 5 组','metrics.csv 与 metrics_and_configs.json'],
            ['版本管理','个人 Fork 与本地仓库建立，首轮成果已发布','nibaplay/scnn_experiments，首轮提交 6a12a2e'],
        ],[2.2,8.0,6.5]),
        text('研究入口选择：以两层 ReLU 的激活模式、凸重写和组稀疏为主线；SAR 与 6G 作为需要独立物理模型的后续应用。当前不把这五篇资料视为同一套可直接执行的算法。')
    ],[
        heading('实验方法与主要结果'),
        text('两层 ReLU 网络的训练同时包含权重与激活区域选择。固定一组激活模式后，可构造带锥约束和组正则的凸子问题；有限模式采样得到的是受限问题。SGD 直接训练非凸网络；活动集方法先由 SGD 发现模式，再求解凸模型。'),
        table(['任务与模型','训练准确率','独立测试准确率'],[
            ['合成数据 SGD 种子 650','99.60%','89.60%'],['合成数据 SGD 种子 651','100.00%','92.40%'],['合成数据 SGD 种子 652','100.00%','93.20%'],
            ['合成数据 随机凸 ReLU 500 模式','100.00%','92.40%'],['合成数据 活动集凸 ReLU','100.00%','89.60%'],
            ['breast-cancer Gated ReLU','98.69%','64.91%  37/57'],['breast-cancer 凸 ReLU','66.81%','68.42%  39/57'],['breast-cancer 训练多数类基线','不适用','71.93%  41/57'],
        ],[9.0,3.3,4.4]),
        text('合成数据为 250 个训练样本和 250 个测试样本，50 个特征，教师模型 100 个隐藏单元。breast-cancer 共 286 个样本、9 个特征；选参阶段使用 184 个训练样本和 45 个验证样本，最终以 229 个样本重新训练，在 57 个留出样本上评估。'),
        heading('结果应如何解释'),
        text('17 组求解器均报告达到代码中的成功条件，但 UCI 两个最终模型没有超过多数类基线。合成数据也没有显示凸方法统一优于 SGD。活动集旧日志仅记录最后的凸优化阶段，不能据此比较端到端效率。'),
        text('随机模式受限问题的求解成功不等于穷尽所有激活模式后的全局最优。图 1 子集只使用 3 个 SGD 种子和 500 个随机请求模式，因此没有声称完整复现论文图 1。')
    ],[
        heading('本地五篇资料与课题的关系'),
        table(['资料','关注内容','在课题中的用途'],[
            ['王铎 ReLU 自适应优化','目标传播、分层局部目标、自适应步长','理解训练优化；其目标传播算法尚未实现'],
            ['梁祎 ReLU 最优函数逼近','分段线性表示、节点选择与逼近误差','区分表达误差与优化误差；可扩展函数逼近实验'],
            ['张辉 深度学习稀疏优化','结构稀疏、训练压缩、非凸组计数','与 SCNN 凸组正则对照，研究有效神经元数量'],
            ['杨卫星 SAR 二维三维成像','稀疏测量与重建、成像评价','需要另建测量算子、复数观测与成像数据'],
            ['郭旭沨 6G 智能天线','阵列场景中的稀疏信号处理','需要明确阵列几何、信道模型与任务指标'],
        ],[4.9,5.8,6.0]),
        heading('当前建议的研究问题'),
        text('在固定训练数据、正则化和计算预算下，比较随机激活模式与 SGD 发现模式的效果。关心的量包括优化目标、训练及测试表现、有效组数、运行时间和峰值内存。先建立可靠基线，再考虑自适应增加模式。'),
        text('这是一条待检验的研究路线，不是已验证的新算法或创新性结论。若进一步结合函数逼近，可从一维已知目标函数开始；若结合 SAR 或 6G，应先选择其中一个明确应用。'),
        heading('依据与参考'),
        text('作者论文：Mishkin、Sahiner、Pilanci，Fast Convex Optimization for Two-Layer ReLU Networks: Equivalent Model Classes and Cone Decompositions，arXiv 2202.01331v4，2025 年 4 月 8 日。作者实验代码为 pilancilab/scnn_experiments，复现基准提交为 5833349ddc5408d5f453ae4a18bbf5552fa778fe。'),
        text('本地资料的摘要、方法与实验差异详见研究资料与实验讲解.md；文件哈希和 PDF 页数见文献清单.json。原始论文 PDF 保留本地，没有上传到个人 Fork。')
    ],[
        heading('结果图表'),
        image('synthetic_cpu.png','图 1 子集。活动集时间仅包含凸优化阶段，未计入前置 SGD 模式发现。'),
        image('uci_validation.png','UCI 验证集选参和组稀疏变化。验证集曲线不代表最终测试性能。')
    ],[
        heading('已知限制与必须满足的条件'),
        text(f"作者仓库经配置展开共包含 {inv['author_group_count']} 个命名实验和 {inv['author_expanded_configs']:,} 组配置。配置数量不等于实际求解次数，正则化路径内部还可能包含多次优化。首轮 17 组结果只覆盖很小一部分。"),
        table(['环节','条件或限制','处理方式'],[
            ['本机继续研究','i5-13500H 与 16 GB 内存，无 CUDA；小规模已能运行','先在 CPU 上逐步扩大，测实际耗时和内存'],
            ['作者其余实验','部分数据未下载；有前序结果依赖和作者绝对路径','按全量盘点逐项准备，不直接执行十万组配置'],
            ['特定求解器对比','本机无 MOSEK、Gurobi 和 ECOS','安装对应求解器；商业求解器需有效许可证，或单列替代求解器结果'],
            ['严格数值对照','公开镜像一致，但未证明与作者当年副本一致','保留数据哈希与版本差异；不声称逐值一致'],
            ['SAR 或 6G 应用','尚未选定物理任务和数据协议','下一阶段选定测量模型、数据与评价指标'],
        ],[3.2,7.0,6.5]),
        heading('下一阶段交付'),
        text('补齐图 1 的 10 个随机种子和 500、1000、10000 三档随机模式，保留作者的样本维度和迭代预算，改为本机 CPU 运行。记录完整运行时间、求解器阶段时间和内存占用；同时补充全量实验的执行顺序与数据清单。'),
        text('第二阶段报告将给出均值、标准差、失败或未收敛项、相对首轮的新增证据，以及仍未满足的条件。后续报告按真实完成的阶段生成；尚未收到固定提交周期，因此当前不设置日历提醒，也不自动发送给导师。')
    ]]
    build('阶段一_环境文献与小规模复现_20261127','两层 ReLU 凸优化课题阶段一报告','环境建立 文献整理与小规模实验验证  |  汇报对象 导师  |  2026 年 11 月 27 日',pages)


def stage2():
    summary=json.loads((ART/'figure1_full_summary.json').read_text(encoding='utf-8'))
    if not summary['complete']:raise RuntimeError('Stage two report requires all 50 completed configurations')
    baseline=json.loads((ART/'baselines.json').read_text(encoding='utf-8'))
    datasets=json.loads((ART/'uci_loading_validation.json').read_text(encoding='utf-8'))
    inventory=json.loads((ART/'experiment_inventory.json').read_text(encoding='utf-8'))
    validation=json.loads((ART/'stage2_model_validation.json').read_text(encoding='utf-8'))
    if not validation['complete'] or validation['passed_configs'] != 50:
        raise RuntimeError('Stage two report requires all 50 saved-model prediction checks')
    evidence={r['run_id']:r for r in validation['runs']}
    if len(evidence) != 50 or set(evidence) != {r['run_id'] for r in summary['runs']}:
        raise RuntimeError('Saved-model validation does not match summary configurations')
    for row in summary['runs']:
        if evidence[row['run_id']].get('metrics_sha256') != row['metrics_sha256']:
            raise RuntimeError('Saved-model validation is stale relative to published metrics')
    convex_checks=[r for r in validation['runs'] if 'constraint_squared_sum' in r]
    max_constraint=max(r['constraint_squared_sum'] for r in convex_checks)
    max_mapping=max(r['train_mapping_max_absolute_difference'] for r in convex_checks)
    groups=summary['groups'];runs=summary['runs']
    cn={'SGD':'SGD 两层网络','Random 500':'随机模式 500','Random 1000':'随机模式 1000','Random 10000':'随机模式 10000','Active set':'SGD 发现活动集'}
    def pm(group,key,mult=1,places=2):
        value=group[key]
        return f"{mult*value['mean']:.{places}f} ± {mult*(value['sample_std'] or 0):.{places}f}"
    best=max(groups,key=lambda g:g['test_accuracy']['mean'])
    maxrss=max(r['worker_peak_rss_bytes'] for r in runs)/1024**2
    maxwall=max(r['process_wall_seconds'] for r in runs)
    pages=[[
        heading('本阶段结论'),
        text(f"已在本机 CPU 完成作者图 1 的全部 50 组配置，{summary['successful_configs']} 组返回 success。保留作者的样本、种子、随机模式预算和迭代预算，将 CUDA 设备替换为 CPU，并使用第一阶段已验证的接口与平方损失修复。这是图 1 配置范围的复现，不是整篇论文全部图表的复现。"),
        text(f"在同一份合成测试数据上，平均准确率最高的组为{cn[best['group']]}，{pm(best,'test_accuracy',100)}%。该比较描述本次结果，不构成跨数据泛化优势或统计显著性的证明。增加模式数量主要扩大可求解的表示空间，测试准确率是否随之提高需要实际检验。"),
        table(['方法','配置数','测试准确率 百分比','ReLU 目标'],[[cn[g['group']],g['n'],pm(g,'test_accuracy',100),pm(g,'train_relu_objective',1,6)] for g in groups],[4.3,1.6,5.0,5.8]),
        text('表中为算术均值 ± 样本标准差，标准差分母使用 n−1。十组结果共享 data_seed 951，所以衡量的是同一份数据上的算法随机性。活动集十组还共享前置 SGD 发现种子，不能解释成十次独立的发现实验。'),
        heading('新增的可提交成果'),
        text('本阶段新增逐配置 CSV、全轨迹图、真实工作进程峰值内存、完整计时和 50 个保存模型的重载核验；另补充线性基线，并完成作者所需 82 个 UCI 数据集的下载校验和实际加载验证。')
    ],[
        heading('实验研究什么'),
        text('同一个两层 ReLU 学习问题可以从网络参数训练，也可以先固定训练样本上的激活模式，再在对应的锥约束下求解凸问题。有限模式集合可以被可靠求解，但它仍可能遗漏其他有价值的激活模式。'),
        table(['项目','本次固定设置'],[
            ['数据','合成二分类；250 训练样本与 250 测试样本；输入维度 50；生成器 data_seed 951；条件参数 κ 为 10'],
            ['教师与正则','教师网络隐藏单元 100；正则 λ 为 0.0001；单输出平方误差约定为 SSE 除以 2n'],
            ['SGD','学生隐藏单元 100；初始学习率 10；每批比例 0.1；最多 1000 epoch；保留作者的衰减策略'],
            ['随机凸模型','分别请求 500、1000、10000 个随机模式；各使用作者的十个采样种子；增广拉格朗日与 FISTA 子问题'],
            ['活动集','先运行 SGD 观察激活历史，再向 100 个初始采样模式添加发现的模式，最后求解凸模型'],
            ['计算环境','Python 3.11.9；CPU float32；每个工作进程限制四个数值线程；具体依赖和代码基准已记录'],
        ],[3.1,13.6]),
        heading('保留并说明的配置细节'),
        text('作者活动集配置的外层 seed 均为 778，repeat 为 1，实际 runner 使用外层相加后的种子。十组只改变初始采样种子；本次没有把它改成十个独立 SGD 种子。若下一阶段评估发现过程的稳定性，应新增独立发现种子的受控实验，并与作者配置分开命名。'),
        text('已逐项检查 50 组 CPU 配置与作者配置相符，仅递归替换 device。50 个模型均从保存文件重载，重新计算正则化 ReLU 目标、训练与测试准确率和半平方损失，与日志核对通过；模型与指标哈希均已保存。')
    ],[
        heading('优化轨迹与解释'),
        image('figure1_full_curves.png','每条细线对应一个完成的配置。横轴是保存的求解器阶段时间；活动集不含前置发现，不能据此直接计算端到端加速比。'),
        table(['方法','成功数','最终训练准确率 百分比','存储模式数 均值'],[[cn[g['group']],f"{g['successful']}/{g['n']}",pm(g,'train_accuracy',100),f"{g['stored_patterns']['mean']:.1f}" if 'stored_patterns' in g else '不适用'] for g in groups],[4.3,1.8,6.0,4.6]),
        text(f'ReLU 目标使用还原后的 train_nc_objective，与 SGD 的 train_objective 一并展示。凸模型的约束正部残差平方和最大为 {max_constraint:.3g}；还原前后训练预测最大绝对差为 {max_mapping:.4g}。有限约束容差下两种表示并非逐值相等。轨迹纵轴记录的是梯度或映射的平方量，不同方法的定义不能混同。'),
        text('success 是配置停止规则的返回值。它既不代表测试性能一定好，也不自动证明已经找到全部激活模式空间的最优网络。与论文图形的数值差异还可能来自 CPU 精度路径、依赖版本和本次明确记录的损失修复。')
    ],[
        heading('时间和内存的实际成本'),
        image('figure1_full_summary.png','结果与成本。误差线为样本标准差；目标和时间使用对数纵轴。时间包含各自的模式准备与保存，但不包含 Python 导入。'),
        text(f"50 组中观察到的最大真实工作进程工作集峰值为 {maxrss:.1f} MiB；最长单配置进程墙钟为 {maxwall:.1f} 秒。这里的内存不包括系统和其他应用，也不是电脑最低配置。当前机器为 i5-13500H、16 GB 内存、Intel 核显，无 CUDA。"),
        text('完整 runner 从加载数据前计时，到模式准备、求解、指标记录和结果保存后结束；进程墙钟还计入 Python 启动和导入。活动集批次与部分 10000 模式批次在同机并行，各四个数值线程，所以不同组的墙钟时间受到并行负载影响；本报告不据此宣称严格加速比。'),
        text('监测修正说明 首轮父进程只观测到 Windows 虚拟环境启动器，约 4 MiB 的值不代表真实实验内存，首轮内存限额也没有覆盖实际子进程。本报告使用工作进程内部查询的 PeakWorkingSetSize；进程树监测随后已修正并独立验证。PeakPagefileUsage 属于另一内存计数，不能与工作集混用。')
    ],[
        heading('数据准备与简单基线'),
        text(f"作者实验需要的 82 个 UCI 数据集均已下载，固定镜像提交为 bb1842e9e1cfa442613a0dc3e4be0fcc3e5bbcff。Git blob 与 SHA256 校验已保存；{datasets['passed']}/{datasets['datasets']} 个数据集通过实际加载器的验证集路径和测试集路径检查。加载核验固定为 NumPy float64 后端与 split_seed 1995，检查数值有限性、形状、标签编码和训练列归一化。"),
        text('该检查不等于每个模型、每种后端和每个参数组合都已运行。固定公开镜像也不能证明数据与作者当年的预处理副本完全相同；源数据此前的编码或缩放步骤是否严格限定于训练集，目前无法追溯保证。MNIST 与 CIFAR 10 仍未下载和复现。'),
        table(['模型或规则','验证选择','原 57 例测试准确率'],[
            ['训练多数类','无超参数','41/57  71.93%'],
            ['Gated ReLU','第一阶段验证集选择 λ','37/57  64.91%'],
            ['凸 ReLU','第一阶段验证集选择 λ','39/57  68.42%'],
        ]+[[m['model'],f"验证集选择 C 为 {m['selected_C']:g}",f"{m['test_correct']}/{m['test_n']}  {100*m['test_accuracy']:.2f}%"] for m in baseline['models']],[5.0,6.1,5.6]),
        text('线性模型使用 184 训练样本与 45 验证样本选择 C，然后在 229 样本上重训，评价相同的 57 个测试样本。StandardScaler 仅在当前训练数据上拟合。两种线性模型都只比多数类多正确一个样本；不能据此宣布稳定优势。'),
        text('这份测试集第一阶段已经报告过，本次补基线属于诊断比较，不应称为新的最终确认实验。下一阶段如果据此设计新方法，需要预先固定新的数据划分或独立测试集。')
    ],[
        heading('下一阶段研究与导师讨论事项'),
        text('建议先沿两层 ReLU 优化与结构稀疏主线推进，将课题问题限定为固定计算预算下的激活模式发现。现有结果已经支持继续做受控比较，还不足以证明新算法或创新性。'),
        table(['阶段','完成标准','对应报告'],[
            ['阶段三 受控比较','固定新的训练验证测试协议；独立改变数据种子与发现种子；计入模式准备的时间和峰值内存；给出失败项','结果统计 公平性限制 与是否继续的判断'],
            ['阶段四 方法实验','在确认文献差异后定义一个明确改动；与固定随机采样和发现方法比较；做消融与预算曲线','算法说明 消融结果 与负面结果'],
            ['应用扩展','优先一维已知函数逼近以连接本地函数逼近论文；SAR 或 6G 另行确定测量模型与数据协议','物理模型 数据划分 指标及可复现脚本'],
        ],[3.4,9.0,4.3]),
        heading('后续硬性条件'),
        text(f"作者全库为 {inventory['author_group_count']} 个命名实验、{inventory['author_expanded_configs']:,} 组配置，不能直接把本次 50 组当作全库完成。部分实验依赖前序结果与作者绝对路径；图 4 的 CVXPY 对照和表 1 部分分解明确需要 MOSEK 安装及有效许可证；Gurobi 仅见于通用默认模板。继续当前小规模工作无需先购置独立显卡；更大规模的运行时间与内存要逐档实测。"),
        text('若确定 SAR 或 6G 为最终应用，必须先明确具体任务、测量或信道模型、训练测试隔离与真值来源；使用非公开数据还需要合法访问权限。没有这些条件时可以先做可控合成任务，不能将分类仓库结果写成已完成成像或通信实验。'),
        heading('证据与复查入口'),
        text('逐配置结果为 reproduction/artifacts/figure1_full_metrics.csv；配置核查与统计为 figure1_full_summary.json；重载核验为 stage2_model_validation.json；原始模型保留 results/figure_1_cpu_full。本报告由这些真实完成的结果生成。阶段报告索引记录冻结范围，报告只生成到本地并随代码交付，不自动向导师发送。'),
        text('参考 Mishkin、Sahiner、Pilanci 的 Fast Convex Optimization for Two-Layer ReLU Networks: Equivalent Model Classes and Cone Decompositions，arXiv 2202.01331v4；作者实验基准提交 5833349ddc5408d5f453ae4a18bbf5552fa778fe。')
    ]]
    date=summary['date']
    year,month,day=map(int,date.split('-'))
    build('阶段二_图1完整配置与数据验证_'+date.replace('-',''),'两层 ReLU 凸优化课题阶段二报告',f'图 1 全部配置的 CPU 复现与数据验证　导师汇报　{year} 年 {month} 月 {day} 日',pages)


def stage3():
    # Frozen snapshot; rebuilding does not rerun training or overwrite earlier reports.
    pages=[[
        heading('1. 本阶段结论'),
        text('维持 SSE/(2n) 为后续图 1 SGD 与凸方法的统一数据项。按目标比本批最佳 SGD 高 >10% 判为次优，10 个 SGD 种子有 4/10 次优：650、656、657、658。四次训练准确率均为 99.60%（249/250），阶段二原始运行的目标高出 42.6–44.0%。这里的“次优”是相对观测到的最佳 SGD，不是与全局最优值的差距。'),
        text('在相同初始学习率 lr=10、相同正则系数 λ=1e-4 下，切换到 SSE/n 后 10/10 发散。论文的 1/10 发散在两种损失下均未复现，不能仅靠更换损失解释。SSE/n 仅用于敏感性对照，不进入主表。'),
        table(['证据范围','停止状态','应怎样解读'],[
            ['阶段二 · 图 1 全部 CPU 配置','50/50 达到停止准则','覆盖 SGD 和 AL，不是 50/50 全局最优，也不是 SGD 10/10 最优。'],
            ['E0 · SSE/(2n)，lr=10','10/10 达到停止准则','4/10 次优与图 1 零新跑审计相同；配对批次目标高 42.80–43.92%。'],
            ['E0 · SSE/n，lr=10','0/10 达标；10/10 发散','20 组配对实验的另一臂；不等同于论文的 1/10。'],
        ],[5.0,4.3,7.4]),
        heading('与前两份报告的关系'),
        text('阶段三补充图 1 的逐种子审计和损失约定检验，并用已有图 1 轨迹重建图 6。阶段一、二报告及历史统计保持不变。图 6 不使用 20 组损失敏感性实验的轨迹。'),
    ],[
        heading('2. 证据链：三个模型各自执行，再交叉核对'),
        table(['执行','输入与工作','核对结果'],[
            ['Claude · E0′ 零新跑','读取阶段二 50 组统计，提取 10 个 SGD run；核对停止指标实现。','同一组 4/10；原始 gap 为 42.57–43.95%，按一位小数为 42.6–44.0%。'],
            ['GPT · E0 配对实验','种子 650–659 × 两种损失，共 20 组；固定 data_seed=951、lr=10、λ=1e-4。','2:1 数据项和梯度预检通过；half 4/10 次优，full 10/10 发散。'],
            ['V4-Pro · 独立复算','从同一批 20 组原始 metrics 重新读取数据，另核对指标实现和初始化。','同一组 4/10，gap 42.80–43.92%，最佳 half 目标 0.0048505971；full 10/10 发散。'],
        ],[4.4,6.3,6.0]),
        text('三方各自独立执行并相互校验，不是三次独立训练：Claude 重读阶段二结果，GPT 执行配对，V4-Pro 独立分析 GPT 的原始记录。'),
        heading('3. 口径修正'),
        text('平方误差。train_squared_error 已是 SSE/n，不可再除以样本数 n。统一目标为 SSE/(2n) + (λ/2)‖W‖²。half 臂直接用记录目标；full 臂应从记录目标减去 0.5 × train_squared_error。旧版 full 统一目标偏高，但不影响发散和次优计数。'),
        text('梯度。train_grad_norm 记录的是 ‖g‖²，不是 ‖g‖；本机 SGD 停止判据为 ‖g‖² ≤ 1e-6，与论文的平方梯度范数口径一致。达到阈值不能证明全局最优。'),
        text('比较基准。阶段二最好的 SGD 目标约为 0.004849，低于本次最好的活动集 AL（约 0.005243）；实测 AL 不可当作已证全局最优。按最佳 SGD 作基准，用 5%–40% 阈值仍是同一组 4 个种子。'),
        text('正则化。保持 λ 不变时，SSE/n + (λ/2)‖W‖² 整体乘以 1/2 后是 SSE/(2n) + (λ/4)‖W‖²。相对正则强度减半，因此更换损失是改变优化问题，不只是调整步长。'),
    ],[
        heading('4. 图 6：用图 1 的现有轨迹做四联诊断'),
        text('图 1 的 50/50 组都有原始记录，并与配置哈希匹配。上游过滤规则实际选 10/10 个应绘 run：SGD 650–654、656–659 共 9 个，另有活动集 AL（pattern seed 650）1 个。其余 40 个按上游规则过滤，而非缺失或失败。'),
        image('figure_6_cpu.png','图 6（CPU）：从左到右为训练基目标、训练平方梯度范数、训练准确率和测试准确率；各面板均为 9 条 SGD 和 1 条 AL。'),
        text('本图复现的是上游绘图脚本，不是论文原图的逐点复刻。使用 CPU float32 和 SSE/(2n)；脚本无图例，也无 y 轴标签。标作 “# Data Passes” 的 x 轴实际是补齐至 1500 点后的记录点序号，尤其不能当作 AL 的真实数据遍历次数。'),
        text('AL 的左图取 train_base_objective，与阶段二 CSV 的非凸映射目标 train_nc_objective 不同。四联图用于诊断轨迹，不能用来估算论文的发散率。'),
        links(('图 6 PNG','../artifacts/figure_6_cpu.png'),('图 6 PDF','../artifacts/figure_6_cpu.pdf'),('50 组覆盖清单','../artifacts/figure_6_cpu_coverage.json')),
        links(('绘图脚本','../make_figure_6_cpu.py'),('配置检查脚本（15/15 项）','../e0/check_figure6_config.py'),('全量复现路线图','../artifacts/github_full_reproduction_flowchart.png')),
    ],[
        heading('5. 限制：结果可复核，但不能外推'),
        text('单一 data_seed=951。这里的十个种子是同一份合成数据上的算法种子，不是十份独立数据。4/10 仅描述该组条件下的运行结果。'),
        text('CPU float32。未验证与论文 CUDA 环境逐点一致，不能把当前训练轨迹或发散频率推广到其他设备、精度或学习率。'),
        text('输出层未显式播种。torch.nn.Linear 读取全局随机状态，是运行间差异的一项来源。V4-Pro 发现种子 654–659 的初始 SSE/n 相同，但初始 L2 有约 2e-5 的相对差。绝对目标值不保证逐位一致，四个次优种子没有改变。'),
        text('论文的 1/10 尚未复现。现有配对只覆盖 lr=10，不足以推断更小学习率的结果。'),
        heading('6. 请导师决定两个问题'),
        table(['待决定','建议'],[
            ['Q1：能否使用 >10% 判据？','建议采用相对同批最佳 SGD 目标高 >10% 的操作性定义。注明不是全局最优差距，并保留 5%–40% 阈值的稳健性说明。'],
            ['Q2：是否继续追 1/10？','建议先记为未复现。若需追踪，只做 SSE/n × lr=5/1 × 10 seeds，共 20 组；其他配置不变，不扩大网格。目前未做。'],
        ],[5.0,11.7]),
    ],[
        heading('7. 附件与复算'),
        links(('阶段二报告','阶段二_图1完整配置与数据验证_20261128.md'),('Claude 导师备忘','../e0/claude/03_advisor_memo.md'),('损失约定证据','../e0/claude/02_loss_convention.md')),
        links(('GPT 20 组配对报告','../e0/gpt/02_loss_pairs_results.md'),('V4 独立分析','../e0/v4/02_loss_pairs_analysis.md')),
        links(('图 6 说明与验收','../e0/04_figure6.md'),('三方合并与验收（MERGE_model_runs.md）','../e0/MERGE_model_runs.md')),
        text('以下命令从仓库根目录读已有证据，不启动训练。GPT/V4 分析需本机 results/e0_loss_pairs_gpt，绘图需 results/figure_1_cpu_full；原始结果不随 Git 分发。分析和绘图会覆盖对应输出，若要保留冻结件请在副本执行。本次交付未重跑 E0，也未重新绘制图 6。'),
        command(r'''$py = '.\.venv311\Scripts\python.exe'
& $py reproduction/e0/claude/compute_sgd_seed_audit.py --out-dir "$env:TEMP/scnn-e0-audit"
& $py reproduction/e0/gpt/check_loss_scaling.py
& $py reproduction/e0/gpt/analyze.py --out-dir "$env:TEMP/scnn-gpt-audit"
& $py reproduction/e0/v4/analyze.py
& $py reproduction/make_figure_6_cpu.py
& $py reproduction/e0/check_figure6_config.py'''),
        text('仅重建阶段三报告（需 python-docx 和本机 Microsoft Word），不会重跑实验或修改阶段一、二报告：'),
        command(r'''& $py reproduction/build_reports.py --stage 3
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File ./reproduction/export_reports.ps1 -ReportFilter '阶段三*.docx'
'''),
    ]]
    build('阶段三_E0损失约定与图1复核_20261206','两层 ReLU 凸优化课题阶段三报告','E0 损失约定与图 1 复核　导师汇报　2026 年 12 月 6 日',pages)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['1','2','3','all'],default='all');args=parser.parse_args()
    if args.stage in ('1','all'):stage1()
    if args.stage in ('2','all'):stage2()
    if args.stage in ('3','all'):stage3()
