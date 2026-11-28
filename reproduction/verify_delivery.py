"""Check the local advisor handoff without training or opening a browser."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/'reproduction/artifacts'

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('href', 'src') and value:
                self.targets.append(value)

def main():
    errors = []
    dashboard = ROOT/'课题成果入口.html'
    parser = Links()
    source = dashboard.read_text(encoding='utf-8')
    parser.feed(source)
    local_count = 0
    for target in parser.targets:
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        local_count += 1
        path = (dashboard.parent/unquote(parsed.path)).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            errors.append('Broken or out-of-project dashboard target: '+target)
    summaries = json.loads((ART/'figure1_full_summary.json').read_text(encoding='utf-8'))
    models = json.loads((ART/'stage2_model_validation.json').read_text(encoding='utf-8'))
    if not summaries['complete'] or summaries['completed_configs'] != 50:
        errors.append('Expected all 50 Figure 1 results')
    if not models['complete'] or models['passed_configs'] != 50:
        errors.append('Expected all 50 saved-model checks')
    evidence = {r['run_id']:r for r in models['runs']}
    if set(evidence) != {r['run_id'] for r in summaries['runs']}:
        errors.append('Model/configuration evidence mismatch')
    for row in summaries['runs']:
        if evidence.get(row['run_id'], {}).get('metrics_sha256') != row['metrics_sha256']:
            errors.append('Stale model-check metrics: '+row['run_id'])
    reports = []
    for prefix in ('阶段一_环境文献与小规模复现_', '阶段二_图1完整配置与数据验证_'):
        candidates = sorted((ROOT/'reproduction/reports').glob(prefix+'*.docx'))
        if not candidates:
            errors.append('Missing report: '+prefix)
            continue
        docx = candidates[-1]
        for suffix in ('.docx', '.pdf', '.md'):
            path = docx.with_suffix(suffix)
            if not path.is_file() or path.stat().st_size == 0:
                errors.append('Missing or empty report format: '+path.name)
        if docx.with_suffix('.pdf').exists() and not docx.with_suffix('.pdf').read_bytes().startswith(b'%PDF-'):
            errors.append('Invalid PDF header: '+docx.stem)
        with zipfile.ZipFile(docx) as archive:
            if archive.testzip() is not None:
                errors.append('Damaged DOCX: '+docx.name)
        if docx.stem not in source:
            errors.append('Report absent from dashboard: '+docx.stem)
        reports.append(docx.stem)
    report = {'passed':not errors, 'checked_local_dashboard_targets':local_count,
              'advisor_report_sets':reports, 'figure1_configs':summaries['completed_configs'],
              'saved_models_checked':models['passed_configs'], 'errors':errors,
              'scope':'Structural handoff checks; page rendering and human visual QA are separate.'}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    (ART/'delivery_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if not errors else 1

if __name__ == '__main__':
    raise SystemExit(main())
