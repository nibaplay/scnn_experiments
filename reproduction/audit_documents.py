"""Verify local user-supplied PDFs and render pages referenced by the guide."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from pypdf import PdfReader
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
QA = ROOT/'reproduction/qa/literature'
QA.mkdir(parents=True,exist_ok=True)
manifest=json.loads((ROOT/'reproduction/文献清单.json').read_text(encoding='utf-8'))
records=[]
for i,entry in enumerate(manifest['references'],1):
    path=WORK/entry['filename']
    pdf=PdfReader(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==entry['sha256'], f'Changed reference: {path.name}'
    assert len(pdf.pages)==entry['pdf_pages']
    text='\n'.join(page.extract_text() or '' for page in pdf.pages)
    assert len(text)>1000
    review_pages={'王铎':[4],'梁祎':[4,60],'张辉':[3],'杨卫星':[3,138],'郭旭沨':[5]}
    selected=next(pages for author,pages in review_pages.items() if author in path.name)
    for p in selected:
        subprocess.run([shutil.which('pdftoppm'),'-f',str(p),'-l',str(p),'-singlefile','-scale-to','1350','-png',str(path),str(QA/f'ref{i}_p{p}')],check=True,capture_output=True)
    caj=path.with_suffix('.caj')
    records.append({'filename':path.name,'pages':len(pdf.pages),'sha256':digest,'matches_manifest':True,
                    'extractable_characters':len(text),'caj_original_present':caj.exists(),'review_pages':selected})
result={'date':datetime.now().astimezone().date().isoformat(),'scope':'Local references only. Hash, PDF parse, text coverage, and cited page renders; not a new verification of every formula or full conversion equivalence.', 'references':records}
(ROOT/'reproduction/artifacts/document_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
