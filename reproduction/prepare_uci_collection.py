"""Fetch only author-required metadata and data from a pinned public mirror.

Every download is validated against its Git blob SHA1 in the pinned tree, then
recorded with SHA256. Existing mismatched files are never overwritten. This
mirror is not asserted to be the authors' exact historical preprocessing copy.
"""
from datetime import datetime
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'reproduction/artifacts'
REPO='SinaAlemohammad/RNTK_UCI'
COMMIT='bb1842e9e1cfa442613a0dc3e4be0fcc3e5bbcff'
base=f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/'
tree_path=ART/'uci_mirror_tree.json'
if not tree_path.exists():
    req=Request(f'https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1',headers={'User-Agent':'research-reproduction'})
    tree_path.write_bytes(urlopen(req,timeout=45).read())
tree=json.loads(tree_path.read_text(encoding='utf-8'))
assert not tree.get('truncated')
index={v['path']:v for v in tree['tree'] if v['type']=='blob'}
inv=json.loads((ART/'experiment_inventory.json').read_text(encoding='utf-8'))
ignore={'synthetic_classification','synthetic_regression','sparse_regression','mnist','cifar_10'}
needed=sorted({n for r in inv['experiments'] if r['author_configuration'] for n in r['datasets'] if n not in ignore})

def fetch(name,filename):
    source=f'data/{name}/{filename}'
    expected=index[source]
    target=ROOT/'data/uci/datasets'/name/filename
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():content=target.read_bytes()
    else:
        for attempt in range(3):
            try:
                content=urlopen(Request(base+source,headers={'User-Agent':'research-reproduction'}),timeout=45).read()
                break
            except Exception:
                if attempt==2:raise
                time.sleep(attempt+1)
    blob=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
    assert blob==expected['sha'],f'Git blob mismatch {source}'
    if not target.exists():target.write_bytes(content)
    return content,{'path':str(target.relative_to(ROOT)).replace('\\','/'),'url':base+source,'bytes':len(content),'git_blob_sha1':blob,'sha256':hashlib.sha256(content).hexdigest()}


def dataset(name):
    raw,metadata=fetch(name,name+'.txt')
    params=dict(line.split() for line in raw.decode().splitlines() if line.strip())
    filename=params['fich1=']
    raw,data=fetch(name,filename)
    lines=raw.decode().splitlines()
    values=[line.split() for line in lines[1:] if line.strip()]
    assert values and len({len(row) for row in values})==1
    return {'name':name,'rows':len(values),'features':len(values[0])-2,'classes':len({row[-1] for row in values}),
            'files':[metadata,data],'format_check':'consistent row width; first column ID, last label; numeric loader validation is separate'}

results=[];errors=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    futures={executor.submit(dataset,n):n for n in needed}
    for future in concurrent.futures.as_completed(futures):
        name=futures[future]
        try:results.append(future.result());print('Verified',name,flush=True)
        except Exception as exc:errors.append({'name':name,'error':str(exc)});print('FAILED',name,str(exc),flush=True)
report={'date':datetime.now().astimezone().date().isoformat(),'repository':REPO,'commit':COMMIT,
        'provenance_limit':'Pinned public preprocessed mirror; equality to the SCNN authors historical data is unverified.',
        'expected_datasets':len(needed),'verified_datasets':len(results),'datasets':sorted(results,key=lambda x:x['name']),'errors':errors}
(ART/'uci_collection_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Total',len(results),'datasets;',sum(f['bytes'] for r in results for f in r['files']),'bytes; errors',len(errors))
raise SystemExit(bool(errors))
