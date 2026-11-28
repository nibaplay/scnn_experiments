"""Check public repository identities without reading credentials."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
ROOT=Path(__file__).resolve().parents[1]
ENDPOINTS={
    'original_link':'https://api.github.com/repos/mertpilanci/scalable-convex-neural-networks',
    'author_experiments':'https://api.github.com/repos/pilancilab/scnn_experiments',
    'author_library':'https://api.github.com/repos/pilancilab/scnn',
    'personal_fork':'https://api.github.com/repos/nibaplay/scnn_experiments',
}
def check(item):
    name,url=item
    record={'name':name,'api_url':url}
    req=Request(url,headers={'User-Agent':'scnn-local-reproduction-audit','Accept':'application/vnd.github+json'})
    try:
        with urlopen(req,timeout=25) as response:
            obj=json.load(response)
            record.update(http_status=response.status,full_name=obj['full_name'],html_url=obj['html_url'],fork=obj['fork'],default_branch=obj['default_branch'])
            if obj.get('parent'):record['parent']=obj['parent']['full_name']
    except HTTPError as error:
        record.update(http_status=error.code,error=error.reason)
    except (URLError,TimeoutError) as error:
        record.update(http_status=None,error=str(error))
    return record
with ThreadPoolExecutor(max_workers=4) as pool:
    records=list(pool.map(check,ENDPOINTS.items()))
report={'checked_at':datetime.now().astimezone().isoformat(timespec='seconds'),'sources':records,
        'interpretation':'An unauthenticated GitHub API 404 does not distinguish deletion, renaming, or a private repository. Finding the related author repositories does not prove migration of the original URL.'}
(ROOT/'reproduction/artifacts/remote_source_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
