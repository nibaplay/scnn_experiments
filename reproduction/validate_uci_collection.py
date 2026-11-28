"""Load every prepared UCI dataset using the actual scaffold split/transform path."""
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import time
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
import numpy as np
import lab
from scaffold.datasets import load_dataset
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'reproduction/artifacts'
manifest=json.loads((ART/'uci_collection_manifest.json').read_text(encoding='utf-8'))
names=sorted(entry['name'] for entry in manifest['datasets'])
lab.set_backend('numpy');lab.set_device('cpu');lab.set_dtype('float64')
records=[]
for name in names:
    start=time.perf_counter()
    row={'dataset':name,'checks':[]}
    try:
        source=next(entry for entry in manifest['datasets'] if entry['name']==name)
        for file in source['files']:
            assert hashlib.sha256((ROOT/file['path']).read_bytes()).hexdigest()==file['sha256']
        for use_valid in (True,False):
            train,evaluation=load_dataset({'name':name,'use_valid':use_valid,'split_seed':1995},str(ROOT/'data'))
            for x,y in (train,evaluation):
                assert x.ndim==2 and y.ndim==2
                assert len(x)==len(y)>0
                assert np.isfinite(x).all() and np.isfinite(y).all()
                if y.shape[1]==1: assert set(np.unique(y)) <= {-1,1}
                else: assert np.allclose(y.sum(axis=1),1)
            norms=np.linalg.norm(train[0],axis=0)
            assert np.all(np.logical_or(np.isclose(norms,1),np.isclose(norms,0)))
            row['checks'].append({'use_validation':use_valid,'train_shape':list(train[0].shape),'evaluation_shape':list(evaluation[0].shape),'target_columns':train[1].shape[1]})
            del train,evaluation
        row['status']='passed'
    except Exception as exc:
        row.update(status='failed',error=type(exc).__name__+': '+str(exc))
    row['seconds']=time.perf_counter()-start
    records.append(row);gc.collect()
    print(name,row['status'],flush=True)
report={'date':datetime.now().astimezone().date().isoformat(),'datasets':len(records),'passed':sum(x['status']=='passed' for x in records),'records':records,
        'scope':'Actual scaffold.load_dataset; NumPy float64; split_seed 1995; validation and held-out paths; finite values, dimensions, normalized train columns and label encoding. Does not certify every model/backend/configuration or source preprocessing leakage.'}
(ART/'uci_loading_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
if report['passed']!=report['datasets']:raise SystemExit(2)
