"""Add simple diagnostic baselines with validation-only C selection.

The already reported held-out split is reused for transparent comparison, not
claimed as a fresh confirmatory test after earlier research decisions.
"""
from datetime import datetime
import json
from pathlib import Path
import time
import warnings
import numpy as np
import lab
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from scaffold.datasets import load_dataset
ROOT=Path(__file__).resolve().parents[1]
lab.set_backend('numpy');lab.set_device('cpu');lab.set_dtype('float64')
base={'name':'breast-cancer','split_seed':1995}
train,valid=load_dataset({**base,'use_valid':True},str(ROOT/'data'))
refit,test=load_dataset({**base,'use_valid':False},str(ROOT/'data'))
assert (len(train[1]),len(valid[1]),len(refit[1]),len(test[1]))==(184,45,229,57)
rows=[]
for name,model in [('LogisticRegression',LogisticRegression),('LinearSVC',LinearSVC)]:
    search=[]
    for c in [.001,.01,.1,1.,10.,100.]:
        est=make_pipeline(StandardScaler(),model(C=c,max_iter=5000,random_state=778))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            est.fit(train[0],train[1].ravel())
        search.append({'C':c,'validation_accuracy':float(est.score(valid[0],valid[1].ravel())),
                       'convergence_warnings':[str(w.message) for w in caught]})
    selected=sorted(search,key=lambda x:(-x['validation_accuracy'],x['C']))[0]
    est=make_pipeline(StandardScaler(),model(C=selected['C'],max_iter=5000,random_state=778))
    start=time.perf_counter()
    est.fit(refit[0],refit[1].ravel())
    pred=est.predict(test[0])
    correct=int(np.sum(pred==test[1].ravel()))
    rows.append({'model':name,'selected_C':selected['C'],'validation_accuracy':selected['validation_accuracy'],
                 'train_accuracy':float(est.score(refit[0],refit[1].ravel())),
                 'test_correct':correct,'test_n':len(pred),'test_accuracy':correct/len(pred),
                 'fit_and_predict_seconds':time.perf_counter()-start,'parameter_search':search})
classes,counts=np.unique(refit[1],return_counts=True);majority=float(classes[np.argmax(counts)])
report={'date':datetime.now().astimezone().date().isoformat(),'dataset':'breast-cancer','split_seed':1995,
        'protocol':'Select C using 184 train / 45 validation; refit 229 and evaluate same 57 held-out examples. StandardScaler fit inside training only. Diagnostic comparison on an already reported split.',
        'source_limit':'Original mirrored feature preprocessing cannot be reversed or assumed train-only.',
        'majority_test_accuracy':float(np.mean(test[1]==majority)),'models':rows}
(ROOT/'reproduction/artifacts/baselines.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
