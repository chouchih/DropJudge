#!/usr/bin/env python3
"""Reproduce source RRG03 scores/actions from frozen JSON, not target labels."""
import argparse,json
from pathlib import Path
from run_transfer import readcsv,unique,model_roster,risk,METHODS,check,jout
p=argparse.ArgumentParser();p.add_argument('source_features',type=Path);p.add_argument('source_actions',type=Path);p.add_argument('models',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
features=unique(readcsv(a.source_features));actions=unique(readcsv(a.source_actions));models=model_roster(json.loads(a.models.read_text()))
check(set(features)==set(actions) and len(features)==9600,'source roster')
result={}
for m in METHODS:
    mismatch=0;maxerr=0.;near=0
    for k,r in actions.items():
        md=models[m][int(r['outer_fold'])-1];f={k:float(v) for k,v in features[k].items() if k!='id'}
        s=risk(md,f);old=float(r[m+'_score']);maxerr=max(maxerr,abs(s-old))
        t=md['threshold']
        act='CONFIRM' if r['d1_action']=='PASS' and t is not None and s>=t else r['d1_action']
        mismatch+=act!=r[m+'_action']
        near+=t is not None and abs(s-t)<1e-12
    result[m]={'rows':len(actions),'max_score_abs_error':maxerr,'action_mismatches':mismatch,'rows_within_1e-12_of_threshold':near}
    check(maxerr<1e-12 and mismatch==0,'source score/action replay mismatch '+m+str(result[m]))
jout(a.out,result);print(json.dumps(result,indent=2))
