#!/usr/bin/env python3
"""Fixed label-blind route and descriptive paired evaluator (no inference).
Only run on new holdout data after separate authorization and source/feature qualification.
Synthetic tests are permitted now. No target output is produced by plan_cpu.py.
"""
from __future__ import annotations
import hashlib,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from frozen.qsvr_v2_router import routed_ids
HERE=Path(__file__).resolve().parent
TH=0.1524452418088913
MODEL_SHA='6868c610c049556d25d0fba0e5a5bda872e530810eda10a8515282ea38153fe0'
ROUTER_SHA='9f5075b1fe16d0f8527c67bb51004a729c0483451d23fe2bda973865b68b06ac'
METHODS=('D1','M1','ORIGINAL_M1_SV','M1_RISK_SV')
LABELS=('positive','negative','unresolved')
def need(ok,msg):
    if not ok:raise ValueError(msg)
def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def model_contract():
    b=(HERE/'frozen/source_models.json').read_bytes();need(hashlib.sha256(b).hexdigest()==MODEL_SHA,'model SHA')
    mm=sorted([r for r in json.loads(b) if r['method']=='M1'],key=lambda r:r['fold'])
    need([r['fold'] for r in mm]==list(range(1,6)),'folds')
    return mm
def router_contract():
    for name,expected in [('qsvr_router.py','5ed7c3e9ca4e56d5a1d87119f9abe915bf971ef9e098af4c2182a6aafbd33ff6'),('qsvr_v2_router.py','99b17452f07b4138f3027621ee85f04682ae73badc09a38f9c628eb417df2ba9')]:
        need(hashlib.sha256((HERE/'frozen'/name).read_bytes()).hexdigest()==expected,'router source SHA '+name)
    b=(HERE/'frozen/router.json').read_bytes();need(hashlib.sha256(b).hexdigest()==ROUTER_SHA,'router SHA')
    return json.loads(b)['selected_candidate']
def risk(model, features):
    # Same computation and stable sigmoid as RRG05 run_transfer.risk.
    x=np.asarray([features[k] for k in model['features']],dtype=np.float64)
    need(np.isfinite(x).all(),'M1 feature not finite')
    z=float(np.dot((x-np.asarray(model['scaler_mean']))/np.asarray(model['scaler_scale']),np.asarray(model['coef']))+model['intercept'])
    need(math.isfinite(z),'nonfinite logit')
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def lock_routes(rows, expected_n=4800):
    mm=model_contract();rc=router_contract()
    ids={r['id'] for r in rows}
    need(len(rows)==len(ids)==expected_n,'unique complete query roster')
    # Accept only explicitly contracted fields; label separation not an optional convention.
    required={'id','image_id','d1_action','d1_valid','score_d1','m1_features','router_features'}
    router_required={'margin','presence_disagreement','class_disagreement','low_conf_evidence','min_box_area_ratio_4r_sq','boundary_gap_norm','crop_padding_ratio','quality'}
    packed=[];base={};m1={};scores={};image_ids={}
    for row in rows:
        need(set(row)==required,'uncontracted fields (possible outcome contamination)')
        i=row['id'];a=row['d1_action'];valid=row['d1_valid'];s=row['score_d1'];image_ids[i]=row['image_id']
        need(type(valid) is bool and a in ('PASS','CONFIRM','NONPASS'),'D1 state')
        if valid:
            need(finite(s) and 0<=s<=1 and a==('PASS' if s<=TH else 'NONPASS'),'D1 score/action')
        else:
            need(a=='CONFIRM','invalid input must CONFIRM')
        base[i]=m1[i]=a
        if a!='PASS':
            need(row['m1_features'] is None and row['router_features'] is None,'non-PASS feature contract')
            packed.append({'id':i,'d1_valid':False,'score_d1':None})
            continue
        f=row['m1_features'];r=row['router_features'];need(isinstance(f,dict) and set(f)==set(mm[0]['features']),'M1 feature roster')
        need(all(finite(v) for v in f.values()) and f['score_d1']==s,'M1 feature identity')
        need(isinstance(r,dict) and set(r)==router_required,'original QSVR fields missing; do not impute')
        for k in ('presence_disagreement','class_disagreement','low_conf_evidence'):need(type(r[k]) is bool,'router boolean')
        for k in ('min_box_area_ratio_4r_sq','boundary_gap_norm'):need(r[k] is None or finite(r[k]),'router numeric')
        need(finite(r['margin']) and abs(r['margin']-abs(s-TH))<=1e-9,'margin')
        need(finite(r['crop_padding_ratio']) and 0<=r['crop_padding_ratio']<=1 and abs(f['crop_padding_ratio']-r['crop_padding_ratio'])<=1e-9,'crop padding')
        need(isinstance(r['quality'],dict) and set(r['quality'])=={'quality_flags'} and isinstance(r['quality']['quality_flags'],list) and all(isinstance(k,str) for k in r['quality']['quality_flags']),'quality flags')
        packed.append({'id':i,'d1_valid':True,'score_d1':s,**r})
        ps=[risk(m,f) for m in mm];votes=sum(x>=m['threshold'] for x,m in zip(ps,mm))
        if votes>=3:m1[i]='CONFIRM'
        else:scores[i]=sum(x/m['threshold'] for x,m in zip(ps,mm))/5
    if expected_n==4800:need(Counter(image_ids.values()) and len(set(image_ids.values()))==200 and set(Counter(image_ids.values()).values())=={24},'200x24 panel')
    s0=routed_ids(packed,rc['params'],rc['weights'])
    pool={i for i in base if base[i]=='PASS' and m1[i]=='PASS'}
    old=s0&pool;K=len(old)
    need(0<K<=expected_n//10 and K<=len(pool),'K is zero or invalid; stop, no refill')
    new=set(sorted(pool,key=lambda i:(-scores[i],i))[:K])
    union=old|new
    need(len(old)==len(new)==K and len(union)<=2*K,'equal budget')
    return {'n':expected_n,'K':K,'S0':sorted(s0),'old':sorted(old),'new':sorted(new),'union':sorted(union),'D1':base,'M1':m1,'image_id':image_ids}
def sv_action(base,answer,selected):
    if not selected:return base
    need(base=='PASS' and answer in ('yes','no','unsure','invalid'),'S-V input')
    return {'yes':'NONPASS','no':'PASS','unsure':'CONFIRM','invalid':'CONFIRM'}[answer]
def freeze_actions(lock,answers):
    need(set(answers)==set(lock['union']),'incomplete or extra union responses')
    result=[]
    for i,base in sorted(lock['D1'].items()):
        m=lock['M1'][i]
        result.append({'id':i,'image_id':lock['image_id'][i],'D1':base,'M1':m,
                       'ORIGINAL_M1_SV':sv_action(m,answers.get(i),i in lock['old']),
                       'M1_RISK_SV':sv_action(m,answers.get(i),i in lock['new'])})
    return result
def evaluate(actions,labels):
    need(len(actions)==len({r['id'] for r in actions}) and {r['id'] for r in actions}==set(labels),'GT/action roster')
    need(set(labels.values())<=set(LABELS),'invalid GT')
    den=Counter(labels.values());metrics={};trans={}
    for method in METHODS:
        c=Counter((labels[r['id']],r[method]) for r in actions)
        need(all(r[method] in ('PASS','CONFIRM','NONPASS') for r in actions),'invalid action')
        need(all(r[method]==r['D1'] or (r['D1']=='PASS' and r[method] in ('CONFIRM','NONPASS')) for r in actions),'D1 blocked action changed')
        metrics[method]={'positive_pass':c['positive','PASS'],'negative_pass':c['negative','PASS'],'unresolved_pass':c['unresolved','PASS'],
                         'confirm':sum(c[l,'CONFIRM'] for l in LABELS),'nonpass':sum(c[l,'NONPASS'] for l in LABELS),
                         'positive_pass_rate':c['positive','PASS']/den['positive'] if den['positive'] else None,
                         'negative_pass_rate':c['negative','PASS']/den['negative'] if den['negative'] else None}
        if method!='D1':
            t=Counter((labels[r['id']],r['D1'],r[method]) for r in actions)
            trans[method]={'|'.join(k):v for k,v in sorted(t.items())}
    B=metrics['D1']['positive_pass'];W=B-metrics['M1_RISK_SV']['positive_pass'];L=metrics['D1']['negative_pass']-metrics['M1_RISK_SV']['negative_pass']
    oldnew=Counter((labels[r['id']],r['ORIGINAL_M1_SV'],r['M1_RISK_SV']) for r in actions)
    estimable=bool(B and den['positive'] and den['negative'])
    hits=bool(estimable and W>=(B+3)//4 and L<=3*den['negative']//100)
    adv=metrics['M1_RISK_SV']['positive_pass']<metrics['ORIGINAL_M1_SV']['positive_pass']
    return {'scope':'DESCRIPTIVE_HELDOUT_ONLY','denominators':dict(den),'metrics':metrics,'D1_to_method_transitions':trans,
            'same_budget_transitions':{'|'.join(k):v for k,v in sorted(oldnew.items())},
            'W':W,'L':L,'required_W':(B+3)//4,'allowed_L':3*den['negative']//100,
            'point_reference_status':('MET' if hits else 'NOT_MET') if estimable else 'NOT_ESTIMABLE',
            'strict_same_budget_positive_advantage':adv,'full_external_gate':'NOT_ESTIMABLE_SOURCE_GROUPS_UNKNOWN',
            'independent_external_confirmation':False,'deployable_claim':False}
