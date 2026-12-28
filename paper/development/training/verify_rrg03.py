#!/usr/bin/env python3
"""Independent count and parameter replay; no fitting; verify calibration constraints and complete holdouts."""
import argparse,csv,json,zipfile,io,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
def check(x,msg):
    if not x:raise ValueError(msg)
def rows(p):return list(csv.DictReader(p.open()))
def zr(z,p):return list(csv.DictReader(io.StringIO(z.read(p).decode('utf-8-sig'))))
def main(artifact,p3,root):
    z=zipfile.ZipFile(artifact);p=zipfile.ZipFile(p3);f={r['id']:r for r in zr(z,'results/features_no_labels.csv')};e={r['id']:r for r in zr(z,'results/evaluation_only.csv')}
    old={r['id']:r for r in zr(p,'results/paired_point_actions.csv')};prior=json.loads(p.read('results/fold_models.json'))
    fo=zr(z,'results/frozen_folds.csv');pts=rows(root/'holdout_point_actions.csv');q={r['id']:r for r in pts}
    check(len(pts)==len(q)==9600 and set(q)==set(e)==set(f)==set(old),'identity')
    ids=sorted(q);y=np.array([e[i]['label'] for i in ids]);base=np.array([e[i]['d1_action'] for i in ids]);im=np.array([e[i]['image_id'] for i in ids]);passed=base=='PASS'
    for i in ids:check(q[i]['label']==e[i]['label'] and q[i]['d1_action']==e[i]['d1_action'] and q[i]['M0_action']==old[i]['candidate_action'],'row mismatch')
    models=json.loads((root/'models.json').read_text());foldrows={(r['method'],int(r['fold'])):r for r in rows(root/'fold_metrics.csv')};traces=defaultdict(list)
    for r in rows(root/'calibration_trace.csv'):traces[(r['method'],int(r['fold']))].append(r)
    results={};max_score_diff=0;max_m0_parameter_diff=0
    for m in models:
        k=m['method'];n=m['fold'];r=foldrows[k,n];mapping={v['image_id']:v['role'] for v in fo if int(v['outer_fold'])==n};role=np.array([mapping[i] for i in im]);cal=(role=='calibrate');hold=role=='holdout';fit=(role=='fit')&passed&(y!='unresolved')
        check(all(int(q[i]['outer_fold'])==n for i in np.array(ids)[hold]),'fold identity')
        x=np.array([[float(f[i][k0]) for k0 in m['features']] for i in ids]);t=m['threshold']
        if k.startswith('M'):
            mean=np.array(m['scaler_mean']);scale=np.array(m['scaler_scale']);coef=np.array(m['coef'])
            np.testing.assert_allclose(mean,x[fit].mean(axis=0),rtol=1e-9,atol=1e-9)
            std=x[fit].std(axis=0);std[std==0]=1
            np.testing.assert_allclose(scale,std,rtol=1e-8,atol=1e-9)
            check(m['fit_positive']==int(np.sum(fit&(y=='positive'))) and m['fit_negative']==int(np.sum(fit&(y=='negative'))),'fit rows')
            scores=expit(((x-mean)/scale)@coef+m['intercept'])
            if k=='M0':
                pm=prior[n-1]
                for v in ['scaler_mean','scaler_scale','coef','intercept']:max_m0_parameter_diff=max(max_m0_parameter_diff,float(np.max(np.abs(np.asarray(m[v])-np.asarray(pm[v])))))
        else:scores=x[:,0]
        saved=np.array([float(q[i][k+'_score']) for i in ids])
        err=float(np.max(abs(saved[hold]-scores[hold])));max_score_diff=max(max_score_diff,err);check(err<1e-10,'score replay')
        # Independently reconstruct optimal threshold from the persisted exact tie blocks.
        trace=traces[k,n];budget=3*int(np.sum(cal&(y=='negative')))//100
        check(budget==int(r['cal_budget']),'budget')
        options=[v for v in trace if int(v['negative_lost'])<=budget and int(v['positive_withdrawn'])>0]
        best=max(options,key=lambda v:(int(v['positive_withdrawn']),-int(v['negative_lost']),float(v['threshold']))) if options else None
        check((best is None)==(t is None) and (t is None or float(best['threshold'])==t),'threshold optimum')
        # Replay all calibration score blocks using independently reconstructed predictions.
        # Numerically identical ties are compared within 1e-12 to tolerate floating output arithmetic.
        for v in trace:
            sel=cal&passed&(scores>=float(v['threshold'])-1e-12)
            for lab,col in [('positive','positive_withdrawn'),('negative','negative_lost'),('unresolved','unresolved_withdrawn')]:
                check(int(np.sum(sel&(y==lab)))==int(v[col]),'calibration threshold block '+k)
        selected=hold&passed&(saved>=t) if t is not None else np.zeros(len(ids),bool)
        actual=np.array([q[i][k+'_action'] for i in ids])
        check(np.array_equal(actual[hold],np.where(selected,'CONFIRM',base)[hold]),'holdout action replay')
        for lab,col in [('positive','positive_withdrawn'),('negative','negative_lost'),('unresolved','unresolved_withdrawn')]:
            check(int(np.sum(selected&(y==lab)))==int(r['holdout_'+col]),'fold endpoint')
    check(max_m0_parameter_diff<1e-7,'M0 param mismatch')
    for m in ['M0','M1','M2','M3','B_D1','B_GLOBAL']:
        a=np.array([q[i][m+'_action'] for i in ids]);sel=a!=base;check(not np.any(sel&~passed),'nonpass changed')
        results[m]={lab:int(np.sum(sel&(y==lab))) for lab in ['positive','negative','unresolved']}
    for r in rows(root/'summary_metrics.csv'):
        k=r['method'];c=results[k];check([c[x] for x in ['positive','negative','unresolved']]==[int(r[x]) for x in ['positive_withdrawn','negative_lost','unresolved_withdrawn']],'aggregate mismatch')
    print(json.dumps({'status':'PASS','points':9600,'calibration_blocks':sum(map(len,traces.values())),'fold_method_pairs':len(models),'max_independent_score_error':max_score_diff,'max_M0_parameter_abs_error':max_m0_parameter_diff,'endpoint_counts':results},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rrg01',type=Path,required=True);p.add_argument('--phase3',type=Path,required=True);p.add_argument('--results',type=Path,required=True);a=p.parse_args();main(a.rrg01,a.phase3,a.results)
