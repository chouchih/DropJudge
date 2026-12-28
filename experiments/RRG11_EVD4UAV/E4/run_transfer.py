#!/usr/bin/env python3
"""RRG-05: frozen source model CPU transfer, never fit or calibrate target."""
import argparse, csv, json, hashlib, math, io, platform, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, __version__ as pillow_version
from feature_contract import G,D,R,localstats,check,unique,csvout,jout,sha
METHODS=('M1','M3','B_D1','B_GLOBAL')
COLUMNS={'M1':G+D,'M3':G+D+R,'B_D1':[D[0]],'B_GLOBAL':[D[1]]}
EXPECTED={'positive':3273,'negative':14101,'unresolved':6626}
POLICY_NAMES=[f'{m}_{s}' for m in METHODS for s in ['majority','fold1','fold2','fold3','fold4','fold5']]
def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def readcsv(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def verify_data(data):
    items={}
    for line in (data/'SHA256SUMS').read_text().splitlines():
        dig,name=line.split('  ',1);check(Path(name).name==name and name not in items,'unsafe manifest');items[name]=dig
    check(set(items)=={'manifest.csv','detector_features_pass_only.csv','labels_evaluation_only.csv','source_models.json','cache_audit.json'},'data roster')
    for n,h in items.items():check(file_sha(data/n)==h,'data SHA mismatch '+n)
    return items
def model_roster(records):
    models={}
    for m in METHODS:
        rows=sorted([r for r in records if r['method']==m],key=lambda r:r['fold'])
        check([r['fold'] for r in rows]==list(range(1,6)),m+' fold roster')
        for r in rows:
            check(r['features']==COLUMNS[m],m+' feature order')
            t=r['threshold'];check(t is None or math.isfinite(t),m+' threshold')
            if m.startswith('M'):
                for k in ['scaler_mean','scaler_scale','coef']:
                    check(len(r[k])==len(COLUMNS[m]) and all(map(math.isfinite,r[k])),m+' shape')
                check(all(x>0 for x in r['scaler_scale']) and math.isfinite(r['intercept']),m+' scaler/intercept')
        models[m]=rows
    return models
def globalstats(rgb):
    gray=np.asarray(rgb.convert('L'))
    small=np.asarray(rgb.resize((320,180),Image.Resampling.BILINEAR).convert('L'),dtype=np.float32)
    lap=-4*small[1:-1,1:-1]+small[:-2,1:-1]+small[2:,1:-1]+small[1:-1,:-2]+small[1:-1,2:]
    return dict(zip(G,[float(lap.var()),float(gray.mean()),float(gray.std()),float((gray<=5).mean()),float((gray>=250).mean())])),gray
def verified_image(path, r):
    check(path.is_file(),'missing image '+str(path))
    b=path.read_bytes();check(sha(b)==r['image_sha256'],'image byte SHA '+path.name)
    with Image.open(io.BytesIO(b)) as p:rgb=p.convert('RGB')
    check(rgb.size==(int(r['image_width']),int(r['image_height'])) and sha(rgb.tobytes())==r['image_rgb_sha256'],'image RGB/shape '+path.name)
    return rgb
def risk(model, features):
    x=np.asarray([features[k] for k in model['features']],dtype=np.float64)
    check(np.isfinite(x).all(),'feature not finite')
    if 'coef' not in model:return float(x[0])
    z=float(np.dot((x-np.asarray(model['scaler_mean']))/np.asarray(model['scaler_scale']),np.asarray(model['coef']))+model['intercept'])
    check(math.isfinite(z),'nonfinite logit')
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def decide(action,models,features=None):
    ans={}
    for m,mm in models.items():
        votes=[]
        for r in mm:
            s=risk(r,features) if action=='PASS' else None
            vote=action=='PASS' and r['threshold'] is not None and s>=r['threshold']
            votes.append(vote)
            ans[f'{m}_risk{r["fold"]}']=s
            ans[f'{m}_fold{r["fold"]}']='CONFIRM' if vote else action
        ans[f'{m}_votes']=sum(votes)
        ans[f'{m}_majority']='CONFIRM' if sum(votes)>=3 else action
    return ans
def evaluate(pred,labels):
    check(set(pred)==set(labels),'label identity')
    groups=sorted({r['group'] for r in labels.values()});check(len(groups)==20,'group roster')
    gi={g:i for i,g in enumerate(groups)}
    totals=Counter(r['label'] for r in labels.values());check(totals==EXPECTED,'label totals')
    base=Counter(); confirm=0; hist=defaultdict(Counter)
    for k,r in pred.items():
        lab=labels[k]['label'];check(r['source_group_id']==labels[k]['group'],'group mismatch')
        if r['d1_action']=='PASS':base[lab]+=1
        confirm+=r['d1_action']=='CONFIRM'
        for name in ['historical_U','historical_S','historical_U_wide']:
            if labels[k][name]=='PASS':hist[name][lab]+=1
    check(base['positive']==122 and base['negative']==10915,'baseline mismatch')
    denomin=np.zeros((20,2),dtype=np.int64)
    for r in labels.values():
        if r['label'] in ('positive','negative'):denomin[gi[r['group']],0 if r['label']=='positive' else 1]+=1
    # Paired cluster bootstrap: same source groups drawn for every candidate.
    rng=np.random.default_rng(0);draws=rng.integers(0,20,(2000,20))
    den=denomin[draws].sum(axis=1)
    valid=np.all(den>0,axis=1);check(valid.sum()>0,'no valid bootstrap')
    metrics=[];group_rows=[];loo=[];paired=[]
    for k,r in pred.items():paired.append({**r,'label':labels[k]['label']})
    for name in POLICY_NAMES:
        lost=Counter();mat=np.zeros((20,3),dtype=np.int64)
        for k,r in pred.items():
            act=r[name];b=r['d1_action'];check(act==b or (b=='PASS' and act=='CONFIRM'),'not monotone')
            if act!=b:
                lab=labels[k]['label'];lost[lab]+=1
                mat[gi[labels[k]['group']],['positive','negative','unresolved'].index(lab)]+=1
        bp=-100*mat[draws].sum(axis=1)[valid,:2]/den[valid]
        p_ci,n_ci=np.quantile(bp,[.025,.975],axis=0).T.tolist()
        p,n,u=[lost[k] for k in ['positive','negative','unresolved']]
        rec={'method':name,'positive_pass':base['positive']-p,'negative_pass':base['negative']-n,'unresolved_pass':base['unresolved']-u,'positive_withdrawn':p,'negative_lost':n,'unresolved_withdrawn':u,'extra_confirm':p+n+u,'confirm':confirm+p+n+u,'positive_delta_pp':-100*p/3273,'negative_delta_pp':-100*n/14101,'positive_ci_low_pp':p_ci[0],'positive_ci_high_pp':p_ci[1],'negative_ci_low_pp':n_ci[0],'negative_ci_high_pp':n_ci[1],'positive_groups':int((mat[:,0]>0).sum()),'bootstrap_valid':int(valid.sum()),'count_gate':p>=31 and n<=423,'statistics_gate':p_ci[1]<0 and n_ci[0]>=-3,'reference_all_gates':p>=31 and n<=423 and p_ci[1]<0 and n_ci[0]>=-3}
        metrics.append(rec)
        for j,g in enumerate(groups):
            x,y,z=map(int,mat[j]);gp,gn=map(int,denomin[j])
            group_rows.append({'method':name,'group':g,'positive_total':gp,'negative_total':gn,'positive_withdrawn':x,'negative_lost':y,'unresolved_withdrawn':z})
            loo.append({'method':name,'omitted_group':g,'positive_withdrawn':p-x,'negative_lost':n-y,'positive_delta_pp':-100*(p-x)/(3273-gp),'negative_delta_pp':-100*(n-y)/(14101-gn)})
    return metrics,group_rows,loo,paired,{'D1':dict(base),'D1_confirm':confirm,**{k:dict(v) for k,v in hist.items()}}
def run(data,images,out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    state={'status':'PREFLIGHT','verified_images':0,'scored_regions':0,'gpu_calls':0,'detector_calls':0,'vlm_calls':0,'fitting_calls':0}
    jout(out/'STATUS.json',state)
    try:
        hashes=verify_data(data)
        m=unique(readcsv(data/'manifest.csv'));d=unique(readcsv(data/'detector_features_pass_only.csv'))
        cache=json.loads((data/'cache_audit.json').read_text())
        models=model_roster(json.loads((data/'source_models.json').read_text()))
        check(len(m)==24000 and set(d)=={k for k,r in m.items() if r['d1_action']=='PASS'},'manifest/PASS roster')
        by=defaultdict(list)
        for r in m.values():
            check(r['d1_action'] in ['PASS','NONPASS','CONFIRM'],'action')
            by[r['image_name']].append(r)
        check(len(by)==1000 and all(len(v)==24 for v in by.values()),'image roster')
        for n,rows in sorted(by.items()):
            r=rows[0]
            check(Path(n).name==n and all(all(t[k]==r[k] for k in ['image_name','image_sha256','image_rgb_sha256','image_width','image_height','image_id']) for t in rows),'image manifest')
            verified_image(images/n,r)
            state['verified_images']+=1
        state['status']='IMAGE_PREFLIGHT_PASS';jout(out/'STATUS.json',state)
        # No label data read until all predictions are committed to disk.
        feats=[];pred=[]
        for i,(n,rows) in enumerate(sorted(by.items()),1):
            rgb=verified_image(images/n,rows[0]);gv,gray=globalstats(rgb)
            for r in rows:
                if r['d1_action']=='PASS':
                    k=r['id'];dv={f:float(d[k][f]) for f in D};rv,_=localstats(gray,*[float(r[f]) for f in ['cx','cy','radius']])
                    f={**gv,**dv,**rv};check(set(f)==set(G+D+R) and all(map(math.isfinite,f.values())),'feature values')
                    feats.append({'id':k,**f})
                else:f=None
                pred.append({k:r[k] for k in ['id','image_id','source_group_id','d1_action']}|decide(r['d1_action'],models,f))
            if i%100==0:print('Image feature extraction and scoring',i,'/1000',flush=True)
        check(len(feats)==len(d) and len(pred)==24000,'coverage')
        csvout(out/'features_no_labels.csv',feats);csvout(out/'predictions_no_labels.csv',pred)
        state.update(status='PREDICTIONS_COMMITTED',scored_regions=len(feats),predictions_sha256=file_sha(out/'predictions_no_labels.csv'),features_sha256=file_sha(out/'features_no_labels.csv'))
        jout(out/'STATUS.json',state)
        labels=unique(readcsv(data/'labels_evaluation_only.csv'))
        check(file_sha(out/'predictions_no_labels.csv')==state['predictions_sha256'],'prediction file changed')
        metrics,groups,loo,paired,baseline=evaluate(unique(pred),labels)
        csvout(out/'metrics.csv',metrics);csvout(out/'group_counts.csv',groups);csvout(out/'leave_one_group.csv',loo);csvout(out/'paired_actions.csv',paired)
        main=next(r for r in metrics if r['method']=='M1_majority')
        state.update(status='COMPLETE_OBSERVED_PANEL_TRANSFER',primary=main,secondary=next(r for r in metrics if r['method']=='M3_majority'),historical_baselines=baseline,elapsed_seconds=time.monotonic()-started,data_sha256=hashes,python=platform.python_version(),numpy=np.__version__,pillow=pillow_version,source_cache=cache['status'],independent_confirmation=False)
        jout(out/'STATUS.json',state);print(json.dumps(state,indent=2),flush=True)
    except Exception as e:
        state.update(status='BLOCKED_OR_FAILED',error=str(e),elapsed_seconds=time.monotonic()-started)
        jout(out/'STATUS.json',state);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    a=p.parse_args();run(a.data,a.images,a.out)
