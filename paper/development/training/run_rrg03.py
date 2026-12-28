#!/usr/bin/env python3
import argparse,csv,hashlib,io,json,math,time,warnings,zipfile,platform
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
RRG01_SHA='9d2dc9b57d9d05bc7b7c7deb877b1ae31276fdf368a0c121f905c26ac791dc1d'
P3_SHA='9265a7a1f420137a095e3f65312f1fce10c63a28176d766fba60c524669225bb'
G=['laplacian_variance_320x180','brightness_mean_luma_u8','contrast_std_luma_u8','dark_pixel_fraction_le_5','bright_pixel_fraction_ge_250']
D=['score_d1','global_score','local_score','near_count_1p5r','near_max_conf','nearest_distance_capped_r','crop_padding_ratio']
R=['disk_mean','disk_std','disk_lapvar','disk_extreme','annulus_mean','annulus_std','annulus_lapvar','log_lapvar_disk_minus_annulus']
CANDIDATES={'M0':G,'M1':G+D,'M2':G+R,'M3':G+D+R,'B_D1':['score_d1'],'B_GLOBAL':['global_score']}
def require(x,msg):
    if not x:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadzip(p,h):
    require(sha(p)==h,'input digest mismatch: '+str(p));z=zipfile.ZipFile(p);require(z.testzip() is None,'CRC');return z
def read(z,n):return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def unique(rows,key='id'):
    d={r[key]:r for r in rows};require(len(d)==len(rows),'duplicate '+key);return d
def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def write_json(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def choose(scores,labels,negative_total):
    require(len(scores)==len(labels) and np.isfinite(scores).all(),'cal scores')
    budget=3*int(negative_total)//100;threshold=None;best=(0,0,float('inf'));trace=[]
    if not len(scores):return threshold,budget,trace
    o=np.argsort(-scores,kind='stable');s=scores[o];y=labels[o]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,len(s)]
    cp=np.cumsum(y=='positive');cn=np.cumsum(y=='negative');cu=np.cumsum(y=='unresolved')
    for e in ends:
        t=float(s[e-1]);p=int(cp[e-1]);n=int(cn[e-1]);u=int(cu[e-1])
        trace.append({'threshold':t,'positive_withdrawn':p,'negative_lost':n,'unresolved_withdrawn':u,'extra_confirm':int(e),'budget':budget,'feasible':n<=budget})
        if n<=budget and p>0 and (p,-n,t)>best:best=(p,-n,t);threshold=t
    return threshold,budget,trace
def metric(y,select):
    c={k:int(np.sum(select&(y==k))) for k in ['positive','negative','unresolved']}
    return {'positive_withdrawn':c['positive'],'negative_lost':c['negative'],'unresolved_withdrawn':c['unresolved'],'extra_confirm':int(select.sum())}
def auc_pair(s,y):
    p=s[y=='positive'];n=np.sort(s[y=='negative']);t=len(p)*len(n)
    if not t:return 0.,0
    a=np.searchsorted(n,p,'left');b=np.searchsorted(n,p,'right')
    return float(((a+b)*.5).sum()),t
def group_auc(s,y,images,mask):
    d=defaultdict(list)
    for i in np.flatnonzero(mask):d[images[i]].append(i)
    vals=[];hit=tot=0
    for v in d.values():
        a,t=auc_pair(s[v],y[v])
        if t:vals.append(a/t);hit+=a;tot+=t
    return {'macro':float(np.mean(vals)) if vals else None,'micro':hit/tot if tot else None,'images':len(vals),'pairs':int(tot)}
def run(src,p3,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    z=loadzip(src,RRG01_SHA);old=loadzip(p3,P3_SHA)
    e=read(z,'results/evaluation_only.csv');feat=unique(read(z,'results/features_no_labels.csv'));meta=unique(read(z,'results/region_metadata.csv'))
    require(len(unique(e))==9600 and set(feat)==set(meta)=={r['id'] for r in e},'roster')
    e.sort(key=lambda r:(r['image_name'],{'positive':0,'negative':1,'unresolved':2}[r['label']],r['id']))
    ids=np.array([r['id'] for r in e]);y=np.array([r['label'] for r in e]);base=np.array([r['d1_action'] for r in e]);images=np.array([r['image_id'] for r in e]);groups=np.array([r['duplicate_group'] for r in e]);names=np.array([r['image_name'] for r in e])
    passmask=base=='PASS';decided=passmask&(y!='unresolved')
    require(Counter(y)=={'positive':1819,'negative':6592,'unresolved':1189} and Counter(y[passmask])=={'positive':277,'negative':4912,'unresolved':305},'baseline')
    require(sum(base=='CONFIRM')==1896 and len(set(images))==400 and len(set(groups))==391,'anomaly/groups')
    for r in e:
        k=r['id'];require(all(r[x]==meta[k][x] for x in ['image_id','image_name','duplicate_group','d1_action','fixed_action']),'meta mismatch')
        require(set(feat[k])=={'id'}|set(G+D+R),'feature whitelist')
    X=np.array([[float(feat[k][f]) for f in G+D+R] for k in ids],dtype=np.float64);require(np.isfinite(X).all(),'nonfinite features')
    for im in set(images):require(np.all(X[images==im,:5]==X[images==im,:5][0]),'G differs within image')
    folds=read(z,'results/frozen_folds.csv');oldfold=read(old,'results/fold_assignments.csv')
    def foldset(rr):return {(r['outer_fold'],r['image_id'],r['duplicate_group'],r['role']) for r in rr}
    require(len(folds)==len(oldfold)==2000 and foldset(folds)==foldset(oldfold),'fold mismatch')
    lookup={r['image_id']:r['duplicate_group'] for r in e};roles={};hold_id=np.zeros(len(e),int)
    for k in range(1,6):
        fr=[r for r in folds if int(r['outer_fold'])==k];require(len({r['image_id'] for r in fr})==400 and Counter(r['role'] for r in fr)=={'fit':240,'calibrate':80,'holdout':80},'fold roster')
        gset=defaultdict(set);mapping={}
        for r in fr:
            require(lookup[r['image_id']]==r['duplicate_group'],'group identity');gset[r['duplicate_group']].add(r['role']);mapping[r['image_id']]=r['role']
        require(all(len(v)==1 for v in gset.values()),'duplicate leakage');role=np.array([mapping[i] for i in images]);roles[k]=role
        h=role=='holdout';require(np.all(hold_id[h]==0),'duplicate holdout');hold_id[h]=k
    require(np.all(hold_id>0),'holdout coverage')
    oldpts=unique(read(old,'results/paired_point_actions.csv'));oldmodels=json.loads(old.read('results/fold_models.json'))
    require(set(oldpts)==set(ids) and all(oldpts[k]['label']==y[i] and oldpts[k]['d1_action']==base[i] and int(oldpts[k]['outer_fold'])==hold_id[i] for i,k in enumerate(ids)),'Phase3 identity')
    all_actions={};all_scores={};foldstats=[];params=[];traces=[];summaries=[];rank=[]
    for method,columns in CANDIDATES.items():
        ix=[(G+D+R).index(f) for f in columns];x=X[:,ix];sall=np.full(len(e),np.nan);sel=np.zeros(len(e),bool)
        for f in range(1,6):
            role=roles[f];fit=(role=='fit')&decided;cal=role=='calibrate';hold=role=='holdout'
            calpass=cal&passmask
            if method.startswith('M'):
                require(set(y[fit])=={'positive','negative'},'one-class fit')
                scaler=StandardScaler().fit(x[fit]);model=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=20261221)
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning);model.fit(scaler.transform(x[fit]),(y[fit]=='positive').astype(int))
                if method=='M0':
                    # Predict once per image, copy identical scores. Row order follows Phase3.
                    _,first,inv=np.unique(names,return_index=True,return_inverse=True)
                    pred=model.predict_proba(scaler.transform(x[first]))[:,1][inv]
                else:pred=model.predict_proba(scaler.transform(x))[:,1]
                model_info={'features':columns,'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'coef':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),'iterations':int(model.n_iter_[0]),'fit_positive':int(np.sum(fit&(y=='positive'))),'fit_negative':int(np.sum(fit&(y=='negative')))}
            else:
                pred=x[:,0];model_info={'features':columns,'fit_positive':0,'fit_negative':0,'fit':'NONE'}
            # Predictions are calculated using fit-only parameters. Threshold function gets calibration only.
            tau,budget,trace=choose(pred[calpass],y[calpass],np.sum(cal&(y=='negative')))
            csel=calpass&(pred>=tau) if tau is not None else np.zeros(len(e),bool)
            hsel=hold&passmask&(pred>=tau) if tau is not None else np.zeros(len(e),bool)
            require(not np.any(sel&hold) and np.isnan(sall[hold]).all(),'duplicate predictions')
            sall[hold]=pred[hold];sel|=hsel
            c=metric(y,csel);v=metric(y,hsel);require(c['negative_lost']<=budget,'cal budget')
            foldstats.append({'method':method,'fold':f,'threshold':tau,'cal_budget':budget,'cal_negative_total':int(np.sum(cal&(y=='negative'))),'holdout_negative_total':int(np.sum(hold&(y=='negative'))),**{'cal_'+k:n for k,n in c.items()},**{'holdout_'+k:n for k,n in v.items()}})
            params.append({'method':method,'fold':f,'threshold':tau,**model_info})
            traces.extend({'method':method,'fold':f,**r} for r in trace)
        require(np.isfinite(sall).all() and not np.any(sel&~passmask),'holdout action')
        action=np.where(sel,'CONFIRM',base)
        if method=='M0':
            original=np.array([oldpts[k]['candidate_action'] for k in ids]);mismatch=int(np.sum(action!=original));err=max(abs(sall[i]-float(oldpts[k]['risk_score'])) for i,k in enumerate(ids))
            therr=[]
            for f,prior in enumerate(oldmodels,1):
                current=next(x for x in params if x['method']=='M0' and x['fold']==f)
                a,b=current['threshold'],prior['threshold'];require((a is None)==(b is None),'M0 threshold activation mismatch')
                if a is not None:therr.append(abs(a-b))
            write_json(out/'M0_REPRODUCTION.json',{'action_mismatches':mismatch,'max_risk_score_abs_error':err,'max_threshold_abs_error':max(therr,default=0),'historical_sklearn':json.loads(old.read('results/FINAL_DECISION.json'))['sklearn'],'current_sklearn':sklearn.__version__})
            require(mismatch==0 and err<=1e-7 and max(therr,default=0)<=1e-7,'M0 reproduction failed; do not continue')
        all_actions[method]=action;all_scores[method]=sall
        c=metric(y,sel);a,n=auc_pair(sall[passmask],y[passmask]);same=group_auc(sall,y,images,passmask);zero=group_auc(sall,y,images,passmask&(X[:,5]==0))
        # Fold-specific models produce differently scaled probabilities; pooled AUC descriptive only.
        row={'method':method,**c,'remaining_positive_pass':277-c['positive_withdrawn'],'remaining_negative_pass':4912-c['negative_lost'],'remaining_unresolved_pass':305-c['unresolved_withdrawn'],'confirm_total':1896+c['extra_confirm'],'negative_loss_pp':100*c['negative_lost']/6592,'relative_positive_withdrawal_pct':100*c['positive_withdrawn']/277,'reference_count_pass':c['positive_withdrawn']>=70 and c['negative_lost']<=197,'proposed_workload_480_met':c['extra_confirm']<=480}
        summaries.append(row);rank.append({'method':method,'pooled_auc':a/n,**{'within_image_'+k:v for k,v in same.items()},**{'zero_D1_within_image_'+k:v for k,v in zero.items()}})
        print(method,json.dumps(row),flush=True)
    paired=[]
    for b in ['M1','B_D1','B_GLOBAL','M0','M2']:
        s=all_actions['M3']!=base;t=all_actions[b]!=base
        row={'comparison':'M3_vs_'+b}
        for lab in ['positive','negative','unresolved']:
            mask=y==lab;row[lab+'_M3_only']=int(np.sum(mask&s&~t));row[lab+'_comparator_only']=int(np.sum(mask&t&~s));row[lab+'_both']=int(np.sum(mask&s&t));row[lab+'_net']=int(np.sum(mask&s))-int(np.sum(mask&t))
        paired.append(row)
    by={r['method']:r for r in summaries};rk={r['method']:r for r in rank}
    m=by['M3'];delta_m1=m['positive_withdrawn']-by['M1']['positive_withdrawn'];delta_b=m['positive_withdrawn']-max(by[b]['positive_withdrawn'] for b in ['B_D1','B_GLOBAL'])
    dm=rk['M3']['within_image_macro']-rk['M1']['within_image_macro']
    decision={'status':'RRG03_COMPLETED_DEVELOPMENT_ONLY','primary_candidate':'M3','reference_count_pass':m['reference_count_pass'],'increment_vs_M1':delta_m1,'increment_vs_best_raw':delta_b,'proposed_increment_reference_7_met':delta_m1>=7 and delta_b>=7,'within_image_macro_delta_vs_M1':dm,'proposed_RRG04_macro_delta_0p02_met':dm>=.02,'conditional_research_continuation':m['reference_count_pass'] and delta_m1>=7 and delta_b>=7,'source_groups':'UNRESOLVED','test_data_access':0,'human_review_data_used':0,'gpu_calls':0,'detector_calls':0,'qwen_calls':0,'model_fits':20,'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'elapsed_seconds':time.monotonic()-start}
    write_csv(out/'summary_metrics.csv',summaries);write_csv(out/'fold_metrics.csv',foldstats);write_csv(out/'ranking_metrics.csv',rank);write_csv(out/'paired_increment.csv',paired);write_csv(out/'calibration_trace.csv',traces);write_json(out/'models.json',params);write_json(out/'DECISION.json',decision)
    pts=[{'id':ids[i],'image_id':images[i],'outer_fold':int(hold_id[i]),'label':y[i],'d1_action':base[i],**{m+'_score':float(all_scores[m][i]) for m in CANDIDATES},**{m+'_action':all_actions[m][i] for m in CANDIDATES}} for i in range(len(e))]
    write_csv(out/'holdout_point_actions.csv',pts);print(json.dumps(decision,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rrg01',type=Path,required=True);p.add_argument('--phase3',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.rrg01,a.phase3,a.out)
