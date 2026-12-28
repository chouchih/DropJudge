#!/usr/bin/env python3
import argparse, csv, hashlib, io, json, math, platform, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, __version__ as PIL_VERSION

P2_SHA='027d4899e30a63417b719dc29019751718a258e73e85465126763ffa34ca68d0'
P3_SHA='9265a7a1f420137a095e3f65312f1fce10c63a28176d766fba60c524669225bb'
T=0.1524452418088913
G=['laplacian_variance_320x180','brightness_mean_luma_u8','contrast_std_luma_u8','dark_pixel_fraction_le_5','bright_pixel_fraction_ge_250']
D=['score_d1','global_score','local_score','near_count_1p5r','near_max_conf','nearest_distance_capped_r','crop_padding_ratio']
R=['disk_mean','disk_std','disk_lapvar','disk_extreme','annulus_mean','annulus_std','annulus_lapvar','log_lapvar_disk_minus_annulus']
FEATURES=G+D+R
LABELS=['positive','negative','unresolved']
def check(cond, msg):
    if not cond: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def readzip(p,expected):
    check(sha(p.read_bytes())==expected, f'source SHA mismatch {p}')
    z=zipfile.ZipFile(p); check(len(z.namelist())==len(set(z.namelist())), 'duplicate ZIP name')
    check(z.testzip() is None,'CRC failure'); return z
def jl(z,n): return [json.loads(x) for x in z.read(n).decode('utf-8-sig').splitlines() if x.strip()]
def cr(z,n): return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def unique(rows,key='id'):
    d={r[key]:r for r in rows};check(len(d)==len(rows),f'duplicate {key}');return d
def csvout(p,rows,fields=None):
    with p.open('w',encoding='utf-8',newline='') as f:
        if fields is None: fields=list(rows[0])
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def jout(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def close(a,b,tol=1e-9): return abs(float(a)-float(b))<=tol
def shape_boxes(raw, local=False, meta=None):
    res=[]; zero=0
    for b in raw:
        if local:
            a,c,d,e=map(float,b['xyxy']); s=float(b['confidence']);k=b['class_id']
        else:
            a,c,w,h,s,k=map(float,b);d=a+w;e=c+h
            check(w>=0 and h>=0,'negative global extent')
            if w==0 or h==0: zero+=1;continue
        check(all(map(math.isfinite,[a,c,d,e,s,k])) and int(k)==k and 1<=k<=10 and 0<=s<=1 and d>=a and e>=c,'bad box')
        if a==d or c==e: zero+=1;continue
        if local:
            x0,y0,x1,y1=map(float,meta['source_window_xyxy']);ow,oh=map(float,meta['output_size'])
            sx=(x1-x0)/ow;sy=(y1-y0)/oh
            a,c,d,e=x0+a*sx,y0+c*sy,x0+d*sx,y0+e*sy
        res.append((a,c,d,e,s))
    return np.asarray(res,dtype=np.float64).reshape(-1,5),zero
def distances(boxes,cx,cy):
    return np.hypot(np.maximum(np.maximum(boxes[:,0]-cx,0),cx-boxes[:,2]),np.maximum(np.maximum(boxes[:,1]-cy,0),cy-boxes[:,3]))
def detector(g,l,cx,cy,r,pad):
    gd=distances(g,cx,cy);ld=distances(l,cx,cy)
    gs=float(np.max(g[gd<=r,4],initial=0));ls=float(np.max(l[ld<=r,4],initial=0))
    all_d=np.concatenate([gd,ld]);all_s=np.concatenate([g[:,4],l[:,4]])
    mask=all_d<=1.5*r
    check(0<=pad<=1,'bad padding')
    return dict(zip(D,[max(gs,ls),gs,ls,int(mask.sum()),float(np.max(all_s[mask],initial=0)),float(min(1.5,np.min(all_d,initial=1.5*r)/r)),pad]))
def localstats(gray,cx,cy,r):
    h,w=gray.shape
    check(r>0 and all(map(math.isfinite,[cx,cy,r])),'bad query')
    x0=math.floor(cx-2*r);x1=math.ceil(cx+2*r);y0=math.floor(cy-2*r);y1=math.ceil(cy+2*r)
    xx=np.arange(x0,x1)+.5;yy=np.arange(y0,y1)+.5
    ds=(xx[None,:]-cx)**2+(yy[:,None]-cy)**2
    md=ds<=r*r;ma=(ds>r*r)&(ds<=4*r*r)
    ix=(xx>=0)&(xx<w);iy=(yy>=0)&(yy<h)
    # Slice actual native pixels; mask has no artificial boundary or outside padding.
    m1=md[np.ix_(iy,ix)];m2=ma[np.ix_(iy,ix)]
    a=gray[max(0,y0):min(h,y1),max(0,x0):min(w,x1)].astype(np.float64)
    check(a.shape==m1.shape and min(a.shape)>=3,'crop support mismatch')
    lap=-4*a[1:-1,1:-1]+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
    def calc(m):
        im=m[1:-1,1:-1]&m[:-2,1:-1]&m[2:,1:-1]&m[1:-1,:-2]&m[1:-1,2:]
        vals=a[m];lv=lap[im];check(len(vals)>0 and len(lv)>=2,'insufficient pixel support')
        return float(vals.mean()),float(vals.std()),float(lv.var()),float(((vals<=5)|(vals>=250)).mean()),len(vals),len(lv)
    d=calc(m1);s=calc(m2)
    return dict(zip(R,[d[0],d[1],d[2],d[3],s[0],s[1],s[2],math.log1p(d[2])-math.log1p(s[2])])),{'disk_coverage':d[4]/int(md.sum()),'annulus_coverage':s[4]/int(ma.sum()),'disk_pixels':d[4],'annulus_pixels':s[4],'disk_lap_pixels':d[5],'annulus_lap_pixels':s[5]}
def ranks(x):
    ix=np.argsort(x,kind='stable');v=x[ix];starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];ends=np.r_[starts[1:],len(x)]
    y=np.empty(len(x));y[ix]=np.repeat((starts+ends-1)/2,ends-starts);return y/max(1,len(x)-1)
def pairs(x,y): # y: 0 negative,1 positive,2 unresolved
    p=x[y==1];n=np.sort(x[y==0]);total=len(p)*len(n)
    if not total:return 0.,0
    lo=np.searchsorted(n,p,'left');hi=np.searchsorted(n,p,'right')
    return float(np.sum((lo+hi)*.5)),total
def group_pair(x,y,groups):
    hit=tot=0;vals=[]
    for ix in groups:
        h,t=pairs(x[ix],y[ix])
        if t: hit+=h;tot+=t;vals.append(h/t)
    return {'micro':hit/tot if tot else None,'macro':float(np.mean(vals)) if vals else None,'strata':len(vals),'pairs':tot}
def envelope(x,y,budget=197,cap=None):
    order=np.argsort(-x,kind='stable');v=x[order];ends=np.r_[np.flatnonzero(v[1:]!=v[:-1])+1,len(x)]
    c=np.stack([np.cumsum(y[order]==k) for k in (1,0,2)],axis=1)
    rows=[{'threshold':None,'positive_withdrawn':0,'negative_lost':0,'unresolved_withdrawn':0,'extra_confirm':0}]
    for e in ends:
        p,n,u=map(int,c[e-1]);rows.append(dict(threshold=float(v[e-1]),positive_withdrawn=p,negative_lost=n,unresolved_withdrawn=u,extra_confirm=int(e)))
    eligible=[r for r in rows if r['negative_lost']<=budget and (cap is None or r['extra_confirm']<=cap)]
    best=max(eligible,key=lambda r:(r['positive_withdrawn'],-r['negative_lost'],-r['extra_confirm'],float('inf') if r['threshold'] is None else r['threshold']))
    return best,rows
def counts(rows,field):
    return {**{l+'_pass':sum(r['label']==l and r[field]=='PASS' for r in rows) for l in LABELS},'confirm':sum(r[field]=='CONFIRM' for r in rows)}
def main(p2,p3,out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    z=readzip(p2,P2_SHA);z3=readzip(p3,P3_SHA)
    m=unique(jl(z,'data/TRAIN_D1_MANIFEST.jsonl'));f=unique(jl(z,'prior_results/D1_FEATURES.jsonl'));a=unique(jl(z,'prior_results/C0_D1_PREDICTIONS.jsonl'))
    l=unique([r for r in jl(z,'prior_results/D1_LOCAL_BOXES.jsonl') if r.get('record_type')!='header'],'query_id')
    im=unique(cr(z,'data/TRAIN_IMAGE_MANIFEST.csv'),'file_name');q=unique(cr(z,'results/QUALITY_DIAGNOSTICS_BY_IMAGE.csv'),'image_name')
    gb=json.loads(z.read('prior_results/global_export.json'))['images']
    anomaly={r['image_name'] for r in jl(z,'prior_results/D1_GLOBAL_ANOMALY_IMAGES.jsonl')}
    check(len(m)==9600 and set(m)==set(f)==set(a)==set(l),'region identity')
    check(len(im)==400 and set(im)==set(q)==set(gb)=={v['image_name'] for v in m.values()},'image identity')
    check(len(anomaly)==79,'global anomaly count')
    by=defaultdict(list)
    for row in m.values():
        check(row['split']=='train','not train');by[row['image_name']].append(row)
    groups=unique(cr(z3,'results/image_groups.csv'),'image_id');folds=cr(z3,'results/fold_assignments.csv')
    check(len(groups)==400 and len({r['duplicate_group'] for r in groups.values()})==391 and len(folds)==2000,'group roster')
    check(set(groups)=={r['image_id'] for r in m.values()},'group IDs')
    for i in range(1,6):
        rr=[r for r in folds if int(r['outer_fold'])==i];check(len(rr)==400 and set(unique(rr,'image_id'))==set(groups),'fold IDs')
        check(Counter(r['role'] for r in rr)=={'fit':240,'calibrate':80,'holdout':80},'fold counts')
        gg=defaultdict(set)
        for r in rr:
            check(r['duplicate_group']==groups[r['image_id']]['duplicate_group'],'fold group mismatch');gg[r['duplicate_group']].add(r['role'])
        check(all(len(v)==1 for v in gg.values()),'group leakage')
    check(Counter(r['image_id'] for r in folds if r['role']=='holdout')==Counter({i:1 for i in groups}),'holdout coverage')
    zz=zipfile.ZipFile(io.BytesIO(z.read('data/TRAIN_ONLY_INPUTS.zip')))
    check(set(zz.namelist())=={'images/'+n for n in im}|{'annotations/train_real.json','TRAIN_IMAGE_MANIFEST.csv'},'train-only ZIP roster')
    table=[];aud=[];meta=[];gdiff=[];maxerror=0.;maxgerr=0.
    action_by={}
    for j,(name,rows) in enumerate(sorted(by.items()),1):
        src=im[name];check(src['split']=='train' and len(rows)==24 and {(int(r['row']),int(r['col'])) for r in rows}=={(i,k) for i in range(4) for k in range(6)},'grid')
        b=zz.read('images/'+name);check(sha(b)==src['file_sha256'],'image byte SHA')
        with Image.open(io.BytesIO(b)) as p:
            rgb=p.convert('RGB');check(sha(rgb.tobytes())==src['rgb_sha256'],'RGB SHA');w,h=rgb.size
            check((w,h)==(int(src['width']),int(src['height'])),'image shape')
            gray=np.asarray(rgb.convert('L'));gsmall=np.asarray(rgb.resize((320,180),Image.Resampling.BILINEAR).convert('L'),dtype=np.float32)
        lap=-4*gsmall[1:-1,1:-1]+gsmall[:-2,1:-1]+gsmall[2:,1:-1]+gsmall[1:-1,:-2]+gsmall[1:-1,2:]
        gv=dict(zip(G,[float(lap.var()),float(gray.mean()),float(gray.std()),float((gray<=5).mean()),float((gray>=250).mean())]))
        frozen={k:float(q[name][k]) for k in G}
        for k in G:
            err=abs(gv[k]-frozen[k]);maxgerr=max(maxgerr,err)
            if k==G[0]:
                if err>1e-4: gdiff.append({'image_name':name,'feature':k,'frozen':frozen[k],'recomputed':gv[k],'abs_error':err})
                check((gv[k]<25)==(frozen[k]<25),'recomputed clarity flag differs')
            else: check(err<=1e-6,'native G mismatch '+k)
        g,gz=shape_boxes(gb[name]);check(gz==0 or name in anomaly,'unexpected global zero')
        for r in sorted(rows,key=lambda x:x['id']):
            k=r['id'];f0=f[k];a0=a[k];l0=l[k];cx,cy,rad=map(float,[r['cx'],r['cy'],r['radius']])
            check(all(rr['image_id']==r['image_id'] for rr in (f0,a0,l0)) and groups[r['image_id']]['image_name']==name,'image id mismatch')
            check(all(rr['image_sha256']==src['file_sha256'] for rr in (r,f0,l0)) and all(rr['image_rgb_sha256']==src['rgb_sha256'] for rr in (r,f0)),'image hashes')
            check((r['image_width'],r['image_height'])==(w,h) and (l0['image_width'],l0['image_height'])==(w,h),'geometry dims')
            check(l0['valid'] is True and l0['crop_metadata']['query']==[cx,cy,rad] and [f0['cx'],f0['cy'],f0['radius']]==[cx,cy,rad],'geometry mismatch')
            lb,lz=shape_boxes(l0['boxes'],True,l0['crop_metadata'])
            dv=detector(g,lb,cx,cy,rad,1-float(l0['crop_metadata']['observed_pixel_fraction']))
            for dk in D[:3]:
                err=abs(dv[dk]-float(f0[dk]));maxerror=max(maxerror,err);check(err<=1e-9,'detector score mismatch')
            check(close(dv['score_d1'],a0['score_d1']),'cached action score mismatch')
            valid=name not in anomaly and lz==0;act='CONFIRM' if not valid else ('PASS' if dv['score_d1']<=T else 'NONPASS')
            fixed='CONFIRM' if act=='PASS' and f0['quality']['low_clarity_gate'] else act
            check(all(rr['d1_valid']==valid and rr['global_anomaly']==(name in anomaly) and rr['local_anomaly']==bool(lz) for rr in (a0,f0)) and (a0['d1_action'],a0['quality_gate_action'])==(act,fixed),'frozen action mismatch')
            check(bool(frozen[G[0]]<25)==f0['quality']['low_clarity_gate'],'clarity flag')
            rv,au=localstats(gray,cx,cy,rad)
            vals={**frozen,**dv,**rv};check(list(vals)==FEATURES and all(math.isfinite(v) for v in vals.values()),'feature values')
            table.append({'id':k,**vals});aud.append({'id':k,**au})
            meta.append({'id':k,'image_id':r['image_id'],'image_name':name,'duplicate_group':groups[r['image_id']]['duplicate_group'],'d1_action':act,'fixed_action':fixed,'global_anomaly':name in anomaly,'local_anomaly':bool(lz)})
        if j%50==0: print('feature extraction',j,'/400',flush=True)
    csvout(out/'global_laplacian_recompute_differences.csv',gdiff,['image_name','feature','frozen','recomputed','abs_error']);csvout(out/'features_no_labels.csv',table);csvout(out/'geometry_audit.csv',aud);csvout(out/'region_metadata.csv',meta);csvout(out/'frozen_folds.csv',folds)
    # Only now load GT evaluation labels. No feature extraction reads outcomes.
    gt=unique(jl(z,'data/GT_EVALUATION_ONLY.jsonl'));old=unique(jl(z,'prior_results/PAIRED_POINT_RESULTS.jsonl'));p3a=unique(cr(z3,'results/paired_point_actions.csv'))
    check(set(gt)==set(old)==set(p3a)==set(m),'GT/historical identity')
    evaluation=[];objects=Counter();frame=Counter()
    for row in meta:
        k=row['id'];g0=gt[k];o0=old[k];p0=p3a[k];lab=g0['label'];check(lab in LABELS and lab==o0['label']==p0['label'] and row['image_id']==g0['image_id']==o0['image_id']==p0['image_id'],'label identity')
        check(row['d1_action']==o0['d1_action']==p0['d1_action'] and row['fixed_action']==o0['quality_gate_action']==p0['fixed_action'],'historical action identity')
        check(p0['candidate_action']==row['d1_action'] or row['d1_action']=='PASS' and p0['candidate_action']=='CONFIRM','phase3 changed nonPASS')
        evaluation.append({**row,'label':lab,'phase3_action':p0['candidate_action'],'positive_source_ids':json.dumps(g0['positive_source_ids'])})
        if lab=='positive' and row['d1_action']=='PASS':
            frame[row['image_id']]+=1
            for obj in set(g0['positive_source_ids']):objects[(row['image_id'],str(obj))]+=1
    check(Counter(r['label'] for r in evaluation)=={'positive':1819,'negative':6592,'unresolved':1189},'label totals')
    baseline=counts(evaluation,'d1_action');fixed=counts(evaluation,'fixed_action');p3counts=counts(evaluation,'phase3_action')
    check(baseline==dict(positive_pass=277,negative_pass=4912,unresolved_pass=305,confirm=1896) and fixed==dict(positive_pass=262,negative_pass=4749,unresolved_pass=285,confirm=2094) and p3counts==dict(positive_pass=259,negative_pass=4687,unresolved_pass=277,confirm=2167),'baseline totals')
    csvout(out/'evaluation_only.csv',evaluation)
    csvout(out/'dangerous_pass_by_image.csv',[{'image_id':i,'positive_pass':v} for i,v in frame.most_common()])
    csvout(out/'positive_annotation_contributions.csv',[{'image_id':i,'annotation_id':obj,'positive_pass_regions':v} for (i,obj),v in objects.most_common()])
    mask=np.asarray([r['d1_action']=='PASS' for r in evaluation]);y=np.asarray([LABELS.index(r['label']) for r in evaluation])[mask];y=np.where(y==0,1,np.where(y==1,0,2))
    ids=np.asarray([r['image_id'] for r in evaluation])[mask]
    xx={k:np.asarray([r[k] for r in table],dtype=float)[mask] for k in FEATURES}
    check(len(y)==5494 and Counter(y)=={1:277,0:4912,2:305},'PASS roster')
    ig=defaultdict(list);zg=defaultdict(list);tg=defaultdict(list)
    for i,(iid,d) in enumerate(zip(ids,xx['score_d1'])):
        ig[iid].append(i);tg[(iid,float(d))].append(i)
        if d==0: zg[iid].append(i)
    candidates=[]
    for k in FEATURES:
        fam='G' if k in G else 'D' if k in D else 'R'
        for sign,direction in [(1,'high'),(-1,'low')]:candidates.append((fam,k+'__'+direction,sign*xx[k]))
    rd=ranks(xx['score_d1'])
    for k in R:
        for sign,direction in [(1,'high'),(-1,'low')]:candidates.append(('D1_R_rank',k+'__'+direction+'__D1_rank',.5*(rd+ranks(sign*xx[k]))))
    check(len(candidates)==56,'candidate family')
    metrics=[];bestrows=[];front=out/'threshold_blocks.csv'
    with front.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=['family','candidate','threshold','positive_withdrawn','negative_lost','unresolved_withdrawn','extra_confirm']);writer.writeheader()
        for fam,name,x in candidates:
            b,blocks=envelope(x,y);bc,_=envelope(x,y,cap=480)
            for r0 in blocks:writer.writerow({'family':fam,'candidate':name,**r0})
            for cap,b0 in [('none',b),('480_proposed',bc)]:
                bestrows.append({'family':fam,'candidate':name,'extra_confirm_cap':cap,**b0,'reference_70_197_met':b0['positive_withdrawn']>=70})
            hh,tt=pairs(x,y)
            record={'family':fam,'candidate':name,'overall_auc':hh/tt,'unique_scores':len(np.unique(x))}
            for prefix,gg in [('within_image',ig),('d1_zero_within_image',zg),('same_image_exact_d1_tie',tg)]:
                pp=group_pair(x,y,[np.asarray(v) for v in gg.values()]);record.update({prefix+'_'+k:v for k,v in pp.items()})
            metrics.append(record)
    csvout(out/'ranking_diagnostics.csv',metrics);csvout(out/'retrospective_envelope.csv',bestrows)
    csvout(out/'feature_distribution.csv',[{'feature':k,'min':float(v.min()),'max':float(v.max()),'median':float(np.median(v)),'std':float(v.std()),'unique':len(np.unique(v)),'zero':int((v==0).sum())} for k,v in xx.items()])
    bestfam={}
    for fam in ['G','D','R','D1_R_rank']:
        for cap in ['none','480_proposed']:
            bestfam[fam+'_'+cap]=max((r for r in bestrows if r['family']==fam and r['extra_confirm_cap']==cap),key=lambda r:(r['positive_withdrawn'],-r['negative_lost'],-r['extra_confirm']))
    zero=xx['score_d1']==0
    report={'status':'RRG01_CPU_DIAGNOSTICS_COMPLETED','scope':'POST_HOC_DEVELOPMENT_ONLY','data':{'images':400,'regions':9600,'test_images_accessed':0,'source_groups':'UNRESOLVED','duplicate_groups':391},'baseline':baseline,'fixed_gate':fixed,'phase3':p3counts,'audit':{'max_D1_score_abs_error':maxerror,'max_G_abs_error':maxgerr,'global_laplacian_recompute_differences':len(gdiff),'historical_G_used_unchanged':True,'all_byte_and_RGB_hashes_verified':400,'original_anomaly_confirm_count':sum(r['d1_action']=='CONFIRM' and (r['global_anomaly'] or r['local_anomaly']) for r in meta),'qsvr':'MISSING_FROZEN_HAZYDET_SCORE','min_disk_coverage':min(r['disk_coverage'] for r in aud),'min_annulus_coverage':min(r['annulus_coverage'] for r in aud)},'positive_pass_distribution':{'images':len(frame),'distinct_image_annotation_pairs':len(objects),'annotation_pairs_in_multiple_circles':sum(v>1 for v in objects.values()),'max_per_image':max(frame.values()),'top_10_images_positive_pass':sum(v for _,v in frame.most_common(10)),'track_count':'UNKNOWN'},'zero_D1_score_PASS':{'positive':int((zero&(y==1)).sum()),'negative':int((zero&(y==0)).sum()),'unresolved':int((zero&(y==2)).sum())},'best_envelopes':bestfam,'d1_high_envelope':next(r for r in bestrows if r['candidate']=='score_d1__high' and r['extra_confirm_cap']=='none'),'d1_high_ranking':next(r for r in metrics if r['candidate']=='score_d1__high'),'resource':{'gpu_calls':0,'detector_calls':0,'qwen_calls':0,'model_fits':0,'elapsed_seconds':time.monotonic()-started,'python':platform.python_version(),'numpy':np.__version__,'pillow':PIL_VERSION},'limitations':['56 pre-fixed candidates; threshold/feature winner selected using same development labels; no validation or deployable threshold','Rank family transductive descriptive only','Annotation IDs are not trajectory IDs','Source groups unknown; no inferential bootstrap or generalization claim','No human recognizability assessment'] }
    jout(out/'SUMMARY.json',report);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase2',required=True,type=Path);p.add_argument('--phase3',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();main(a.phase2,a.phase3,a.out)
