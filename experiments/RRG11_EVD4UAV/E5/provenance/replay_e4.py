"""Rebuild two E4 selections without target labels. Only the E4 ZIP and the verified E4 code package are used."""
from pathlib import Path
import argparse,collections,csv,hashlib,io,json,math,zipfile
def need(x,t):
    if not x:raise ValueError(t)
def h(b):return hashlib.sha256(b).hexdigest()
def ix(rows,k='id'):
    a={r[k]:r for r in rows};need(len(a)==len(rows),'duplicate ID');return a
def run(archive,src):
    need(h(archive.read_bytes())=='75856f7096d34d944903eb0cf2cb0abc6cb2df52288ed64ea30327ef515de100','E4 external digest')
    def data(n):return (src/n).read_bytes()
    for ln in data('PACKAGE_SHA256SUMS').decode().splitlines():
        digest,n=ln.split('  ',1);need(h(data(n))==digest,'E4 source: '+n)
    with zipfile.ZipFile(archive) as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==7,'ZIP roster/CRC')
        names=set()
        for ln in z.read('RESULT_SHA256SUMS').decode().splitlines():
            digest,n=ln.split('  ',1);need(h(z.read(n))==digest,'manifest '+n);names.add(n)
        need(len(names)==6 and names|{'RESULT_SHA256SUMS'}==set(z.namelist()),'manifest roster')
        s=json.loads(z.read('SUMMARY.json'));lock=json.loads(z.read('ROUTE_LOCK.json'))
        need(s['status']=='M1_AND_SV_ROUTE_TASKS_LOCKED_NO_VLM' and not any(s[k] for k in ('gt_reads','vlm_calls','fit_calls','gpu_calls','detector_calls','training_calls','HazyDet_test_reads')),'scope')
        for n,k in [('ROUTE_LOCK.json','route_lock_sha256'),('SV_UNION_TASKS.jsonl','tasks_sha256')]:need(h(z.read(n))==s[k],k)
        for n,k in [('frozen/source_models.json','model_sha256'),('frozen/router.json','router_sha256'),('contracts/FROZEN_S_CONTRACT.json','sv_contract_sha256'),('contracts/PROTOCOL_E11.json','protocol_sha256')]:need(h(data(n))==s[k],k)
        def rows(n):return [json.loads(line) for line in z.read(n).splitlines()]
        fg=ix(rows('FRAME_GLOBAL_FEATURES.jsonl'),'image_id');mf=ix(rows('M1_FEATURES_PASS_ONLY.jsonl'));dec=ix(rows('RISK_DECISIONS_9600.jsonl'));tasks=rows('SV_UNION_TASKS.jsonl')
    fr=ix(list(csv.DictReader(io.StringIO(data('roster/FRAMES_400.csv').decode()))),'image_id')
    q=ix(list(csv.DictReader(io.StringIO(data('roster/QUERIES_9600.csv').decode()))))
    c=ix([json.loads(l) for l in data('cache/D1_BLIND_CACHE.jsonl').splitlines()])
    need(set(fr)==set(fg) and len(fr)==400 and set(q)==set(c)==set(dec) and len(q)==9600,'roster')
    for i,x in fg.items():need(all(x[k]==fr[i][k] for k in ('file_sha256','rgb_sha256')),'frame identity')
    mm=sorted([m for m in json.loads(data('frozen/source_models.json')) if m['method']=='M1'],key=lambda m:m['fold'])
    need([m['fold'] for m in mm]==[1,2,3,4,5],'folds')
    s0=set(data('cache/S0_960.txt').decode().splitlines());need(len(s0)==960 and sorted(s0)==lock['S0'],'S0')
    need(set(mf)=={i for i,r in c.items() if r['d1_action']=='PASS'},'detector feature coverage')
    pool={};base={};after={};delta=0.;votes=collections.Counter()
    for i,r in c.items():
        f=r['image_id'];d=dec[i];a=r['d1_action'];base[i]=a
        need(q[i]['image_id']==f==d['image_id']==lock['image_id'][i] and d['D1']==a and d['S0']==(i in s0),'alignment')
        if a=='PASS':
            m=mf[i];need(m['image_id']==f,'image feature correspondence')
            x=[m[k] for k in mm[0]['features']]
            need(len(x)==12 and all(math.isfinite(v) and v==(fg[f][k] if j<5 else r['detector_features'][k]) for j,(k,v) in enumerate(zip(mm[0]['features'],x))),'feature values')
            probs=[]
            for model in mm:
                z=math.fsum((v-u)/sd*b for v,u,sd,b in zip(x,model['scaler_mean'],model['scaler_scale'],model['coef']))+model['intercept']
                probs.append(1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z)))
            need(len(d['probabilities'])==5,'fold probability length')
            delta=max(delta,max(abs(u-v) for u,v in zip(d['probabilities'],probs)))
            vote=sum(p>=m0['threshold'] for p,m0 in zip(probs,mm));votes[vote]+=1
            risk=sum(p/m0['threshold'] for p,m0 in zip(probs,mm))/5
            need(d['votes']==vote and abs(d['mean_risk_threshold_ratio']-risk)<1e-11,'risk replay')
            if vote>=3:a='CONFIRM'
            else:pool[i]=risk
        else:need(d['probabilities']==[None]*5 and d['votes'] is None and d['mean_risk_threshold_ratio'] is None,'blocked scoring')
        after[i]=a;need(d['M1']==a,'M1 action')
    need(delta<1e-12 and lock['D1']==base and lock['M1']==after,'score or action mismatch')
    ranked=sorted(pool,key=lambda i:(-pool[i],i));old=s0&set(pool);k=len(old);new=set(ranked[:k]);union=old|new
    need(0<k<=960 and lock['K']==k and lock['old']==sorted(old) and lock['new']==sorted(new) and lock['union']==sorted(union),'route lock drift')
    rankmap={v:j for j,v in enumerate(ranked,1)}
    for i,x in dec.items():need(x['original_selected']==(i in old) and x['risk_selected']==(i in new) and x['risk_pool_rank']==rankmap.get(i),'decision ranks')
    need(len(tasks)==len(union),'union size')
    for rank,(i,t) in enumerate(zip(sorted(union),tasks),1):
        x=q[i];f=fr[x['image_id']]
        expected=dict(key=i+'|S-V',id=i,rank=rank,mode='NEW',original_selected=i in old,risk_selected=i in new,image_id=x['image_id'],image_name=f['image_name'],image_sha256=f['file_sha256'],image_rgb_sha256=f['rgb_sha256'],image_width=int(f['width']),image_height=int(f['height']),cx=float(x['cx']),cy=float(x['cy']),radius=float(x['radius']),source_group_id=f['original_component'],source_sequence_id=f['source_prefix'])
        need(t==expected,'union input drift')
    out={'D1_actions':dict(collections.Counter(base.values())),'M1_actions':dict(collections.Counter(after.values())),'S0':len(s0),'K_per_arm':k,'original_only':len(old-new),'risk_only':len(new-old),'selected_overlap':len(new&old),'unique_union':len(union),'M1_added_confirm':len(mf)-len(pool),'M1_scored_PASS':len(mf)}
    for n,v in out.items():need(s[n]==v,'summary mismatch '+n)
    out.update(status='CPU_REPLAY_PASS',frames=400,regions=len(c),source_sha256=h(archive.read_bytes()),max_abs_probability_delta=delta,votes=dict(votes),s0_removed=len(s0-old),other_removed=len(mf)-len(pool)-len(s0-old),images_by_route={name:len({q[i]['image_id'] for i in ids}) for name,ids in [('original',old),('risk',new),('union',union)]},raw_images_redecoded=False,gt_reads=0,vlm_calls=0,detector_calls=0,fit_calls=0)
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('archive',type=Path);a.add_argument('e4_package',type=Path);x=a.parse_args();print(json.dumps(run(x.archive,x.e4_package),indent=2))
