"""Read-only, post-lock, budget-matched coverage and archived answer accounting."""
from panels import *
import random,sys
REV='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
def valid_attempt(a,r,c):
    need(a['key'].endswith('|S-V') and a['key']==r['key'] and digest(a)==r['attempt_sha'] and digest(c)==a['contract_sha'],'attempt key or hash')
    need(r['http_status']==200 and r['finish_reason']=='stop' and r['parsed']['valid'],'incomplete response')
    envelope=json.loads(r['response_text']);answer=r['parsed']['answers']['answer']
    need(len(envelope['choices'])==1 and envelope['model']=='qwen3vl_8b' and envelope['choices'][0]['message']['content']==r['raw'] and json.loads(r['raw'])==dict(answer=answer) and answer in ('yes','no','unsure'),'raw not equal to parsed')
    need(len(a['image_shas'])==2 and all(len(x)==64 for x in a['image_shas']+[a['payload_sha']]),'view identity')
    return answer
def same(a,b):
    return all(a[k]==b[k] for k in ('key','payload_sha','image_shas'))
def ledger(z,p,n):
    c=json.loads(z.read(p+'RUN_CONTRACT.json'))
    a=unique(lines(z,p+'ATTEMPTS.jsonl'),'key',n)
    res=unique(lines(z,p+'RESULTS.jsonl'),'key',n)
    need(a.keys()==res.keys(),'ledger ID set')
    rows={}
    for k,x in a.items():
        if not k.endswith('|S-V'):continue
        ans=valid_attempt(x,res[k],c)
        rows[k[:-4]]=dict(id=k[:-4],answer=ans,overview=x['image_shas'][0],local=x['image_shas'][1],payload=x['payload_sha'],attempt=digest(x))
    return c,a,rows
def modern(z,p,n,cap):
    c,a,rows=ledger(z,p,n)
    need(c['revision']==REV and c['model']=='qwen3vl_8b' and c['vllm_version']=='0.12.0','revision')
    need(c['model_identity_sha256']==sha(z.read(p+'MODEL_IDENTITY.json')),'identity hash')
    pre=unique(lines(z,p+'PREPARED_REQUESTS.jsonl'),'key',cap)
    need({k for k,r in pre.items() if r['mode']=='NEW'}==set(a) and len(rows)==n,'modes')
    need(all(same(pre[k],r) for k,r in a.items()),'prediction request drift')
    return c,rows,pre
def cache(d,ds,rr,o,risk,v,render):
    with archive(d,'REF') as z:spec=z.read('reference/FROZEN_S_CONTRACT.json')
    cfg=json.loads(spec)
    need(cfg['revision']==REV and cfg['temperature']==0 and cfg['max_tokens']==1024 and cfg['model']=='qwen3vl_8b','SV specification')
    if ds==E:
        verify(render)
        checks=unique(read(render/'views.csv'),n=1592)
        with archive(d,'E5') as z:
            c,ans,pre=modern(z,'',1592,1592)
            old=unique(lines(z,'SV_ANSWERS.jsonl'),n=1592)
            for i,r in ans.items():
                need(r['answer']==old[i]['answer'] and all(r[k]==checks[i][k] for k in ('overview','local','payload')),'EVD CPU replay')
                r['source']='E5_RERENDER_MATCHED'
    else:
        with archive(d,'U0') as z,archive(d,'U9C') as cz,archive(d,'U9') as rz:
            b='DropJudge_UAVDT_Replication_1p0_20261214/'
            need(spec==z.read(b+'FROZEN_S_CONTRACT.json')==cz.read('frozen/FROZEN_S_CONTRACT.json'),'SV contract')
            for fname in ['code3/core.py','code3/runners.py','run_e2_train_reference.py']:
                need(z.read(b+'frozen_reference/'+fname)==cz.read('frozen/'+fname),'archived view builder drift')
            c,a,base=ledger(z,'run/VISUAL_',9600)
            for field,file in [('launch_sha','logs/ACTUAL_LAUNCH.json'),('task_sha','run/VISUAL_TASKS.jsonl'),('source_sha',b+'run_visual.py'),('route_lock_sha','run/ROUTE_LOCK.json')]:
                need(c[field]==sha(z.read(file)),field)
            tasks=unique(lines(z,'run/VISUAL_TASKS.jsonl'),'key',9600)
            need(set(a)==set(tasks) and len(base)==2400 and {t['id'] for t in tasks.values() if t['arm']=='S-V'}==set(base),'task list')
            launch=json.loads(z.read('logs/ACTUAL_LAUNCH.json'))
            c9,newans,pre=modern(rz,'run/',1858,2299)
            need(launch['model_revision']==REV and launch['served_model_name']=='qwen3vl_8b' and launch['vllm_version']=='0.12.0' and launch['actual_launch_command'][4:]==c9['actual_launch_command'][4:],'model or settings')
            need(cz.read('inference/original_visual_contract.json')==z.read('run/VISUAL_RUN_CONTRACT.json'),'old run')
            aa=unique(lines(z,'results/UAVDT_REPLICATION/C0_D1_PREDICTIONS.jsonl'),n=24000)
            frames=unique(lines(rz,'run/FRAME_AUDIT.jsonl'),'image_id',1000)
            for i,row in aa.items():
                f=frames[row['image_id']]
                need(row['image_id']==rr[i]['image_id'] and row['action']==rr[i]['D1'] and row['image_sha256']==f['file_sha256'] and row['image_rgb_sha256']==f['rgb_sha256'],'UAV image binding')
                need((row['cx'],row['cy'],row['radius'])==((row['col']+0.5)*1024/6,(row['row']+0.5)*540/4,43.2),'UAV query geometry')
                if i in v:need(score(row['score_d1'])==score(v[i]['score_d1']),'UAV primary precision')
            need(set(base)&set(v)==o and set(newans)==risk-o and {x[:-4] for x in pre}==risk,'route union cache')
            for i in o&risk:need(same(a[i+'|S-V'],pre[i+'|S-V']),'old-new overlapping images/payload')
            ans={i:base[i] for i in o};ans.update(newans)
            for i,r in ans.items():r['source']='U0_SV_U9_MATCHED' if i in o&risk else 'U0_SV_LEDGER' if i in o else 'U9_SV_LEDGER'
    need(set(ans)==o|risk,'cache union')
    for i,row in rr.items():
        for arm,route in [('ORIGINAL',o),('M1_RISK_SV',risk)]:
            expected={'yes':'NONPASS','no':'PASS','unsure':'CONFIRM'}[ans[i]['answer']] if i in route else row['M1']
            need(row[arm]==expected,'historical route replay '+i)
    return ans
def bounds(n,seen_withdrawn,missing):
    need(n>=seen_withdrawn+missing and min(seen_withdrawn,missing)>=0,'impossible bound')
    return n-seen_withdrawn-missing,n-seen_withdrawn
def boot(ds,groups,rr,score_ids,risk):
    # Exploratory contrast for selection coverage ONLY, not final passes.
    import numpy as np
    out=[];ng=len(groups);rng=random.Random(0)
    draws=(np.random.default_rng(0).integers(0,ng,(2000,ng)) if ds==U else np.array([[rng.randrange(ng) for j in groups] for _ in range(2000)]))
    for st in STATES:
        xy=[]
        for g in groups:
            keys={i for i,r in rr.items() if r['state']==st and r['group']==g and r['M1']=='PASS'}
            xy.append([len(keys&risk)-len(keys&score_ids),len(keys)])
        xy=np.asarray(xy);rep=xy[draws].sum(axis=1);ok=rep[:,1]>0
        vals=100*rep[ok,0]/rep[ok,1];lo,hi=np.quantile(vals,[.025,.975])
        out.append(dict(dataset=ds,state=st,pool=int(xy[:,1].sum()),risk_minus_score_selected=int(xy[:,0].sum()),selection_delta_pp=100*xy[:,0].sum()/xy[:,1].sum(),lower_pp=lo,upper_pp=hi,valid_draws=int(ok.sum()),missing_draws=int((~ok).sum()),estimand='DESCRIPTIVE_SELECTION_ONLY'))
    return out
def run(d,lock,render,out):
    locks=locked(lock);new(out);priv=new(out/'private');pub=new(out/'aggregate')
    reach=[];effects=[];summary=[];by=[];paired=[];stats=[];seen_counts=[]
    for ds in DS:
        v,order=locks[ds];p=unique(order)
        rr,o,risk=(evd(d,v)[:3] if ds==E else uav(d,v))
        a=cache(d,ds,rr,o,risk,v,render)
        sel=set(p);unseen=sel-set(a);groups=sorted({r['group'] for r in rr.values()})
        state={s:{i for i,r in rr.items() if r['state']==s} for s in STATES}
        post={s:t&set(v) for s,t in state.items()}
        ids=sel&set(a);withdrawn={i for i in ids if a[i]['answer']!='no'}
        know={i:('MISSING' if i in unseen else {'yes':'NONPASS','no':'PASS','unsure':'CONFIRM'}[a[i]['answer']] if i in sel else rr[i]['M1']) for i in rr}
        details=[dict(**r,group=rr[r['id']]['group'],state=rr[r['id']]['state'],also_original=int(r['id'] in o),also_risk=int(r['id'] in risk),answer=a.get(r['id'],{}).get('answer','MISSING'),status=know[r['id']]) for r in order]
        table(priv/(ds+'_selected_audit.csv'),details)
        table(priv/(ds+'_matched_SV.csv'),[a[r['id']] for r in order if r['id'] in ids])
        table(priv/(ds+'_pending_blind.csv'),[dict(rank=row['rank'],id=row['id']) for row in order if row['id'] in unseen])
        table(priv/(ds+'_actions_partial.csv'),[dict(**r,D1_SCORE_SV=know[i]) for i,r in sorted(rr.items())])
        summary.append(dict(dataset=ds,pool=len(v),K=len(p),frames=len({rr[i]['image_id'] for i in p}),groups=len({rr[i]['group'] for i in p}),overlap_original=len(sel&o),overlap_risk=len(sel&risk),overlap_both=len(sel&o&risk),history_matched=len(ids),missing_answers=len(unseen),new_calls=0,status='INCOMPLETE_NO_FINAL_METRICS'))
        for src,n in Counter(a[i]['source'] for i in ids).items():seen_counts.append(dict(dataset=ds,evidence=src,matched=n))
        paired+=boot(ds,groups,rr,sel,risk)
        for s in STATES:
            pool=post[s];k=len(pool);j=len(pool&sel);w=len(pool&withdrawn);m=len(pool&unseen)
            low,high=bounds(k,w,m)
            reach.append(dict(dataset=ds,state=s,post_gate=k,original_selected=len(pool&o),score_selected=j,risk_selected=len(pool&risk),score_matched=j-m,score_matched_withdrawn=w,score_missing=m,score_final_PASS_min=low,score_final_PASS_max=high,risk_final_PASS=sum(rr[i]['M1_RISK_SV']=='PASS' for i in pool),risk_and_score=len(pool&sel&risk),risk_only_vs_score=len((pool&risk)-sel),score_only_vs_risk=len((pool&sel)-risk)))
            for g in groups:
                L={i for i in pool if rr[i]['group']==g}
                by.append(dict(dataset=ds,group=g,state=s,post_gate=len(L),original=len(L&o),d1_score=len(L&sel),risk=len(L&risk),both_score_risk=len(L&sel&risk),matched_withdrawn=len(L&withdrawn),missing=len(L&unseen),loo_risk_minus_score_reached=len((pool-L)&risk)-len((pool-L)&sel)))
        for arm,t in [('D1',set()),('M1',set()),('ORIGINAL',o),('D1_SCORE_SV',sel),('M1_RISK_SV',risk)]:
            pending=arm=='D1_SCORE_SV' and bool(unseen)
            def passed(s):
                return 'NA' if pending else sum(rr[i][arm]=='PASS' for i in state[s])
            effects.append(dict(dataset=ds,policy=arm,K=len(t),cache_hits=len(t&set(a)),new_calls=0,positive_n=len(state['positive']),positive_reached=len(t&state['positive']),visual_withdrawn='NA' if pending else sum(a[i]['answer']!='no' for i in t&state['positive']),positive_pass=passed('positive'),negative_n=len(state['negative']),negative_pass=passed('negative'),unresolved_n=len(state['unresolved']),unresolved_pass=passed('unresolved'),confirm_total='NA' if pending else sum(r[arm]=='CONFIRM' for r in rr.values()),missing=len(t-set(a)),evidence='COVERAGE_ONLY' if pending else 'ARCHIVED'))
        print(ds,summary[-1],reach[-3:])
    for n,x in [('coverage_bounds',reach),('five_policies',effects),('budget',summary),('by_group',by),('coverage_sensitivity',paired),('cache_evidence',sorted(seen_counts,key=lambda q:q['evidence']))]:table(pub/(n+'.csv'),x)
    dump(pub/'STATUS.json',dict(lock=fsha(lock/'LOCK.json'),scope='NO_NEW_INFERENCE__NO_FINAL_D1_SCORE_EFFECT',new_calls=0,missing=sum(x['missing_answers'] for x in summary),selected=sum(x['K'] for x in summary),ledger_matches=sum(x['history_matched'] for x in summary),new_dataset_downloads=0))
    manifest(out)
if __name__=='__main__':
    os.umask(0o077);run([P(x) for x in sys.argv[4:]],P(sys.argv[1]),P(sys.argv[2]),P(sys.argv[3]))
