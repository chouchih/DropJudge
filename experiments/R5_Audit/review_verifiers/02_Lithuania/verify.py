"""Recalculate frozen LT statistics from paired decisions. Python 3 + NumPy."""
from pathlib import Path
from collections import Counter
import csv
import numpy as np
root=Path(__file__).resolve().parent/'tables'
def read(n):
    with (root/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def check(ok,label):
    if not ok: raise ValueError(label)
END=['POSITIVE_CANDIDATE','NEGATIVE_CANDIDATE','UNRESOLVED']
def stats(ref,actions,sets):
    gs=sorted({v['group_hint'] for v in ref});table=[];loo=[];summary=[]
    masks=np.random.default_rng(0).multinomial(len(gs),[1/len(gs)]*len(gs),size=2000)
    for end in END:
        part=[]
        for g in gs:
            rows=[a for a in ref if a['group_hint']==g and a['proxy']==end]
            ids=[a['id'] for a in rows]
            def passes(i,k):return actions[i][k]=='PASS'
            wins=sum(passes(i,'Score') and not passes(i,'Risk') for i in ids)
            losses=sum(passes(i,'Risk') and not passes(i,'Score') for i in ids)
            line=dict(endpoint=end,group_hint=g,n=len(ids),score_only_pass=wins,risk_only_pass=losses,
                discordant_frames=len({a['image_id'] for a in rows if passes(a['id'],'Risk')!=passes(a['id'],'Score')}),
                **{k+'_pass':sum(passes(i,k) for i in ids) for k in ['D1','M1','Original','Score','Risk']},
                **{k+'_selected':len(v.intersection(ids)) for k,v in sets.items()})
            line['delta_pp']=100*(losses-wins)/len(ids) if ids else 'NA'
            part.append(line);table.append(line)
        a=np.array([[t['n'],t['risk_only_pass']-t['score_only_pass']] for t in part],dtype=np.int64)
        n,delta=map(int,a.sum(axis=0));b=masks@a;ok=b[:,0]>0
        ci=np.quantile(100*b[ok,1]/b[ok,0],[.025,.975],method='linear') if ok.any() else ['NA','NA']
        summary.append(dict(endpoint=end,n=n,Risk_minus_Score_pass_count=delta,delta_pp=100*delta/n if n else 'NA',lo=ci[0],hi=ci[1],valid_draws=int(ok.sum())))
        for g,(ng,dg) in zip(gs,a):
            loo.append(dict(endpoint=end,removed=g,n=n-ng,delta_count=delta-dg,delta_pp=100*(delta-dg)/(n-ng) if n>ng else 'NA',largest_positive_gain_group=int(end==END[0] and dg==min(a[:,1]) and dg<0)))
    return table,summary,loo
rows=read('regions_10080')
actions={r['id']:r for r in rows}
check(len(rows)==len(actions)==10080,'IDs')
check(Counter(r['group'] for r in rows)=={f'L{i}':1440 for i in range(1,8)},'groups')
sets={k:{r['id'] for r in rows if r[k+'_selected']=='1'} for k in ['Risk','Original','Score']}
check(all(len(s)==993 for s in sets.values()),'budgets')
check(set.union(*sets.values())=={r['id'] for r in rows if r['answer']!='not_selected'},'union')
check(Counter(r['answer'] for r in rows)==dict(yes=52,no=2086,not_selected=7942),'answers')
for r in rows:
    r['group_hint']=r['group']
    for k,s in sets.items():
        selected=r['id'] in s
        check(not selected or r['M1']=='PASS','eligibility')
        check(r[k]==('NONPASS' if selected and r['answer']=='yes' else r['M1']),'action')
for a in read('five_methods'):
    c=Counter(r[a['method']] for r in rows if r['proxy']==a['proxy'])
    check(sum(c.values())==int(a['n']) and all(c[k]==int(a[k]) for k in ['PASS','NONPASS','CONFIRM']),'five methods')
for name,calc in zip(['by_group','paired','leave_one_out'],stats(rows,actions,sets)):
    saved=read(name)
    check(len(saved)==len(calc),name)
    for a,b in zip(saved,calc):
        for k,v in b.items():
            check(abs(float(a[k])-v)<1e-10 if isinstance(v,(float,np.floating)) else a[k]==str(v),name+' '+k)
print('PASS | LT 10080 regions, 2138 responses, 5 methods, paired bootstrap and leave-one-group-out')
