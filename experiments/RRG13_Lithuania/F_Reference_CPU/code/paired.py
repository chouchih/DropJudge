"""Owner side, after response lock only. No network or model calls."""
import numpy as np
from routes import *
END=['POSITIVE_CANDIDATE','NEGATIVE_CANDIDATE','UNRESOLVED']
def replay(lock,answers):
    sets={k:set(lock[v]) for k,v in [('Risk','new'),('Original','old'),('Score','score_order')]}
    u=set.union(*sets.values());need(set(answers)==u==set(lock['union']),'responses incomplete or unexpected')
    need(all(len(s)==lock['K'] and all(lock['M1'][i]=='PASS' for i in s) for s in sets.values()),'invalid route')
    out={}
    for i,b in lock['M1'].items():
        out[i]={'D1':lock['D1'][i],'M1':b,**{k:sv_action(b,answers.get(i),i in s) for k,s in sets.items()}}
    return out,sets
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
def main(folder,answers_csv,out):
    need(manifest(folder)==(folder/'MANIFEST.sha256').read_text(),'route manifest')
    lock=json.loads((folder/'ROUTE_LOCK.json').read_text())
    need(lock['queries']==json.loads((ROOT/'inputs/PANEL_LOCK.json').read_text())['queries'],'panel drift')
    rows=read(answers_csv);answers={r['id']:r['answer'] for r in rows}
    need(len(answers)==len(rows) and all(set(r)=={'id','answer'} and r['answer'] in {'yes','no','unsure','invalid'} for r in rows),'response roster')
    actions,sets=replay(lock,answers);out.mkdir()
    dump(out/'actions.csv',[dict(id=i,**actions[i]) for i in sorted(actions)])
    save(out/'action_lock.json',dict(routes=digest(folder/'ROUTE_LOCK.json'),responses=digest(answers_csv),actions=digest(out/'actions.csv')))
    p=ROOT/'results/reference.csv';need(digest(p)==json.loads((ROOT/'results/REFERENCE_LOCK.json').read_text())['files']['reference.csv'],'reference drift')
    ref=read(p);need(len(actions)==len(ref)==10080 and set(actions)=={a['id'] for a in ref},'roster')
    for name,t in zip(['by_group','paired','leave_one_out'],stats(ref,actions,sets)):dump(out/(name+'.csv'),t)
    (out/'MANIFEST.sha256').write_text(manifest(out))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
