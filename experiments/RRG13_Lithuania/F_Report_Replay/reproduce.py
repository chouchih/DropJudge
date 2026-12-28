"""Offline, post-lock evaluation. Python 3.11+, NumPy + Pillow. No network, training or inference."""
from pathlib import Path
from collections import Counter
import zipfile,sys,csv,json,hashlib,subprocess,tempfile,io
ROOT=Path(__file__).resolve().parent
I=ROOT/'03_evidence'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def verify(root,listing,partial=False):
    entries={n:h for h,n in (x.split('  ',1) for x in listing.splitlines())}
    for n,h in entries.items():
        if partial and not (root/n).is_file():continue
        require(sha((root/n).read_bytes())==h,n)
def expand(zpath,d):
    with zipfile.ZipFile(zpath) as z:
        require(len(z.namelist())==len(set(z.namelist())) and not z.testzip() and all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in z.namelist()),'archive')
        z.extractall(d)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def byid(rows):
    a={x['id']:x for x in rows};require(len(a)==len(rows),'duplicate id');return a
def js(p):return json.loads(p.read_bytes())
def invoke(*args):subprocess.run([sys.executable,'-B',*args],check=True,stdout=subprocess.DEVNULL)
def run(tmp,out):
    verify(ROOT,(ROOT/'INPUTS.sha256').read_text())
    e=tmp/'e';d=tmp/'d';r=tmp/'r';pkg=tmp/'pkg'
    for f,b in [('D1_route_subset.zip',d),('DropJudge_RRG13E_LT_Qwen_Results.zip',e),('DropJudge_RRG13E_LT_Qwen_Execution.zip',pkg),('DropJudge_RRG13E_LT_Qwen_Recovery_Logs_20261228.zip',tmp/'log')]:expand(I/f,b)
    verify(d,(d/'RESULT_SHA256SUMS').read_text(),True)
    verify(e,(e/'RESULT_SHA256SUMS').read_text())
    verify(pkg,(pkg/'MANIFEST.sha256').read_text())
    origin=js(e/'RECOVERY_ORIGIN.json');c=js(e/'CONTRACT.json');prior=origin['prior_contract']
    require(origin['prior_status']['attempts_rows']==origin['prior_status']['results_rows']==0,'prior cost')
    require({k for k in c.keys()|prior.keys() if c.get(k)!=prior.get(k)}=={'package'},'runtime delta')
    require(prior['package']==sha((pkg/'MANIFEST.sha256').read_bytes()),'prior package')
    require(c['package']==js(e/'STATUS.json')['package'],'recovery identity')
    require(sha(json.dumps(js(e/'RUNTIME.json')['model'],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())==c['identity'],'model')
    require(len({json.loads(a)['response_id'] for a in (e/'RESULTS.jsonl').read_text().splitlines()})==2138,'responses')
    require((e/'SERVER.log').read_text().count('POST /v1/chat/completions')==2138,'POST')
    invoke(pkg/'execute.py','verify','--out',e)
    for n in ['tasks.csv','ROUTE_LOCK.json']:require((pkg/'inputs'/n).read_bytes()==(d/'routes'/n).read_bytes(),'routes')
    expand(I/'DropJudge_LT_Reference_CPU.zip',r)
    invoke(r/'code/check_pack.py')
    invoke(r/'code/routes.py',d/'features.jsonl',r/'panel',tmp/'reroute')
    for n in ['tasks.csv','ROUTE_LOCK.json']:require((tmp/'reroute'/n).read_bytes()==(d/'routes'/n).read_bytes(),'reroute')
    out.mkdir();fo=out/'frozen'
    invoke(r/'code/paired.py',d/'routes',e/'answers.csv',fo)
    ar=byid(read(e/'actions.csv'));fr=byid(read(fo/'actions.csv'))
    for i,x in ar.items():require(all(x[k]==v for k,v in fr[i].items()),'five actions')
    refs=byid(read(r/'results/reference.csv'));qs=byid(read(r/'panel/QUERIES.csv'))
    tasks=byid(read(d/'routes/tasks.csv'));ans=byid(read(e/'answers.csv'))
    require(ar.keys()==refs.keys()==qs.keys()==fr.keys() and len(fr)==10080 and tasks.keys()==ans.keys(),'join')
    stages=['D1','M1','Original','Score','Risk'];states=['POSITIVE_CANDIDATE','NEGATIVE_CANDIDATE','UNRESOLVED']
    joined=[]
    for i,a in ar.items():
        q=qs[i];ref=refs[i];require(q['image_id']==ref['image_id']==a['image_id'],'frame')
        joined.append(dict(**a,group=ref['group_hint'],proxy=ref['proxy'],reason=ref['reason'],cx=q['cx'],cy=q['cy'],radius=q['radius'],answer=ans[i]['answer'] if i in ans else 'not_selected',**{k+'_selected':int(tasks[i][k]) if i in tasks else 0 for k in stages[2:]}))
    write(out/'regions_10080.csv',joined)
    write(out/'risk_score_disagreements.csv',[x for x in joined if x['Risk']!=x['Score']])
    write(out/'all_yes.csv',[x for x in joined if x['answer']=='yes'])
    write(out/'D1_to_M1.csv',[x for x in joined if x['M1']!=x['D1']])
    rows=[];flow=[]
    for s in states:
        part=[x for x in joined if x['proxy']==s]
        for k in stages:
            cs=Counter(x[k] for x in part)
            rows.append(dict(proxy=s,method=k,n=len(part),**{v:cs[v] for v in ['PASS','NONPASS','CONFIRM']},pass_pct=cs['PASS']*100/len(part)))
            if k in stages[2:]:
                sel=[x for x in part if x[k+'_selected']]
                flow.append(dict(method=k,proxy=s,eligible=sum(x['M1']=='PASS' for x in part),selected=len(sel),yes=sum(x['answer']=='yes' for x in sel),no=sum(x['answer']=='no' for x in sel),withdrawn=sum(x['M1']=='PASS' and x[k]!='PASS' for x in part)))
    write(out/'five_methods.csv',rows);write(out/'selection_flow.csv',flow)
    # Check aggregated count contrasts independently of the original paired.py.
    for b in read(fo/'paired.csv'):
        part=[x for x in joined if x['proxy']==b['endpoint']]
        diff=sum((x['Risk']=='PASS')-(x['Score']=='PASS') for x in part)
        require(len(part)==int(b['n']) and int(b['Risk_minus_Score_pass_count'])==diff,'paired')
    h=tmp/'history';expand(I/'DropJudge_RRG12B_Final_CPU.zip',h)
    hist=h/'DropJudge_RRG12B_Final_CPU/results'
    verify(hist,(hist/'MANIFEST.sha256').read_text())
    hist_m=read(hist/'summary/metrics.csv');hist_p=read(hist/'summary/paired.csv')
    cross=[]
    for ds in ['UAVDT','EVD4UAV']:
        old=read(hist/'private'/(ds+'_actions.csv'));byid(old)
        for s in ['positive','negative','unresolved']:
            part=[x for x in old if x['state']==s];pc=next(a for a in hist_p if a['dataset']==ds and a['scope']=='frozen' and a['state']==s and a['comparator']=='D1_SCORE_SV')
            counts={}
            for k,raw in zip(stages,['D1','M1','ORIGINAL','D1_SCORE_SV','M1_RISK_SV']):
                a=next(z for z in hist_m if z['dataset']==ds and z['scope']=='frozen' and z['state']==s and z['policy']==raw)
                counts[k]=sum(x[raw]=='PASS' for x in part)
                require(counts[k]==int(a['PASS']) and len(part)==int(a['denominator']),'history')
            cross.append(dict(dataset=ds,state=s,n=len(part),K=int(a['review_budget']),**counts,delta_n=counts['Risk']-counts['Score'],delta_pp=pc['delta_pp'],lo=pc['lo_pp'],hi=pc['hi_pp']))
    for a,s in zip(read(fo/'paired.csv'),['positive','negative','unresolved']):
        cross.append(dict(dataset='Lithuania',state=s,n=a['n'],K=993,**{v['method']:v['PASS'] for v in rows if v['proxy']==a['endpoint']},delta_n=a['Risk_minus_Score_pass_count'],delta_pp=a['delta_pp'],lo=a['lo'],hi=a['hi']))
    write(out/'three_panels.csv',cross)
    case=next(x for x in joined if x['proxy']==states[0] and x['D1']=='PASS')
    line=next(z for z in read(r/'inputs/source_lineage.csv') if z['stem']==case['image_id'] and z['src_line']==refs[case['id']]['hit_reps'])
    import math
    u,v=1280*float(line['cx']),720*float(line['cy'])
    write(out/'single_case.csv',[dict(**case,source_line=line['src_line'],class_id=line['orig_id'],box_center_x=u,box_center_y=v,center_distance_px=math.hypot(float(case['cx'])-u,float(case['cy'])-v))])
    # Post hoc, after the locked analysis. Neither thresholds nor the denominator change.
    sys.path.insert(0,str(r/'history'))
    from route_eval import risk,model_contract
    models=model_contract()
    fs=[json.loads(x) for x in (d/'features.jsonl').read_text().splitlines()]
    pool={x['id']:x for x in fs if ar[x['id']]['M1']=='PASS'}
    rs={i:sum(risk(m,x['m1_features'])/m['threshold'] for m in models)/5 for i,x in pool.items()}
    sr=sorted(pool,key=lambda i:(-pool[i]['score_d1'],i))
    rr=sorted(pool,key=lambda i:(-rs[i],i))
    require(set(rr[:993])=={i for i,t in tasks.items() if t['Risk']=='1'} and set(sr[:993])=={i for i,t in tasks.items() if t['Score']=='1'},'post hoc ranks')
    key=case['id']
    write(out/'posthoc_rank.csv',[dict(id=key,pool=len(pool),K=993,score=pool[key]['score_d1'],score_rank=sr.index(key)+1,score_at_K=pool[sr[992]]['score_d1'],risk_ratio=rs[key],risk_rank=rr.index(key)+1,risk_ratio_at_K=rs[rr[992]])])
    loc=[x for x in joined if x['group']=='L4' and x['id'].endswith('-r2c3')]
    write(out/'posthoc_L4_r2c3.csv',loc)
    write(out/'group_budget.csv',[dict(group=g,**{k:sum(x[k+'_selected'] for x in joined if x['group']==g) for k in stages[2:]},distinct=sum(x['answer']!='not_selected' for x in joined if x['group']==g)) for g in sorted({x['group'] for x in joined})])
    counts=Counter((a['proxy'],a['Risk'],a['Score']) for a in joined if a['Risk']!=a['Score'])
    write(out/'disagreement_summary.csv',[dict(proxy=k[0],Risk=k[1],Score=k[2],regions=v) for k,v in sorted(counts.items())])
    print('Verified 2,138 responses, 10,080 paired decisions, 33,600 historical rows. No inference.')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:run(Path(t),Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'recheck')
