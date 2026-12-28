#!/usr/bin/env python3
"""RRG-12B | offline recomputation from a locked response archive and frozen panels.
Python 3.10+, standard library. Outputs can only be written to a fresh directory.
"""
from pathlib import Path
import os,sys,zipfile,argparse,math,re
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'offline'),str(ROOT/'legacy')]
import common12 as c
import replay as v
from common12 import read,need,table,dump,load,unique,fsha,STATES,DS,U,E
I=ROOT/'inputs'
H=ROOT/'history'
ZIP=ROOT/'server/DropJudge_RRG12B_842_Results.zip'
SHA='93cf8668ac5a60a3810c93b4f25bac8fb61e1e848b0b85a32599d58f0815d74b'
S='D1_SCORE_SV'; R='M1_RISK_SV'; O='ORIGINAL'
ARMS=('D1','M1',O,S,R)
ACTIONS={'yes':'NONPASS','no':'PASS','unsure':'CONFIRM'}
def action(a):
    need(a in ACTIONS,'unresolved/malformed response is not a no')
    return ACTIONS[a]
def verify_inputs():
    roster=set()
    for line in (ROOT/'INPUT_SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);p=ROOT/n
        need(n not in roster and p.resolve()==p and p.is_relative_to(ROOT) and fsha(p)==h,'input integrity '+n)
        roster.add(n)
    need({p.relative_to(ROOT).as_posix() for d in (H,I,ROOT/'legacy',ROOT/'offline',ROOT/'server') for p in d.rglob('*')
          if p.is_file() and '__pycache__' not in p.parts}|{'ANALYSIS.json'}==roster,'input roster')
    need(fsha(H/'MANIFEST.sha256')=='2f7b8da603f99598c5abcd1a4d724787577999d3da9bebbe4e9b3d308bf9b431','history identity')
    c.verify(H);c.verify(I/'locked')
def raw_results(p):
    need(fsha(p)==SHA,'different or incomplete result ZIP')
    receipt=v.verify_zip(p)
    with zipfile.ZipFile(p) as z:
        need(v.strict(z.read('ONCE.json'))['approval_sha256']=='9081971205faa702e641c384219d2b25e552e4d5b2e72545ab6145e2ec193da5','different approved run')
        rows=v.rows(z.read('SV_ANSWERS.jsonl'))
    need(receipt['valid']==receipt['attempts']==len(rows)==842 and receipt['retries']==0,'cap')
    need(Counter(t['dataset'] for t in rows)=={U:519,E:323},'new responses per dataset')
    need(len(set(t['payload'] for t in rows))==842,'duplicate payload')
    return receipt,{d:unique(t for t in rows if t['dataset']==d) for d in DS}
def partition(selected,historical,fresh):
    a=set(selected);b=set(historical);t=set(fresh)
    need(len(a)==len(selected) and not b&t and a-b==t,'overlap, missing, or extraneous new answer')
    return a&b
def prepare(ds,lp,fresh):
    pool,order=lp;sel=unique(order);K=len(order);cfg=v.load(v.ROOT/'lock.json')[ds]
    need(cfg['K']==K and cfg['matched_sha256']==fsha(I/(ds+'_matched_SV.csv')),'matched history identity')
    hist=unique(read(H/(ds+'_historical_union.csv')))
    hits=partition(sel,hist,fresh)
    matched=read(I/(ds+'_matched_SV.csv'))
    need(len(hits)==cfg['matched'] and [hist[i] for i in sel if i in hits]==matched,'matched historical subset')
    need(len({t['payload'] for t in [*matched,*fresh.values()]})==K,'payload reuse')
    for t in v.read(ds,'controls','id overview local payload'):
        need(t['id'] in hits and all(hist[t['id']][k]==val for k,val in t.items()),'control overlap or mismatch')
    queue=[]
    for i,r in sel.items():
        t=hist[i] if i in hits else fresh[i]
        if i in fresh:need(t['rank']==int(r['rank']) and t['valid'] and t['dataset']==ds,'rank binding')
        queue.append(dict(dataset=ds,**r,origin='cache' if i in hits else 'new',source=t.get('source','RRG12B'),
                     answer=t['answer'],action=action(t['answer']),payload=t['payload'],
                     attempt_sha256=t['attempt'] if i in hits else t['attempt_sha256']))
    return pool,hist,unique(queue)
def replay_panel(ds,prepared):
    pool,hist,queue=prepared
    data=unique(read(H/(ds+'_panel.csv')),n=24000 if ds==U else 9600)
    need({i for i,z in data.items() if z['D1']==z['M1']=='PASS'}==set(pool),'D1/M1 pool differs')
    need(all(t['state'] in STATES and t['D1'] in c.ACTIONS and t['M1'] in c.ACTIONS and
             (t['D1']==t['M1'] or (t['D1'],t['M1'])==('PASS','CONFIRM')) for t in data.values()),'historical actions')
    need(set(Counter(t['image_id'] for t in data.values()).values())=={24},'frame count')
    o={i for i,t in data.items() if t['original_sel']=='1'}
    r={i for i,t in data.items() if t['risk_sel']=='1'};s=set(queue)
    need(o|r==set(hist) and o|r|s<=set(pool) and len(o)==len(r)==len(s),'route mismatch')
    need(len(o&r)==(441 if ds==U else 188),'original/risk overlap')
    coverage={O:o,S:s,R:r}
    budget=next(t for t in read(I/'budget.csv') if t['dataset']==ds)
    for k,x in dict(pool=len(pool),K=len(s),overlap_original=len(o&s),overlap_risk=len(r&s),overlap_both=len(s&o&r),
               frames=len({data[i]['image_id'] for i in s}),history_matched=len(s&set(hist)),missing_answers=len(s-set(hist))).items():
        need(x==int(budget[k]),'budget '+k)
    for i,t in data.items():
        for arm in (O,R):
            need(t[arm]==(action(hist[i]['answer']) if i in coverage[arm] else t['M1']),'archived policy replay '+i)
        t[S]=queue[i]['action'] if i in queue else t['M1']
        if i in queue:
            q=queue[i];q.update(state=t['state'],group=t['group'],also_original=int(i in o),also_risk=int(i in r))
            t.update(score_rank=q['rank'],score_origin=q['origin'],score_answer=q['answer'])
        else:t.update(score_rank='',score_origin='not_selected',score_answer='')
        if i in s&r:need(t[S]==t[R],'shared S-V answer')
    return data,coverage
def review(data):
    y=unique(read(I/'review119.csv'),n=119)
    need(sum(t['sample']=='target' for t in y.values())==79 and sum(t['source']=='third' for t in y.values())==8,'12A audit')
    need(all(t['reference']==data[i]['state'] and t['proposed'] in STATES for i,t in y.items()),'12A reference drift')
    return y
def draws(ds,ng):
    buf=(I/(ds+'_draws.bin')).read_bytes()
    need(len(buf)==2000*ng and max(buf)<ng,'cluster draws')
    return [tuple(Counter(buf[k:k+ng]).items()) for k in range(0,len(buf),ng)]
def quantile_sorted(x,p):
    a=(len(x)-1)*p;j=int(a);return x[j]+(x[min(j+1,len(x)-1)]-x[j])*(a-j)
def rate(a,b):return 100*a/b if b else 'NA'
def boot(num,den,ix):
    # Paired groups with replacement, ratio of sums, no division by empty strata.
    samples=[]
    for row in ix:
        d=sum(den[j]*n for j,n in row)
        if d:samples.append(100*sum(num[j]*n for j,n in row)/d)
    samples.sort()
    return dict(lo_pp=quantile_sorted(samples,.025) if samples else 'NA',hi_pp=quantile_sorted(samples,.975) if samples else 'NA',
                valid_draws=len(samples),zero_denom=len(ix)-len(samples))
def same_interval(a,b):return math.isclose(float(a),float(b),abs_tol=1e-9)
def cc(items):return sum(items)
def summarize(ds,scope,data,coverage,labels,out):
    groups=sorted({r['group'] for r in data.values()});ng=len(groups);need(ng==(20 if ds==U else 13),'groups')
    ix=draws(ds,ng);K=len(coverage[S])
    for st in STATES:
        a=[t for t in data.values() if labels[t['id']]==st];n=len(a)
        by=defaultdict(list)
        for t in a:by[t['group']].append(t)
        den=[len(by[g]) for g in groups]
        def cnt(fn):return [sum(fn(t) for t in by[g]) for g in groups]
        base=cnt(lambda t:t['M1']=='PASS')
        passes={m:cnt(lambda t:t[m]=='PASS') for m in ARMS}
        selected={m:cnt(lambda t:t['id'] in coverage[m]) for m in coverage}
        info=dict(dataset=ds,scope=scope,state=st)
        for m in ARMS:
            checks=Counter(t[m] for t in a)
            p=cc(passes[m]);sel=cc(selected[m]) if m in coverage else 0
            w=cc(base)-p if m in coverage else 0
            need(0<=w<=sel and sum(checks.values())==n and set(checks)<=set(c.ACTIONS),'flow')
            out['metrics'].append(dict(**info,policy=m,review_budget=K if m in coverage else 0,denominator=n,
               PASS=p,NONPASS=checks['NONPASS'],CONFIRM=checks['CONFIRM'],pass_pct=rate(p,n),
               m1_pool=cc(base),selected=sel,withdrawn_after_M1=w,withdrawal_pct_selected=rate(w,sel)))
        if scope=='frozen':
            cov=next(t for t in read(I/'coverage_bounds.csv') if t['dataset']==ds and t['state']==st)
            need(int(cov['score_final_PASS_min'])<=cc(passes[S])<=int(cov['score_final_PASS_max']) and
                 int(cov['risk_final_PASS'])==cc(passes[R]),'pre-existing bound')
            need([cc(selected[m]) for m in (O,S,R)]==[int(cov[k]) for k in ('original_selected','score_selected','risk_selected')],'coverage drift')
            diff=[x-y for x,y in zip(selected[R],selected[S])]
            ci=boot(diff,base,ix)
            old=next(t for t in read(I/'coverage_sensitivity.csv') if t['dataset']==ds and t['state']==st)
            need(same_interval(ci['lo_pp'],old['lower_pp']) and same_interval(ci['hi_pp'],old['upper_pp']) and
                 ci['valid_draws']==int(old['valid_draws']),'historical bootstrap stream')
            out['selection'].append(dict(**info,m1_pool=cc(base),original=cc(selected[O]),score=cc(selected[S]),
                risk=cc(selected[R]),risk_minus_score_pp=rate(cc(diff),cc(base)),**ci))
        for m in (S,O,'M1','D1'):
            diff=[x-y for x,y in zip(passes[R],passes[m])]
            risk_only=cnt(lambda t:t[R]=='PASS' and t[m]!='PASS')
            other_only=cnt(lambda t:t[m]=='PASS' and t[R]!='PASS')
            need(diff==[x-y for x,y in zip(risk_only,other_only)],'discordance accounting')
            pair=dict(**info,comparator=m)
            out['paired'].append(dict(**pair,denominator=n,risk_pass=cc(passes[R]),comparator_pass=cc(passes[m]),
                risk_only_pass=cc(risk_only),comparator_only_pass=cc(other_only),delta_n=cc(diff),delta_pp=rate(cc(diff),n),
                **boot(diff,den,ix),groups_lower=sum(x<0 for x in diff),groups_tie=diff.count(0),groups_higher=sum(x>0 for x in diff)))
            if scope=='frozen':
                for j,g in enumerate(groups):
                    out['by_group'].append(dict(**pair,group=g,denominator=den[j],risk_pass=passes[R][j],comparator_pass=passes[m][j],
                         risk_only_pass=risk_only[j],comparator_only_pass=other_only[j],delta_n=diff[j],delta_pp=rate(diff[j],den[j])))
                    out['leave_one_out'].append(dict(**pair,omitted=g,denominator=n-den[j],risk_pass=cc(passes[R])-passes[R][j],
                         comparator_pass=cc(passes[m])-passes[m][j],delta_n=cc(diff)-diff[j],delta_pp=rate(cc(diff)-diff[j],n-den[j])))
            if m==S:
                for label,flags in [('shared',(1,1)),('risk_exclusive',(1,0)),('score_exclusive',(0,1)),('neither',(0,0))]:
                    z=[t for t in a if t['M1']=='PASS' and (t['id'] in coverage[R],t['id'] in coverage[S])==flags]
                    out['overlap'].append(dict(**info,route=label,pool_n=len(z),risk_withdrawn=sum(t[R]!='PASS' for t in z),
                       score_withdrawn=sum(t[S]!='PASS' for t in z)))
def crosscheck(out):
    lookup={(t['dataset'],t['scope'],t['state'],t['policy']):t for t in out['metrics']}
    for k in read(I/'five_policies.csv'):
        if k['policy']==S:continue
        for st in STATES:
            t=lookup[k['dataset'],'frozen',st,k['policy']]
            need((t['denominator'],t['PASS'])==(int(k[st+'_n']),int(k[st+'_pass'])),'prior baseline')
    for k in read(I/'check12A.csv'):
        t=lookup[E,k['scope'],k['state'],k['policy']]
        need((t['denominator'],t['PASS'],t['CONFIRM'])==(int(k['n']),int(k['PASS']),int(k['CONFIRM'])),'12A sensitivity')
    for t in out['answer_flow']:
        need(t['selected']==t['yes']+t['no']+t['unsure'],'answer flow')
    need(len(lookup)==60 and len(out['paired'])==48 and len(out['leave_one_out'])==396,'tables')
def run(output,result):
    verify_inputs()
    receipt,by_ds=raw_results(result)
    locks=c.locked(I/'locked')
    prepared={d:prepare(d,locks[d],by_ds[d]) for d in DS}
    # The complete score route and answers are joined before reference states enter.
    out=defaultdict(list);panels={};queues=[]
    for d in DS:
        data,cov=replay_panel(d,prepared[d]);panels[d]=data
        q=list(prepared[d][2].values());queues.extend(q)
        for origin in ('cache','new'):
            for st in STATES:
                cnt=Counter(t['answer'] for t in q if t['state']==st and t['origin']==origin)
                out['answer_flow'].append(dict(dataset=d,origin=origin,state=st,selected=sum(cnt.values()),**{k:cnt[k] for k in ACTIONS}))
        frozen={i:t['state'] for i,t in data.items()}
        summarize(d,'frozen',data,cov,frozen,out)
        if d==E:
            reviewed=review(data)
            for scope in ('target_only','target_and_supplement'):
                labels=dict(frozen)
                labels.update({i:t['proposed'] for i,t in reviewed.items() if scope=='target_and_supplement' or t['sample']=='target'})
                summarize(d,scope,data,cov,labels,out)
                for i,t in data.items():t[scope+'_state']=labels[i]
    need(Counter(t['origin'] for t in queues)=={'cache':2347,'new':842},'not complete')
    need(len({t['payload'] for t in queues})==3189,'repeated payload across two score lists')
    crosscheck(out)
    c.new(output);pub=c.new(output/'summary');private=c.new(output/'private')
    for d,data in panels.items():
        table(private/(d+'_actions.csv'),data.values())
        table(private/(d+'_discordant.csv'),(t for t in data.values() if (t[R]=='PASS')!=(t[S]=='PASS')))
    table(private/'joined_3189.csv',queues)
    # Keep reviewer linkage in the private subfolder. No free text or reviewer identities.
    evidence=[]
    for i,t in panels[E].items():
        if t['state']=='positive' and (t[R]=='PASS')!=(t[S]=='PASS'):
            y=reviewed.get(i,{})
            evidence.append(dict(id=i,group=t['group'],score_action=t[S],risk_action=t[R],original=t[O],
                in_risk_route=t['risk_sel'],score_origin=t['score_origin'],score_answer=t['score_answer'],
                reference=t['state'],review_X=y.get('X','NA'),review_Y=y.get('Y','NA'),reviewed_state=y.get('proposed','not_reviewed')))
    if evidence:table(private/'EVD4UAV_positive_discordance_review.csv',evidence)
    for ds in DS:
        for m in ARMS:
            cell={t['state']:t for t in out['metrics'] if t['policy']==m and t['dataset']==ds and t['scope']=='frozen'}
            a=dict(dataset=ds,policy=m,review_budget=cell['positive']['review_budget'])
            for st in STATES:
                for k in ('PASS','denominator','pass_pct'):a[st+'_'+k]=cell[st][k]
            a['confirm_all']=sum(t['CONFIRM'] for t in cell.values())
            out['overview'].append(a)
    for name,records in out.items():table(pub/(name+'.csv'),records)
    audit=dict(status='RRG12B_OFFLINE_REPLAY_COMPLETE',scope='retrospective vehicle-region analysis, fixed decisions',
               zip_sha256=SHA,rank_sha256=fsha(I/'locked/LOCK.json'),answer_lock=receipt,regions=33600,policy_count=5,
               historical_matches=2347,new_locked_responses=842,total_score_answers=3189,missing=0,model_calls_during_replay=0,
               statistical_unit='20 sequences / 13 analysis components',primary_reference='frozen',posthoc_local_checks=[79,119])
    dump(pub/'AUDIT.json',audit)
    c.manifest(output)
    print('RRG12B_OFFLINE_REPLAY_COMPLETE. 33600 regions. 3189 answers. No inference.')
    for t in out['paired']:
        if t['scope']=='frozen' and t['state']!='unresolved' and t['comparator']==S:
            print(t['dataset'],t['state'],'risk',t['risk_pass'],'score',t['comparator_pass'],'delta pp %.4f [%.4f, %.4f]'%(t['delta_pp'],t['lo_pp'],t['hi_pp']))
def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'rerun')
    ap.add_argument('--results-zip',type=Path,default=ZIP,help='Identical released ZIP and adjacent .sha256 only')
    ap.add_argument('--compare',action='store_true',help='Compare regenerated output byte hashes with the delivered results')
    args=ap.parse_args()
    need(not args.out.exists(),'choose a NEW output folder, e.g. --out replay_02')
    run(args.out,args.results_zip)
    if args.compare:
        c.verify(ROOT/'results')
        need((ROOT/'results/MANIFEST.sha256').read_bytes()==(args.out/'MANIFEST.sha256').read_bytes(),'different outputs')
        print('Byte-for-byte agreement with all released result tables.')
if __name__=='__main__':main()
