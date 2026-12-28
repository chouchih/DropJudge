"""Research-side CPU evaluator, only for the frozen publisher reference.
No inference facility; no task lock or official GT. Run only after separate,
explicit authorization and after blinded predictions are complete.
Budget verification is a separate prerequisite; this script does not certify it.
"""
from pathlib import Path
import argparse,collections,json,random
from freeze_reference import read,unique,sha,write,P,N,U
ARMS=('D1','M1','ORIGINAL_M1_SV','M1_RISK_SV')
COMPARISONS=(('D1','M1_RISK_SV'),('D1','M1'),('D1','ORIGINAL_M1_SV'),('ORIGINAL_M1_SV','M1_RISK_SV'))
STATES=(P,N,U)
ACTIONS={'PASS','NONPASS','CONFIRM'}
def load_predictions(path,ids):
    p=unique(read(path),'region_id')
    if set(p)!=set(ids):raise ValueError('predictions must contain exactly the 9600 frozen keys (no omissions, replacements or duplicates)')
    for key,row in p.items():
        if any(row.get(a) not in ACTIONS for a in ARMS):raise ValueError('invalid or absent action: '+key)
    return p
def counts(data,preds,base,new):
    n=len(data)
    b=sum(preds[r['region_id']][base]=='PASS' for r in data)
    a=sum(preds[r['region_id']][new]=='PASS' for r in data)
    withdrawn=sum(preds[r['region_id']][base]=='PASS' and preds[r['region_id']][new]!='PASS' for r in data)
    introduced=sum(preds[r['region_id']][base]!='PASS' and preds[r['region_id']][new]=='PASS' for r in data)
    assert b-a==withdrawn-introduced
    return dict(n=n,baseline_pass=b,new_pass=a,pass_withdrawn=withdrawn,pass_introduced=introduced,
                baseline_confirm=sum(preds[r['region_id']][base]=='CONFIRM' for r in data),
                new_confirm=sum(preds[r['region_id']][new]=='CONFIRM' for r in data),
                baseline_nonpass=sum(preds[r['region_id']][base]=='NONPASS' for r in data),
                new_nonpass=sum(preds[r['region_id']][new]=='NONPASS' for r in data),
                baseline_pass_rate_pct=100*b/n if n else None,new_pass_rate_pct=100*a/n if n else None,
                delta_pp=100*(a-b)/n if n else None)
def percentile(x,p):
    if not x:return None
    x=sorted(x);i=(len(x)-1)*p;l=int(i);h=min(l+1,len(x)-1)
    return x[l]+(i-l)*(x[h]-x[l])
def boot(group_counts,draws=2000,seed=0):
    rng=random.Random(seed);k=len(group_counts);values=[]
    for _ in range(draws):
        sample=[group_counts[rng.randrange(k)] for _ in range(k)]
        n=sum(g['n'] for g in sample)
        if n:values.append(100*sum(g['new_pass']-g['baseline_pass'] for g in sample)/n)
    return dict(draws=draws,valid_draws=len(values),missing_draws=draws-len(values),
                lower_pp=percentile(values,.025),upper_pp=percentile(values,.975),interpretation='DESCRIPTIVE_DEPENDENCE_SENSITIVITY_NOT_INDEPENDENT_SITE_CI')
def evaluate(data,preds):
    groups=sorted({r['analysis_component'] for r in data})
    pooled=[];by=[];leave=[];intervals=[]
    for base,new in COMPARISONS:
        for st in (*STATES,'ALL'):
            rows=[r for r in data if st=='ALL' or r['reference_state']==st]
            meta=dict(baseline=base,new=new,reference_state=st)
            pooled.append({**meta,**counts(rows,preds,base,new)})
            c=[]
            for g in groups:
                gr=counts([r for r in rows if r['analysis_component']==g],preds,base,new)
                by.append({**meta,'analysis_component':g,**gr});c.append(gr)
                leave.append({**meta,'omitted_component':g,**counts([r for r in rows if r['analysis_component']!=g],preds,base,new)})
            intervals.append({**meta,**boot(c)})
    return pooled,by,leave,intervals
def main(root,pred,out):
    rules=json.loads((root/'RULES_FROZEN.json').read_text())
    f=root/'cleaned'/'CLEANED_REFERENCE_9600.csv'
    if sha(f)!=rules['cleaned_reference_sha256']:raise ValueError('frozen reference SHA mismatch')
    data=read(f);ids=unique(data,'region_id')
    if len(ids)!=9600 or any(r['use_scope']!='AI_ASSISTED_PUBLISHER_REFERENCE_ONLY' or r['formal_GT']!='NOT_ADJUDICATED' or r['reference_state'] not in STATES for r in data):raise ValueError('invalid reference scope/labels')
    p=load_predictions(pred,ids);pooled,by,leave,intervals=evaluate(data,p)
    out.mkdir(parents=True,exist_ok=False)
    for name,x in [('PAIR_COUNTS.csv',pooled),('BY_COMPONENT.csv',by),('LEAVE_ONE_COMPONENT.csv',leave),('BOOTSTRAP_DESCRIPTIVE.csv',intervals)]:write(out/name,x)
    (out/'SCOPE.json').write_text(json.dumps(dict(status='PUBLISHER_REFERENCE_DESCRIPTIVE_ONLY',inference_requested=False,
        formal_GT=False,confirmed_independent_groups=0,budget_verified=False,claims='No formal acceptance, safety, or confirmed cross-dataset generalization claim; budget ledger and separate approval required.',reference_sha256=sha(f),actions_sha256=sha(pred)),indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--actions',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=a.parse_args();main(a.root,a.actions,a.out)
