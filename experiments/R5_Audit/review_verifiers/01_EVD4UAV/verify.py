"""Anonymous audit. Python 3.9+ standard library. No images, remote access, or model calls."""
from pathlib import Path
import csv,hashlib,math
from collections import Counter
p=Path(__file__).resolve().parent
def check(ok,item):
 if not ok:raise ValueError(item)
def load(name):
 with (p/'Follow_up'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def audit():
 rows=load('audit_linkage')
 check(len(rows)==len(set(r['audit_id'] for r in rows))==119 and len({r['image_code'] for r in rows})==96,'sample')
 counts=Counter(r['stratum'] for r in rows)
 strata=load('sampling_strata')
 check(sum(int(t['regions']) for t in strata)==9600 and counts=={t['stratum']:int(t['sample_n']) for t in strata},'roster')
 check(len({r['image_code'] for r in rows if r['stratum']=='no_task_frame'})==10,'frames')
 check(Counter(r['target_flags'] for r in rows)=={'A':32,'B':11,'C':22,'AB':5,'AC':9,'':40},'overlap')
 for r in rows:
  a=r['original_action']!=r['risk_action'];b=r['D1_action']=='PASS' and r['frozen_state']=='positive';c=r['D1_action']=='PASS' and r['frozen_state']=='negative' and r['risk_action']!='PASS'
  letters=''.join(k for k,v in zip('ABC',[a,b,c]) if v)
  st='target' if letters else 'no_task_frame' if r['task_frame']=='0' else 'unresolved' if r['frozen_state']=='unresolved' else 'both_pass_resolved' if r['risk_action']=='PASS' else 'other_agreement_resolved'
  check(letters==r['target_flags'] and st==r['stratum'],'sample rules')
  check(math.isclose(float(r['p_inclusion']),1 if letters else 10/next(int(t['regions']) for t in strata if t['stratum']==st)),'probability')
 fields=('center','vehicle','visible')
 for role,n in zip('XYJ',[119,119,8]):
  raw=load('votes_'+role);v={q['source_case']:q for q in raw}
  check(len(raw)==len(v)==n and set(v)=={r[role+'_id'] for r in rows if r[role+'_id']},role)
  for r in rows:
   q=v.get(r[role+'_id'],{})
   for f in fields:check(r[role+'_'+f]==q.get(f,'') and (not q or q[f] in ['yes','no','unsure']),role+f)
 joint=Counter()
 for r in rows:
  x,y,j=[tuple(r[k+'_'+f] for f in fields) for k in 'XYJ']
  check((x!=y)==bool(r['J_id']) and r['assessment']==('J' if x!=y else 'XY'),'adjudication')
  for k,l,m in zip(fields,x,y):joint[k,l,m]+=1
  joint['all_three','/'.join(x),'/'.join(y)]+=1
  state={('yes','yes','yes'):'positive',('no','no','yes'):'negative'}.get(j if x!=y else x,'unresolved')
  check(state==r['review_state'] and int(r['state_changed'])==int(state!=r['frozen_state']),'local state')
  key=r['frozen_state']=='positive' and r['score_action']!='PASS' and r['risk_action']=='PASS'
  check(str(int(key))==r['key3'],'key flag')
 check(joint=={(r['item'],r['response_A'],r['response_B']):int(r['count']) for r in load('audit_contingencies')},'previous cross-tabs')
 for row in load('audit_kappa'):
  l=Counter();m=Counter();agree=0
  for (k,x,y),v in joint.items():
   if k==row['item']:l[x]+=v;m[y]+=v;agree+=v*(x==y)
  z=sum(l[k]*m[k] for k in l)
  check(agree==int(row['equal']) and math.isclose((119*agree-z)/(119**2-z),float(row['cohen_kappa'])),'kappa')
 check(load('adjudication8')==[r for r in rows if r['assessment']=='J'] and sum(int(r['state_changed']) for r in rows)==21,'review')
 keys=sorted([r for r in rows if r['key3']=='1'],key=lambda x:x['component'])
 check(keys==load('key3') and [r['component'] for r in keys]==['C02','C11','C13'],'key3')
 check(all(r['review_state']=='positive' and r['score_action']=='NONPASS' and r['target_flags']=='B' and all(r[role+'_'+f]=='yes' for f in fields for role in 'XY') for r in keys),'three decisions')
 print('119 regions / 96 images. 111 unanimous triples, 8 third reviews, 21 changes. Three key cases verified.')
 other=load('other_9481_counts')
 check(sum(int(r['n']) for r in other)==9481,'complement')
 check(not any(r['risk_action']!=r['original_action'] or r['frozen_state']=='positive' and r['risk_action']=='PASS' for r in other),'target outside sample')
 metrics=load('previous_metrics');pairs=load('previous_by_group')
 check(len(metrics)==18 and len(pairs)==13,'scope')
 for scope,st in [('frozen','frozen_state'),('target_and_supplement','review_state')]:
  full=[(r,r[st],1) for r in rows]+[(r,r['frozen_state'],int(r['n'])) for r in other]
  for method,col in [('M1_RISK_SV','risk_action'),('D1_SCORE_SV','score_action'),('ORIGINAL','original_action')]:
   for state in ('positive','negative','unresolved'):
    counts=Counter()
    for r,s,n in full:
     if s==state:counts[r[col]]+=n
    ref,=[x for x in metrics if (x['scope'],x['policy'],x['state'])==(scope,method,state)]
    check(sum(counts.values())==int(ref['denominator']) and all(int(ref[v])==counts[v] for v in ['PASS','NONPASS','CONFIRM']),'metrics')
    if state=='positive':print(scope,method,counts['PASS'],'/',ref['denominator'])
  only=[r['component'] for r,s,n in full if s=='positive' and r['risk_action']=='PASS' and r['score_action']!='PASS' for _ in range(n)]
  check(sorted(only)==['C02','C11','C13'] and not any(s=='positive' and r['score_action']=='PASS' and r['risk_action']!='PASS' for r,s,n in full),'discordance by component')
  if scope!='frozen':continue
  check({x['group'] for x in pairs if x['scope']==scope}=={r['component'] for r,s,n in full},'components')
  for q in pairs:
   if q['scope']!=scope:continue
   tot=Counter()
   for r,s,n in full:
    if s!='positive' or r['component']!=q['group']:continue
    u=r['risk_action']=='PASS';v=r['score_action']=='PASS'
    for k,f in zip(['denominator','risk_pass','comparator_pass','risk_only_pass','comparator_only_pass'],[1,u,v,u and not v,v and not u]):tot[k]+=n*f
   check(all(int(q[k])==tot[k] for k in q if k not in ('scope','group')),'component '+q['group'])
 print('PASS | three policies, two reference versions, 13 components and previous reader tables reconciled.')
if __name__=='__main__':
 for line in (p/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);check(hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n)
 audit()
