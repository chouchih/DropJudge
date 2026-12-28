"""Standard-library replay of published aggregate contrasts. No per-image files, external services or fitting."""
import csv,hashlib,json,math
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
root=D.parent
def need(x,msg):
 if not x:raise ValueError(msg)
def rows(name):
 with (root/'04_Data'/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def eq(a,b):return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)
def quant(x,p):
 k=(len(x)-1)*p;i=int(k)
 return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(k-i)
for line in (root/'SHA256SUMS').read_text().splitlines():
 h,n=line.split('  ',1)
 need(hashlib.sha256((root/n).read_bytes()).hexdigest()==h,'modified '+n)
print('Release checksums OK')
mat=rows('audit_contingencies')
for item in rows('audit_kappa'):
 t=[i for i in mat if i['item']==item['item']]
 x,y=Counter(),Counter()
 for i in t:
  x[i['response_A']]+=int(i['count']);y[i['response_B']]+=int(i['count'])
 n=sum(x.values());a=sum(int(i['count']) for i in t if i['response_A']==i['response_B']);e=sum(x[k]*y[k] for k in x)
 need(n==119 and a==int(item['equal']) and eq(100*a/n,item['agreement_pct']) and eq((a*n-e)/(n*n-e),item['cohen_kappa']),'agreement')
print('Four agreement statistics OK')
tab=rows('overview');groups=rows('by_group');loo=rows('leave_one_out')
def key(t):return (t['dataset'],t['comparator'],t['state'])
paired=[t for t in rows('paired') if t['scope']=='frozen']
need(len(paired)==24 and len(tab)==10 and len(loo)==396,'table size')
for x in paired:
 ds,m,s=key(x)
 t=sorted([r for r in groups if key(r)==key(x)],key=lambda r:r['group'])
 n=len(t);need(n==len(set(i['group'] for i in t))==(20 if ds=='UAVDT' else 13),'group roster')
 for field in ['denominator','risk_pass','comparator_pass','risk_only_pass','comparator_only_pass','delta_n']:
  need(sum(int(r[field]) for r in t)==int(x[field]),field)
 for route,column in [('M1_RISK_SV','risk_pass'),(m,'comparator_pass')]:
  z,=[v for v in tab if v['dataset']==ds and v['policy']==route]
  need(z[s+'_PASS']==x[column] and z[s+'_denominator']==x['denominator'] and eq(z[s+'_pass_pct'],100*int(x[column])/int(x['denominator'])),'overview')
 nums=[int(r['delta_n']) for r in t];dens=[int(r['denominator']) for r in t]
 need(eq(100*sum(nums)/sum(dens),x['delta_pp']),'rate difference')
 ix=(D/(ds+'_draws.bin')).read_bytes()
 need(len(ix)==2000*n and max(ix)<n,'draws')
 values=[]
 for j in range(0,len(ix),n):
  draw=ix[j:j+n];den=sum(dens[k] for k in draw)
  if den:values.append(100*sum(nums[k] for k in draw)/den)
 values.sort()
 need(len(values)==int(x['valid_draws']) and eq(quant(values,.025),x['lo_pp']) and eq(quant(values,.975),x['hi_pp']),'interval')
 for j,r in enumerate(t):
  v,=[w for w in loo if key(w)==key(x) and w['omitted']==r['group']]
  dd=sum(dens)-dens[j];nn=sum(nums)-nums[j]
  need(dd==int(v['denominator']) and nn==int(v['delta_n']) and eq(v['delta_pp'],100*nn/dd),'leave one out')
 if m=='D1_SCORE_SV' and s!='unresolved':print(ds,s,'risk minus score',sum(nums),'regions, %.4f pp [%.4f, %.4f]'%(float(x['delta_pp']),quant(values,.025),quant(values,.975)))
print('Verified 24 frozen contrasts, 396 leave-one-group-out rows and 4 reviewer agreement measures.')
