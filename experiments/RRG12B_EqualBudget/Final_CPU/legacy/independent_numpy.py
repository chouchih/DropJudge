"""Optional second implementation using the original partial decisions and independent NumPy resampling."""
from pathlib import Path as P
import zipfile, csv, json,sys,random,numpy as np
def rows(n):
 with open(n,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
root=P(__file__).resolve().parents[1]
z=zipfile.ZipFile(root/'server/DropJudge_RRG12B_842_Results.zip')
resp=[json.loads(i) for i in z.read('RESPONSES.jsonl').splitlines()]
jobs=[json.loads(i) for i in (root/'offline/jobs.jsonl').read_bytes().splitlines()]
key={(j['dataset'],j['id']):json.loads(json.loads(t['response_text'])['choices'][0]['message']['content'])['answer'] for j,t in zip(jobs,resp,strict=True)}
base=root/'inputs';s='D1_SCORE_SV';r='M1_RISK_SV'
def check():
 contrasts=rows(root/'results/summary/paired.csv')
 for d in ['UAVDT','EVD4UAV']:
    a=rows(base/(d+'_actions_partial.csv'))
    for p in a:
        if p[s]=='MISSING':p[s]={'yes':'NONPASS','no':'PASS','unsure':'CONFIRM'}[key[d,p['id']]]
    gs=sorted(set(p['group'] for p in a));G=len(gs);rng=random.Random(0)
    draws=np.random.default_rng(0).integers(0,G,(2000,G)) if d=='UAVDT' else np.array([[rng.randrange(G) for i in range(G)] for _ in range(2000)])
    for c in [t for t in contrasts if t['dataset']==d]:
        q=c['comparator'];scope=c['scope'];state=c['state']
        change={p['id']:p['proposed'] for p in rows(root/'inputs/review119.csv') if scope=='target_and_supplement' or scope=='target_only' and p['sample']=='target'}
        vs=[p for p in a if change.get(p['id'],p['state'])==state]
        m=np.array([[sum(int(p[r]=='PASS')-int(p[q]=='PASS') for p in vs if p['group']==g),sum(p['group']==g for p in vs)] for g in gs])
        totals=m[draws].sum(axis=1);x=totals[totals[:,1]>0]
        ci=np.quantile(100*x[:,0]/x[:,1],[.025,.975])
        assert m.sum(axis=0).tolist()==[int(c['delta_n']),int(c['denominator'])]
        np.testing.assert_allclose(ci,[float(c['lo_pp']),float(c['hi_pp'])],atol=1e-7)
        assert sum(p[q]=='PASS' for p in vs)==int(c['comparator_pass'])
        assert sum(p[r]=='PASS' for p in vs)==int(c['risk_pass'])
        assert sum(p[r]=='PASS' and p[q]!='PASS' for p in vs)==int(c['risk_only_pass'])
        assert sum(p[q]=='PASS' and p[r]!='PASS' for p in vs)==int(c['comparator_only_pass'])
 print('independent replay and NumPy interval matches',len(contrasts))
if __name__=='__main__':check()
