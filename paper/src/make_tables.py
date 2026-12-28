"""Assemble the six PeerJ LaTeX tables from recorded counts and typesetting templates."""
from pathlib import Path
import csv
from selected_tables import write_selected, met, M, STATE
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tables'
def get(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def fmt(n):return f'{int(n):,}'
def emit(name,lines):
    tmp=(ROOT/'table_styles'/(name+'.template')).read_text(encoding='utf8')
    assert tmp.count('%%BODY%%')==1
    data='\n'.join(' & '.join(row)+r'\\' for row in lines)
    (OUT/(name+'.tex')).write_bytes(tmp.replace('%%BODY%%',data).encode('utf8'))
def make():
    write_selected()
    flow=get('RRG12AB/04_Data/answer_flow.csv')
    groups=get('RRG12AB/04_Data/by_group.csv')
    lt=get('inputs/LT_five_methods.csv')
    regions=get('inputs/panels.csv')
    panels=[]
    for r in regions:
        ds=r['Source']
        counts=list(map(int,[r[k] for k in ('Pos','Neg','Unres')]))
        assert sum(counts)==int(r['Regions'])==24*int(r['Images'])
        if ds in ['UAVDT','EVD4UAV']:
            assert counts==[int(met(ds,'D1',s)['denominator'])for s in STATE]
            assert len({q['group']for q in groups if q['dataset']==ds})==int(r['Groups'])
        if ds=='Lithuania':assert counts==[int(q['n'])for q in lt if q['method']=='D1']
        panels.append([ds,r['Role']]+[fmt(r[k]) for k in ('Images','Regions','Groups','Pos','Neg','Unres')])
    emit('t1_panels',panels)
    budgets=[]
    for r in get('inputs/budget.csv'):
        ds=r['dataset'];k=int(r['K_per_arm'])
        assert all(sum(int(met(ds,m,s)['PASS'])for s in STATE)==int(r[c])for m,c in [('D1','D1_pass'),('M1','M1_pass')])
        assert all(k==int(met(ds,m,'positive')['review_budget']) for m in M[2:])
        cache=[sum(int(x['selected'])for x in flow if x['dataset']==ds and x['origin']==o) for o in ('cache','new')]
        assert sum(cache)==k
        budgets.append([ds]+[fmt(r[v]) for v in ('D1_pass','M1_pass','original_top','K_per_arm','both')]+list(map(fmt,cache)))
    emit('requests_main',budgets)
    t6=[]
    for s,lab in [('POSITIVE_CANDIDATE','Positive candidate'),('NEGATIVE_CANDIDATE','Negative candidate'),('UNRESOLVED','Unresolved')]:
        cur={v['method']:v for v in lt if v['proxy']==s}
        assert len(cur)==5 and len({v['n']for v in cur.values()})==1
        for v in cur.values():assert int(v['n'])==sum(int(v[x])for x in ['PASS','NONPASS','CONFIRM'])
        vals=[fmt(cur[m]['PASS'])for m in M]
        if s!='UNRESOLVED':vals[-2:]=[r'\textbf{'+v+'}'for v in vals[-2:]]
        t6.append([lab,fmt(cur['D1']['n']),*vals])
    emit('lt_external',t6)
if __name__=='__main__':make()
