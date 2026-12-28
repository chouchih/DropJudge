"""Build layout C from the frozen RRG-12A/B aggregates."""
import csv
from pathlib import Path
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent
SRC=ROOT/'RRG12AB'/'04_Data'
TABLES=ROOT/'tables'
NAMES={3:'t2_policies',4:'t3_paired',5:'stage'}
D=('UAVDT','EVD4UAV')
STATE=('Positive','Negative','Unresolved')
M=('D1','M1','Original','Score','Risk')
vis=M[2:]
MAP=dict(zip(M,['D1','M1','ORIGINAL','D1_SCORE_SV','M1_RISK_SV']))
F=lambda x:format(int(x),',')
def csvfile(fn):
    with (SRC/fn).open(encoding='utf-8-sig') as f:return [r for r in csv.DictReader(f) if r['scope']=='frozen']
metrics=csvfile('metrics.csv')
paired=csvfile('paired.csv')
def one(rows,**kw):
    r=[q for q in rows if all(q[k]==v for k,v in kw.items())]
    assert len(r)==1,kw
    return r[0]
def met(d,m,s):return one(metrics,dataset=d,state=s.lower(),policy=MAP[m])
def pa(d,m,s):return one(paired,dataset=d,state=s.lower(),comparator=MAP[m])
def get(d,m,s,k='PASS'):return int(met(d,m,s)[k])
def fmtp(v):return ('%+.4f'%float(v)) if float(v)!=0 else '0.0000'
data3={};data4={};data5={};winners={}
for d in D:
    for m in M:
        passparts=[F(get(d,m,s))+' ('+format(float(met(d,m,s)['pass_pct']),'.2f')+')' for s in STATE]
        data3[d,m]=[m,F(get(d,m,'Positive','review_budget')),*passparts,F(sum(get(d,m,s,'CONFIRM') for s in STATE))]
        for s in STATE:
            assert abs(100*get(d,m,s)/get(d,m,s,'denominator')-float(met(d,m,s)['pass_pct']))<1e-10
    for s in STATE:
        for m in ('Original','Score'):
            z=pa(d,m,s)
            lost,gain=int(z['comparator_only_pass']),int(z['risk_only_pass'])
            assert gain-lost==int(z['delta_n'])==get(d,'Risk',s)-get(d,m,s)
            data4[d,m,s]=[m,s,F(lost),F(gain),format(int(z['delta_n']),'+d'),fmtp(z['delta_pp']),fmtp(z['lo_pp']),fmtp(z['hi_pp'])]
        data5[d,s]=[d,s,F(get(d,'D1',s)),F(get(d,'D1',s)-get(d,'M1',s)),*[F(get(d,m,s,'withdrawn_after_M1')) for m in vis],F(get(d,'Risk',s))]
        for m in vis:
            assert get(d,'M1',s)-get(d,m,s,'withdrawn_after_M1')==get(d,m,s)
        if s!='Unresolved':
            best=(min if s=='Positive' else max)(get(d,m,s) for m in vis)
            winners[d,s]=[m for m in vis if get(d,m,s)==best]
            assert len(winners[d,s])==1
assert [winners[d,s][0] for d in D for s in STATE[:2]]==['Risk','Original','Score','Risk']
@dataclass
class Row:
    cells:list
    kind:str='data'
    bold:tuple=()
    rule:bool=False
    group:tuple=()
    strong:tuple=()
@dataclass
class Table:
    n:int
    v:str
    cap:str
    note:str
    widths:list
    left:int
    rows:list
    key:str
provisional='EVD4UAV region labels are provisional because annotation completeness could not be verified.'
def table(v,n):
    rows=[]
    def add(x,**kw):rows.append(Row(list(x),**kw))
    def heading(x):add(x,kind='header')
    def section(d):add([d],kind='section')
    def groups(*args):add([s for k,s in args],kind='groups',group=tuple(k for k,s in args))
    def build(title,note,widths,left):
        return Table(n,v,title,note,widths,left,rows,('policies','paired','stages')[n-3])
    if n==3:
        title='Clearances by policy and reference state.'
        groups((1,''),(2,'No visual review'),(3,'Equal review budget'))
        heading(['Measure',*M])
        for d in D:
            section(d)
            for j,label in [(1,'Checks (K)'),(2,'Positive ↓'),(3,'Negative ↑'),(4,'Unresolved'),(5,'Confirm')]:
                add([label]+[data3[d,m][j] for m in M],strong=(4,5) if j in (2,3) else ())
        note='Risk denotes RG-SVR. Counts for each reference state are followed by within-state percentages. Confirm covers all states. Bold counts compare Score and Risk on resolved regions. '+provisional
        return build(title,note,[16,16,17,17,17,17],1)
    if n==4:
        title='Paired changes in clearances when Risk replaces another allocation at the same budget.'
        note='Lost and gained count passes unique to the comparator and Risk, respectively. Net = gained − lost. Changes and descriptive 95% paired group intervals are in percentage points. Fewer positive and more negative passes favor Risk.'
        heading(['State','Comparator','Lost','Gained','Net','Change [95% interval]'])
        for d in D:
            section(d)
            for s in STATE:
                for m in ('Original','Score'):
                    a=data4[d,m,s]
                    add([s if m=='Original' else '',m,*a[2:5],a[5]+' ['+a[6]+', '+a[7]+']'],bold=(4,) if s!='Unresolved' else (),rule=s!='Positive' and m=='Original')
        note+=' Bold marks net changes for resolved regions.'
        return build(title,note+' '+provisional,[17,17,8,10,9,39],2)
    title='Passes withdrawn at the referral gate and during visual review.'
    groups((2,''),(2,'Screening'),(3,'Visual withdrawals'),(1,'Final'))
    heading(['Source','State','D1 pass','Referred','Original','Score','Risk','Risk left'])
    for d in D:
        for s in STATE:
            a=data5[d,s][:]
            if s!='Positive':a[0]=''
            add(a,bold=(5,6) if s!='Unresolved' else (),rule=d==D[1] and s=='Positive')
    guide='Bold compares Score and Risk on resolved regions.'
    note='The three review policies draw from the same pool. Risk left equals D1 passes minus referrals and Risk withdrawals. '+guide+' '+provisional
    return build(title,note,[14,16,11,13,12,10,10,14],2)
alltabs={(v,n):table(v,n) for v in ("C",) for n in NAMES}
def texstr(s):
    return s.replace('−',r'$-$').replace('%',r'\%').replace('↓',r'$\downarrow$').replace('↑',r'$\uparrow$').replace('–','--')
def format_cell(t,r,j,c):
    if not c:return r'\strut'
    val=texstr(c)
    if r.kind=='header' and c=='K':val='$K$'
    if r.kind=='data' and t.n==4 and j>=4:
        if '[' in c:
            brief,lo,hi=c.replace('[','').replace(']','').replace(',','').split()
            val='$'+brief+r'\;['+lo+r',\ '+hi+']$'
        else:val='$'+c+'$'
    if j in r.strong:
        a,b=val.split(' ',1);val=r'\textbf{'+a+'} '+b
    if j in r.bold or r.kind=='header':
        if val.startswith('$') and j in r.bold:val=r'\textbf{'+c.replace('-',r'\textminus{}')+'}'
        else:val=r'\textbf{'+val+'}'
    return val
def latex(t):
    w=t.widths;assert sum(w)==100
    codes=['l' if j<t.left else 'r' for j in range(len(w))]
    pre=r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+''.join(codes)+r'@{}}\toprule'
    tail=r'\end{tabular*}'
    lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{'+texstr(t.cap)+r'}\label{tab:'+t.key+'}',r'\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.12}',pre]
    for i,row in enumerate(t.rows):
        if row.kind=='groups':
            parts=[];rules=[];pos=1
            for c,k in zip(row.cells,row.group):
                parts.append(r'\multicolumn{'+str(k)+r'}{c}{\textit{'+c+'}}')
                if c:rules.append(r'\cmidrule(lr){'+str(pos)+'-'+str(pos+k-1)+'}')
                pos+=k
            lines.append(' & '.join(parts)+r'\\'+''.join(rules));continue
        if row.kind=='section':
            if i>2:lines.append(r'\midrule')
            lines.append(r'\multicolumn{'+str(len(w))+r'}{'+'@{}l'+r'}{\textit{'+row.cells[0]+r'}}\\')
            continue
        if row.rule:
            if t.n==5:lines.append(r'\midrule')
            elif t.n==4 and t.v=='C':lines.append(r'\cmidrule(l){2-6}')
            else:lines.append(r'\specialrule{0.25pt}{1.4pt}{1.4pt}')
        lines.append(' & '.join(format_cell(t,row,j,c) for j,c in enumerate(row.cells))+r'\\'+(r'\midrule' if row.kind=='header' else ''))
    lines.extend([r'\bottomrule'+tail,r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+texstr(t.note)+r'\end{minipage}',r'\end{table}'])
    return '\n'.join(lines)+'\n'

def write_selected():
    TABLES.mkdir(parents=True,exist_ok=True)
    for (_,n),t in alltabs.items():
        (TABLES/(NAMES[n]+'.tex')).write_bytes(latex(t).replace('\n','\r\n' if n in (4,5) else '\n').encode('utf8'))
if __name__=='__main__':write_selected()
