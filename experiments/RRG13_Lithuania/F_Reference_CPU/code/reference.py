"""Build publisher proxy annotations after the panel has been locked. No predictions."""
from verify import *
from collections import defaultdict
from fractions import Fraction as F
import sys
BASE=Path(__file__).resolve().parents[1];I=BASE/'inputs'
IGNORE={'TINY_NONVEHICLE','SUBTYPE_CONFLICT','CENTER_ALTERNATIVES','TINY_BOX'}
# Integer scale 12*10**9 supports normalized decimal coordinates, half boxes, and 1/3 pixel grid.
S=12*10**9
def toint(v):
    a=F(v)*S;need(a.denominator==1,'precision');return int(a)
def box(a):
    x,y,w,h=[toint(a[k])*n for k,n in zip(['cx','cy','width','height'],[1280,720,1280,720])]
    need(w>0 and h>0 and w%2==h%2==0,'bad extent')
    return (x,y,w//2,h//2)
def relation(b,x,y,r):
    cx,cy,w,h=b;dx=abs(cx-x);dy=abs(cy-y)
    return dx*dx+dy*dy<=r*r, max(0,dx-w)**2+max(0,dy-h)**2<=r*r
def label(vehicles,flags,nonempty,c,r):
    x=(2*c+1)*1280*S//12;y=(2*r+1)*720*S//8;rad=288*S//5
    hit=[];touch=[];amb=[];tiny=[]
    for vid,opts in vehicles.items():
        tests=[relation(b,x,y,rad) for b in opts]
        if not any(u[1] for u in tests):continue
        touch.append(vid)
        if all(u[0] for u in tests):
            if any(min(b[2:])<2*S for b in opts):tiny.append(vid)
            else:hit.append(vid)
        elif any(u[0] for u in tests):amb.append(vid)
    state='UNRESOLVED'
    if hit:state='POSITIVE_CANDIDATE';why='CENTER_SUPPORTED'
    elif not nonempty:why='EMPTY_LABEL'
    elif amb:why='CENTER_DISAGREEMENT'
    elif tiny:why='TINY_ONLY'
    elif touch:why='BOX_CONTACT'
    elif set(flags)-IGNORE:why='COVERAGE_PENDING'
    else:state='NEGATIVE_CANDIDATE';why='PUBLISHER_NO_CONTACT'
    return dict(proxy=state,reason=why,strict_presence='PUBLISHED_CENTER' if hit else 'UNRESOLVED',hit_reps='|'.join(hit),contact_reps='|'.join(touch),unstable_reps='|'.join(amb),tiny_reps='|'.join(tiny),flags='|'.join(sorted(flags)))
def run(p,d):
    need(digest(p/'PANEL_LOCK.json')==digest(I/'PANEL_LOCK.json'),'panel identity')
    lock=json.loads((I/'PANEL_LOCK.json').read_text())
    for k,n in [('frames','FRAMES'),('queries','QUERIES')]:need(digest(p/(n+'.csv'))==lock[k],k)
    f=read(p/'FRAMES.csv');keys={a['image_id'] for a in f};g=read(p/'QUERIES.csv')
    orig={a['stem']:a for a in read(I/'frames.csv')};clean={a['stem']:a for a in read(I/'frames_clean.csv')}
    flags=defaultdict(set);boxes=defaultdict(lambda:defaultdict(list));raw=Counter()
    issues=[a for a in read(I/'pending.csv') if a['stem'] in keys]
    for a in issues:flags[a['stem']].add(a['reason'])
    for a in read(I/'source_lineage.csv'):
        s=a['stem']
        if s not in keys:continue
        raw[s]+=1;vid=a['vehicle_rep_line']
        need(bool(vid)==(a['orig_id'] in ('0','1','2')),'class mapping')
        if vid:boxes[s][vid].append(box(a))
    for a in f:
        s=a['image_id'];o=orig[s]
        need(a['file_sha256']==o['file_sha'] and a['rgb_sha256']==o['rgb_sha'] and a['group_hint']==o['candidate'],'image drift')
        need(raw[s]==int(o['n'])==int(clean[s]['raw']) and len(boxes[s])==int(clean[s]['vehicle_kept']),'box count')
        need((not raw[s])==('EMPTY_LABEL_UNVERIFIED' in flags[s]),'empty check')
    rr=[]
    for q in g:
        s=q['image_id'];a=label(boxes[s],flags[s],raw[s],int(q['col']),int(q['row']))
        rr.append(dict(id=q['id'],image_id=s,group_hint=s[:2],**a))
    need(len(rr)==len({a['id'] for a in rr})==10080,'query count')
    d.mkdir();dump(d/'reference.csv',rr);dump(d/'issues.csv',issues)
    dump(d/'unresolved.csv',[a for a in rr if a['proxy']=='UNRESOLVED'])
    totals=[]
    for k in [f'L{i}' for i in range(1,8)]+['ALL']:
        sel=[a for a in rr if k=='ALL' or a['group_hint']==k];seq={a['image_id'] for a in sel}
        counts=Counter(a['proxy'] for a in sel);reasons=Counter(a['reason'] for a in sel)
        totals.append(dict(group_hint=k,frames=len(seq),flagged=sum(bool(flags[s]) for s in seq),empty=sum(not raw[s] for s in seq),regions=len(sel),positive_candidate=counts['POSITIVE_CANDIDATE'],negative_candidate=counts['NEGATIVE_CANDIDATE'],unresolved=counts['UNRESOLVED'],empty_regions=reasons['EMPTY_LABEL'],contact=reasons['BOX_CONTACT'],coverage=reasons['COVERAGE_PENDING'],center_disagreement=reasons['CENTER_DISAGREEMENT'],tiny=reasons['TINY_ONLY']))
    dump(d/'groups.csv',totals);print(totals[-1])
    save(d/'REFERENCE_LOCK.json',dict(scope='PUBLISHER_PROXY_ONLY_NO_MODEL_OUTPUTS',panel=digest(I/'PANEL_LOCK.json'),code=digest(Path(__file__)),inputs={q.name:digest(q) for q in sorted(I.glob('*.csv'))},files={q.name:digest(q) for q in sorted(d.glob('*.csv'))}))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
