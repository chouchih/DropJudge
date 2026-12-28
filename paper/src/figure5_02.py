"""Figure 5, approved proof 02. Uses this directory and inputs/.  No inference."""
from pathlib import Path
import csv, math, hashlib
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from PIL import Image
import pypdfium2 as pdf
ROOT=Path(__file__).resolve().parent
DATA=ROOT
def read(name):
    with (DATA/('inputs' if name in ['Table1_methods.csv','group_coverage.csv','Table5_selection_exploratory.csv'] else '')/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def get(rr,**kw):
    matches=[r for r in rr if all(r[k]==v for k,v in kw.items())]
    assert len(matches)==1
    return matches[0]
def total(rr,col):return sum(int(z[col]) for z in rr)
rows=read('reach.csv');checks=read('random_reach.csv')
traces=read('Table5_selection_exploratory.csv')
arms=read('Table1_methods.csv');seq=read('group_coverage.csv')
def random_reference(blocks):
    # Exact without-replacement distribution, convolved over disjoint strata.
    a=[1.]
    for n,e,k in blocks:
        b=[0.]*(min(e,k)+1)
        den=math.comb(n,k)
        for h in range(max(0,k+e-n),len(b)):
            b[h]=math.comb(e,h)*math.comb(n-e,k-h)/den
        result=[0.]*(len(a)+len(b)-1)
        for j,p in enumerate(a):
            for k,q in enumerate(b):result[j+k]+=p*q
        a=result
    assert abs(sum(a)-1)<1e-9
    Q=lambda p:next(i for i in range(len(a)) if sum(a[:i+1])>=p)
    return sum(i*v for i,v in enumerate(a)),Q(.025),Q(.975)
routes=['ORIGINAL','M1_RISK_SV']
bars=[];intervals=[]
for ds in ['UAVDT','EVD4UAV']:
    for route in routes:
        a=get(rows,dataset=ds,route=route)
        e,h,w,v,u,k=map(int,[a[z] for z in ('M1_positive','reached','withdrawn','reviewed_still_passed','not_selected','K')])
        selected=[z for z in traces if z['dataset']==ds and z['arm']==route]
        pos=next(z for z in selected if z['state'].lower().startswith('positive'))
        assert (e,h,w)==tuple(map(int,[pos['M1_pool'],pos['selected'],pos['withdrawn_by_visual']]))
        assert k==total(selected,'selected') and h==w+v and e==h+u
        assert e-w==int(pos['final_pass'])==int(get(arms,dataset=ds,arm=route)['positive_pass'])
        bars.append((ds,k,e,h,[w,v,u]))
for ref,route in [('pool',routes[0]),('within_sequence',routes[0]),('within_sequence',routes[1])]:
    row=get(checks,dataset='UAVDT',reference=ref,route=route)
    gate=get(arms,dataset='UAVDT',arm='M1')
    budget=int(get(rows,dataset='UAVDT',route=route)['K'])
    pooled=int(gate['PASS']),int(gate['positive_pass']),budget
    blocks=[pooled] if ref=='pool' else [tuple(int(z[k]) for k in ['pool_size','M1_remaining_positive','selected']) for z in seq if z['method']==('ORIGINAL' if route==routes[0] else 'M1_RISK')]
    assert tuple(map(sum,zip(*blocks)))==pooled
    mu,lo,hi=random_reference(blocks)
    assert abs(mu-float(row['expected']))<1e-9 and (lo,hi)==(int(row['low']),int(row['high']))
    intervals.append((mu,lo,hi))
from check_update import q,S
for j,ds in enumerate(['UAVDT','EVD4UAV']):
    p=lambda k:q(ds,S,'positive',k)
    k,e,h,w=map(p,['review_budget','m1_pool','selected','withdrawn_after_M1'])
    bars.insert(1+3*j,(ds,k,e,h,[w,h-w,e-h]))
print('Verified counts',bars,'and expected reach',intervals)
for key,f in [('AR','arial.ttf'),('AB','arialbd.ttf'),('TR','times.ttf'),('TB','timesbd.ttf')]:
    fm.registerFont(TTFont(key,'C:/Windows/Fonts/'+f,subfontIndex=0))
W,H=414,235
white='#FFFFFF'
styles=[
 ('01_Navy','AR','AB','#162539','#486077','#284966','#8EA6BA','#E5EBF0','#284966'),
 ('02_Oxide','TR','TB','#222226','#53535B','#40576B','#974F40','#E7E6E3','#824536'),
 ('03_Mono','AR','AB','#121212','#434343','#242424','#B9B9B9','#F2F2F2','#181818')]
def text(c,x,y,v,f,size,color,align='l',maxlen=None):
    v=str(v);length=fm.stringWidth(v,f,size)
    if maxlen:assert length<=maxlen,(v,length,maxlen)
    c.setFillColor(HexColor(color));c.setFont(f,size)
    {'m':c.drawCentredString,'l':c.drawString,'r':c.drawRightString}[align](x,y,v)
def line(c,x,y,u,v,color,lw=.5):
    c.setLineWidth(lw);c.setStrokeColor(HexColor(color));c.line(x,y,u,v)
def swatch(c,x,y,w,h,fill,hatch=False,frame=False):
    c.setFillColor(HexColor(fill));c.rect(x,y,w,h,fill=1,stroke=0)
    if hatch:
        c.saveState();p=c.beginPath();p.rect(x,y,w,h);c.clipPath(p,stroke=0)
        for z in range(-16,math.ceil(w)+2,3):line(c,x+z,y,x+z+h,y+h,'#6D6D6D',.44)
        c.restoreState()
    if frame:
        c.setStrokeColor(HexColor('#626262'));c.setLineWidth(.4);c.rect(x,y,w,h,stroke=1,fill=0)
def draw(c,x0,y0,idx):
    c.saveState();c.translate(x0,y0)
    name,reg,bold,ink,grey,first,second,last,accent=styles[idx]
    serif=idx==1;mono=idx==2;pal=[first,second,last]
    def tx(x,y,t,s=8.15,col=ink,b=False,al='l',maxw=None):
        text(c,x,H-y,t,bold if b else reg,s*(1.065 if serif else 1),col,al,maxw)
    def ln(x,y,u,v,col='#BEC6CC',lw=.48):line(c,x,H-y,u,H-v,col,lw)
    def head(y,letter,label):
        tx(2,y,letter,10.4,accent,True)
        tx(17,y,label,9.8,ink,True)
    head(10,'A','Outcomes of positive passes after M1')
    for j,(x,lab) in enumerate([(2,'Withdrawn by review'),(116,'Reviewed, still passed'),(242,'Not reviewed')]):
        swatch(c,x,H-26,9.6,6.5,pal[j],mono and j==1,mono or j==2)
        tx(x+13.5,25.7,lab,8.1,ink)
    tx(408,25.7,'Reached',8.05,grey,True,'r')
    ln(2,31,412,31,'#77848C',.55)
    for i,(ds,k,e,h,vals) in enumerate(bars):
        y=[41.5,57.5,73.5,98.5,114.5,130.5][i]
        if i%3==0:
            tx(2,y+3,ds,8.5,ink,True)
            tx(2,y+17.5,'K = '+format(k,','),7.85,grey)
        tx(56,y+2.9,['Original','Score','Risk'][i%3],8.25,ink,i%3==2)
        X=96;span=247;ht=12
        for j,num in enumerate(vals):
            width=span*num/e
            swatch(c,X,H-y-ht/2,width,ht,pal[j],mono and j==1)
            if j:ln(X,y-ht/2,X,y+ht/2,white,.65)
            if mono and j==1:
                z=fm.stringWidth(str(num),bold,8.12)+3
                swatch(c,X+width/2-z/2,H-y-4.4,z,8.8,'#F0F0F0')
            tx(X+width/2,y+2.78,num,8.12,white if j==0 or (j==1 and serif) else '#131C22',True,'m',width-1.5)
            X+=width
        assert abs(X-343)<1e-6
        if mono:swatch_outline(c,96,H-y-6,247,12)
        tx(380,y+2.9,h,8.65,ink,i%3==2,'r')
        tx(386,y+2.9,'/',8.2,grey,False,'m')
        tx(392,y+2.9,e,8.65,ink,i%3==2)
    ln(2,86,412,86,'#CCD0D3',.45)
    ln(2,142,412,142,'#78838B',.55)
    c.translate(0,-36)
    head(121,'B','UAVDT reach under random selection')
    tx(356,121,'Mean',8.05,grey,True,'r')
    tx(412,121,'95% range',8.05,grey,True,'r')
    X=lambda v:120+v*3.86
    for v in range(0,51,10):
        ln(X(v),128,X(v),183,'#D4D8DC',.43)
        ln(X(v),183,X(v),185,grey,.55)
        tx(X(v),194.8,v,7.85,grey,False,'m')
    ln(X(0),183,X(50),183,grey,.62)
    for i,(mu,lo,hi) in enumerate(intervals):
        y=136+18.5*i
        tx(2,y+2.8,['Pooled draw','Original sequence counts','Risk sequence counts'][i],8.1,ink,False,'l',114)
        ln(X(lo),y,X(hi),y,accent,1.25)
        for vv in [lo,hi]:ln(X(vv),y-3,X(vv),y+3,accent,.87)
        c.setStrokeColor(HexColor(accent));c.setLineWidth(1.15)
        c.setFillColor(HexColor(white if mono else accent))
        if serif:c.rect(X(mu)-2.7,H-y-2.7,5.4,5.4,fill=1,stroke=0)
        else:c.circle(X(mu),H-y,2.6 if mono else 2.9,stroke=int(mono),fill=1)
        tx(356,y+2.9,format(mu,'.2f'),8.35,ink,False,'r')
        tx(412,y+2.9,f'[{lo}, {hi}]',8.25,ink,False,'r')
    c.restoreState()
def swatch_outline(c,x,y,w,h):
    c.setStrokeColor(HexColor('#575757'));c.setLineWidth(.4);c.rect(x,y,w,h,fill=0,stroke=1)
def export(path,scale):
    d=pdf.PdfDocument(str(path));p=d[0]
    im=p.render(scale=scale).to_pil().convert('RGB')
    im.save(path.with_suffix('.png'),dpi=(scale*72,scale*72));p.close();d.close()

def save():
    path=ROOT/'figures'/'Figure5.pdf'
    c=canvas.Canvas(str(path),pagesize=(W,H),invariant=True);c.setTitle('DropJudge | Figure 5 | 02_Oxide')
    draw(c,0,0,1);c.save();export(path,8)
if __name__=='__main__':save()
