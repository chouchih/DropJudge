"""R10 selected figure regeneration. Python 3.12, Windows. Render from archived data; no inference."""
import os,sys,csv,json,hashlib,math,re,io
from pathlib import Path
from collections import defaultdict
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from PIL import Image, ImageOps
import pypdfium2 as pdf
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'cases'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
def table_path(n):
    if n in {'metrics','paired','by_group','audit_reference_transitions'}:
        return ROOT/'RRG12AB'/'04_Data'/(n+'.csv')
    if n=='earlier':return ROOT/'archive'/'UAVDT'/'METRICS.csv'
    if n in {'budget','group_coverage','Table1_methods'}:return ROOT/'inputs'/(n+'.csv')
    if n in {'Figure2_queries','native_scale'}:return DATA/(n+'.csv')
    return ROOT/(n+'.csv')
P=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
for a,s in zip(['T','TB','TI','C','CB','A','AB','G','GB'],['times','timesbd','timesi','calibri','calibrib','arial','arialbd','georgia','georgiab']):
    fm.registerFont(TTFont(a,str(P/(s+'.ttf'))))
def rows(name):
    with table_path(name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def one(d,**kw):
    m=[r for r in d if all(r[k]==v for k,v in kw.items())]; assert len(m)==1,kw;return m[0]
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def n(v):return f'{v:,}'
def sg(v):return f'{v:+d}'.replace('-','−') if v else '0'
def rnd(v,k=2):return ('{:+.'+str(k)+'f}').format(v).replace('-','−') if v else f'{v:.{k}f}'
def u(x):return str(x).replace('-','−')
def pct(v):return f'{v:.2f}'
def num(row,*ks):return [int(row[k]) for k in ks]
def extract(name):return json.loads((DATA/name).read_text(encoding='utf-8-sig'))
def fmw(s,face,size):return fm.stringWidth(str(s),face,size)
mat=rows('metrics');paired=rows('paired');bgs=rows('by_group')
ds=['UAVDT','EVD4UAV']; labels=['UAVDT','EVD4UAV candidates']
pol=['D1','M1','Original','Score','Risk']; ids=['D1','M1','ORIGINAL','D1_SCORE_SV','M1_RISK_SV']
states=['positive','negative','unresolved'];scopes=['frozen','target_and_supplement']
def mr(i,j,s=0,k=0):return one(mat,dataset=ds[i],policy=ids[j],state=states[s],scope=scopes[k])
def q(i,j,s=0,key='PASS',k=0):return int(mr(i,j,s,k)[key])
def pair(i,j,s=0):
    a=one(paired,dataset=ds[i],state=states[s],comparator=ids[j],scope='frozen')
    b=[r for r in bgs if r['dataset']==ds[i] and r['scope']=='frozen' and r['state']==states[s] and r['comparator']==ids[j]]
    assert len(b)==[20,13][i]
    for key in ['denominator','risk_pass','comparator_pass','delta_n']:assert sum(int(r[key]) for r in b)==int(a[key])
    assert int(a['delta_n'])==q(i,4,s)-q(i,j,s)
    p,l,h=[float(a[k]) for k in ['delta_pp','lo_pp','hi_pp']]
    assert abs((q(i,4,s)-q(i,j,s))*100/q(i,4,s,'denominator')-p)<1e-8 and l<=h and int(a['valid_draws'])==2000
    return p,l,h
for a in mat:
    assert sum(num(a,'PASS','NONPASS','CONFIRM'))==int(a['denominator'])
    assert abs(100*int(a['PASS'])/int(a['denominator'])-float(a['pass_pct']))<1e-8
for i in range(2):
    for j in [2,3,4]:
        assert sum(q(i,j,s,'selected') for s in range(3))==q(i,j,0,'review_budget')==[2299,890][i]
        for s in range(3):assert q(i,1,s)-q(i,j,s,'withdrawn_after_M1')==q(i,j,s)
INK='#152D3B'; BLUE='#355975'; RUST='#9C4936'; GRAY='#546976'; MID='#8396A3'; LITE='#D5DEE3'; WHITE='#FFFFFF'
LT='#EEF3F5';LT2='#F6EDE9';DARK='#213C53'; STEEL='#718798'; W=540
COL=[GRAY,GRAY,GRAY,BLUE,RUST]; methods=[2,4,3]
def headcolor(j):return COL[j]
def poly(x,y,w=1):return [(x,y),(x+w,y)]
notes={};issues=[]
class F:
    def __init__(self,no,v,h):
        self.no=str(no);self.v=v;self.h=h;self.w=W
        self.name='Figure'+self.no;self.path=OUT/(self.name+'.pdf')
        self.g=canvas.Canvas(str(self.path),pagesize=(W,h),invariant=True,pageCompression=1)
        self.g.setTitle(f'DropJudge   /   Figure {no}   /   {v}')
        self.g.setAuthor('DropJudge');self.font='T' if v in 'AD' else 'C'
        self.boxes=[]
    def t(self,x,y,s,z=10,c=INK,b=False,a='l',w=None,face=None,check=True):
        s=str(s)
        font=face or self.font+('B' if b else '')
        if self.font=='C' and not face:z*=1.025
        wid=fmw(s,font,z)
        if w and wid>w:z=z*w/wid;wid=w
        x0=x-(wid if a=='r' else wid/2 if a=='m' else 0)
        if x0<-.04 or x0+wid>W+.04 or y>self.h-.3 or y-z*.71<-.5 or z<8.45:issues.append((self.name,'bounds/font',s,round(x0,1),round(x0+wid,1),y,round(z,2)))
        if check:
            for l,r,top,bot,sg in self.boxes:
                if min(x0+wid,r)-max(x0,l)>.25 and min(y+z*.12,bot)-max(y-z*.68,top)>.35:issues.append((self.name,'overlap',s,sg))
            self.boxes.append((x0,x0+wid,y-z*.68,y+z*.12,s))
        self.g.setFont(font,z);self.g.setFillColor(HexColor(c));self.g.drawString(x0,self.h-y,s)
    def m(self,x,y,s,*args,**kw):self.t(x,y,s,*args,a='m',**kw)
    def r(self,x,y,s,*args,**kw):self.t(x,y,s,*args,a='r',**kw)
    def ln(self,x,y,X,Y,c=LITE,w=.55,dash=None):
        g=self.g;g.setLineWidth(w);g.setStrokeColor(HexColor(c));g.setDash(dash or []);g.line(x,self.h-y,X,self.h-Y);g.setDash([])
    def hr(self,y,x=2,X=538,c=LITE,w=.55):self.ln(x,y,X,y,c,w)
    def rect(self,x,y,w,h,c=LT,edge=None,lw=.6):
        if w==0 or h==0:return
        g=self.g
        if c:g.setFillColor(HexColor(c))
        if edge:g.setStrokeColor(HexColor(edge));g.setLineWidth(lw)
        g.rect(x,self.h-y-h,w,h,stroke=int(bool(edge)),fill=int(bool(c)))
    def dot(self,x,y,r,c=BLUE,fill=None,kind='o',lw=.9):
        if kind=='s':self.rect(x-r,y-r,r*2,r*2,fill or c,c,lw);return
        g=self.g;g.setLineWidth(lw);g.setStrokeColor(HexColor(c));g.setFillColor(HexColor(fill or c))
        if kind=='d':
            b=g.beginPath();b.moveTo(x,self.h-y+r*1.23);b.lineTo(x+r*1.23,self.h-y);b.lineTo(x,self.h-y-r*1.23);b.lineTo(x-r*1.23,self.h-y);b.close();g.drawPath(b,stroke=1,fill=1)
        else:g.circle(x,self.h-y,r,stroke=1,fill=1)
    def arrow(self,x,y,X,Y,c=BLUE,lw=.85):
        self.ln(x,y,X,Y,c,lw)
        a=math.atan2(Y-y,X-x)
        for da in [-.56,.56]:self.ln(X,Y,X-4*math.cos(a+da),Y-4*math.sin(a+da),c,lw)
    def panel(self,x,y,s,title,w=244):
        self.t(x,y,s,11.35,RUST,True,face='AB')
        self.t(x+16,y,title,12.1,INK,True,w=w-16)
    def axis(self,X,ticks,y1,y2,yt,grid=True):
        for v in ticks:
            if grid:self.ln(X(v),y1,X(v),y2,LITE,.4)
            self.m(X(v),yt,u(v),9.15,GRAY)
    def interval(self,X,y,tri,c,filled=True,shape='s',r=2.35):
        v,l,h=tri
        self.ln(X(l),y,X(h),y,c,.95)
        for j in [l,h]:self.ln(X(j),y-2.1,X(j),y+2.1,c,.75)
        self.dot(X(v),y,r,c,c if filled else WHITE,shape,.83)
    def save(self):
        self.g.save()
        render(self.path)
def render(path):
    doc=pdf.PdfDocument(str(path))
    page=doc[0]
    page.render(scale=8).to_pil().convert('RGB').save(path.with_suffix('.png'),dpi=(576,576))
    page.close()
    doc.close()

# Only the audited subset is relabelled. Other labels and decisions remain fixed.
trans=rows('audit_reference_transitions')
M=[[int(one(trans,before=r,after=c)['count']) for c in states] for r in states]
rt=list(map(sum,M));ct=list(map(sum,zip(*M)))
assert rt==[26,73,20] and ct==[21,78,20] and sum(ct)==119
unch=sum(M[j][j] for j in range(3))
assert unch==98 and sum(M[i][j] for i in range(3) for j in range(3) if i!=j and 2 in [i,j])==20
for j in range(3):assert q(1,4,j,'denominator',1)-q(1,4,j,'denominator')==ct[j]-rt[j]
den=[q(1,4,0,'denominator',i) for i in range(2)]
values=[[q(1,j,0,'PASS',k) for k in range(2)] for j in methods]
assert den==[960,955] and values==[[12,9],[9,6],[6,3]]
L=['Positive','Negative','Unresolved']
def fig7(v):
    h={'A':127,'B':146,'C':136,'D':143,'E':130}[v]
    f=F(7,v,h)
    f.panel(2,12,'A',['Reference audit','Labels before and after review','Label changes','EVD4UAV label transitions','Review of 119 regions']['ABCDE'.index(v)],245)
    f.panel(271,12,'B','Positive passes on EVD4UAV',266)
    f.hr(20,2,250,MID,.6);f.hr(20,271,538,MID,.6)
    if v in 'ABE':
        f.t(3,35,'Frozen',9.6,GRAY,True)
        if v=='A':
            f.r(249,12,'119 regions',9.1,GRAY)
        if v=='B': f.r(249,12,'n = 119',9.2,GRAY)
        for i in range(3):
            x=94+62*i;y=[54,74,94][i] if v!='B' else [58,85,112][i]
            f.m(x,35,L[i],9.6,INK,True)
            f.t(3,y+3,L[i],9.9,INK)
            for j in range(3):
                count=M[i][j];p=94+62*j
                col=BLUE if i==j else RUST if count else MID
                if v=='A':
                    if i==j:f.rect(p-26,y-8.6,52,17.3,LT)
                    if i!=j and count:f.ln(p-10,y+5.6,p+10,y+5.6,'#C48775',.68)
                    f.m(p,y+3.3,count,10.9,col,count!=0)
                if v=='B':
                    if count:f.dot(p-8,y,math.sqrt(count/67)*10.6,col,None,'o',0.05)
                    f.t(p+6,y+3.15,count,10.6,col,True)
                if v=='E':
                    f.ln(p-24,y,p+5,y,LITE,.74)
                    if count:f.rect(p-24,y-1.7,30*count/67,3.4,col)
                    f.r(p+23,y+3.2,count,10.3,col,bool(count))
            if v!='B' and i<2:f.hr(y+10,2,250,LITE,.4)
        f.hr(41,2,250)
        f.hr(h-19,2,250)
        f.t(2,h-5,'Columns show reviewed labels.' if v!='B' else 'Columns show reviewed labels. Area scales with count.',9.4,GRAY,w=248)
        if v!='B':f.r(249,h-5,'21 changed',9.5,RUST,True)
    elif v=='C':
        f.r(249,12,'21 of 119 regions',9.6,GRAY)
        f.t(2,35,'Frozen',9.7,GRAY,True);f.t(78,35,'Reviewed',9.7,GRAY,True);f.r(248,35,'Count',9.7,GRAY,True)
        for r,(i,j) in enumerate([(2,1),(1,2),(0,2),(0,1)]):
            a=M[i][j];y=48+17.3*r
            f.t(2,y+3.2,L[i],10.0);f.arrow(59,y,70,y,MID,.8);f.t(78,y+3.2,L[j],10.0)
            f.ln(145,y,223,y,LITE,.65);f.ln(145,y,145+a*7.8,y,RUST if r!=3 else BLUE,1.5)
            f.dot(145+a*7.8,y,2.45,RUST if r!=3 else BLUE);f.r(248,y+3.3,a,10.6,INK,True)
        f.hr(114,2,250);f.t(2,130,'Unchanged',9.7,GRAY,True);f.r(249,130,'21 positive · 67 negative · 10 unresolved',9.5,GRAY)
    else:
        # Nonzero flows are plotted in proportion to transition counts.
        order=[0,2,1];U=[0,0,0];V=[0,0,0]
        f.t(2,34,'Frozen',9.6,GRAY,True);f.r(249,34,'Reviewed',9.6,GRAY,True);f.m(126,34,'119 regions',9.45,GRAY)
        m=0.535;pos=41
        for ix,j in enumerate(order):
            U[j]=pos;pos+=m*rt[j]+5
        pos=41
        for ix,j in enumerate(order):
            V[j]=pos;pos+=m*ct[j]+5
        A=U[:];B=V[:]
        for i in order:
            for j in order:
                sz=M[i][j]*m
                if not sz:continue
                yy=f.h-A[i];zz=f.h-B[j]
                g=f.g;g.setFillColor(HexColor('#D7E2E9' if i==j else '#CB8A73'))
                path=g.beginPath();path.moveTo(74,yy);path.curveTo(117,yy,135,zz,177,zz);path.lineTo(177,zz-sz);path.curveTo(135,zz-sz,117,yy-sz,74,yy-sz);path.close();g.drawPath(path,fill=1,stroke=0)
                A[i]+=sz;B[j]+=sz
        for i in order:
            for x,tot,ps in [(70,rt,U),(177,ct,V)]:
                f.rect(x,ps[i],4,tot[i]*m,[BLUE,STEEL,RUST][i])
                if x==70:f.r(x-5,ps[i]+m*tot[i]/2+3,L[i]+'  '+str(tot[i]),9.65,INK,True,w=64)
                else:f.t(x+9,ps[i]+m*tot[i]/2+3,str(tot[i])+'  '+L[i],9.65,INK,True,w=64)
        f.hr(123,2,250);f.rect(3,131,10,5,'#CB8A73');f.t(18,137,'21 changes, 20 involving unresolved labels',9.4,RUST,True,w=161);f.rect(184,131,8,5,'#D7E2E9');f.t(195,137,'98 retained',9.3,BLUE,True)
    if v=='A':
        for j,(x,lab) in enumerate([(354,'Frozen'),(487,'Updated')]):f.m(x,35,lab+'  (n = '+str(den[j])+')',9.65,GRAY,True)
        for i,(a,b) in enumerate(values):
            y=46+(12-a)*6;Y=46+(12-b)*6;col=COL[methods[i]]
            f.t(271,y+3.3,pol[methods[i]],10.35,col,True)
            f.r(343,y+3,a,10.7,col,True);f.t(498,Y+3,b,10.7,col,True)
            f.ln(354,y,487,Y,col,1.04);f.dot(354,y,2.45,col,WHITE);f.dot(487,Y,2.45,col)
    elif v in 'BE':
        f.dot(275,32.4,2.5,BLUE,WHITE);f.t(282,35.5,'Frozen  (n = 960)',9.7,GRAY)
        f.dot(406,32.4,2.5,RUST,None,'s');f.t(413,35.5,'Updated  (n = 955)',9.7,GRAY)
        if v=='B':
            X=lambda a:337+a*15.3
            f.axis(X,[0,3,6,9,12],43,106,119)
            for i,(a,b) in enumerate(values):
                y=53+i*22
                f.t(271,y+3.3,pol[methods[i]],10.7,INK,True)
                f.ln(X(b),y,X(a),y,MID,1.05)
                f.dot(X(a),y,3,BLUE,WHITE);f.dot(X(b),y,2.7,RUST,None,'s')
                f.t(X(a)+7,y+3.25,a,10.35,BLUE,True);f.r(X(b)-7,y+3.25,b,10.35,RUST,True)
        else:
            for i,(a,b) in enumerate(values):
                y=51+i*23
                f.t(271,y+3,pol[methods[i]],10.3,INK,True)
                for j,nb in enumerate([a,b]):
                    Y=y-4.35+8.7*j
                    for k in range(nb):f.dot(330+14*k,Y,2.3,[BLUE,RUST][j],[WHITE,RUST][j],['o','s'][j],.9)
                    f.t(331+14*nb,Y+2.8,nb,9.85,[BLUE,RUST][j],True)
    elif v=='C':
        for j,lab in enumerate(['Frozen','Updated']):
            f.t(271,58+33*j,lab,10.4,INK,True);f.t(271,69+33*j,f'n = {den[j]}',9.25,GRAY)
        for m,x,shape in zip([3,4,2],[351,416,477],['o','s','d']):
            f.dot(x,32,2.45,COL[m],None,shape);f.t(x+7,35,pol[m],9.75,COL[m],True)
        X=lambda a:338+a*15.6
        for j in range(2):
            y=56+j*33
            f.ln(338,y-1,525.2,y-1,LITE,.8)
            for i,p in enumerate([2,1,0]):
                x=X(values[p][j])
                f.dot(x,y-1,2.65,COL[methods[p]],None,['o','s','d'][i])
                f.m(x,y+12.5,values[p][j],11.3,COL[methods[p]],True)
        # Same 0–12 scale in both reference rows.
        for y in [44,77]:
            f.hr(y-2,271,538)
        f.hr(108,335,538)
    elif v=='D':
        f.t(272,34,'Policy',9.65,GRAY,True)
        for x,lab,d in [(380,'Frozen',960),(484,'Updated',955)]:
            f.m(x,34,f'{lab} (n = {d})',9.5,GRAY,True)
        for i,(a,b) in enumerate(values):
            y=53+26*i;col=COL[methods[i]]
            f.t(272,y+3.5,pol[methods[i]],10.55,col,True)
            for j,k in enumerate([a,b]):
                x=337+104*j
                f.ln(x,y,x+63,y,LITE,.5)
                f.rect(x,y-2.55,k*5.25,5.1,WHITE if j==0 else col,col,.7)
                f.r(x+83,y+3.2,k,10.6,col,True)
            if i!=2:f.hr(y+13,272,537)
    f.hr(h-19,271,538)
    f.t(271,h-5,'Risk − Score',9.9,INK,True)
    f.r(537,h-5,'+3 positive passes under both references',9.85,RUST,True,w=202)
    f.save()

def fig3(v):
    # Each comparator and both states are preserved in every view.
    f=F(3,v,dict(A=214,B=185,C=205,D=231,E=196)[v])
    tit=['Positive clearance','Negative clearance']
    Ls=['Lower favors Risk','Higher favors Risk']
    mm=[(-5,1),(-3,1)]
    vals={(i,j,s):pair(i,j,s) for i in range(2) for j in range(4) for s in range(2)}
    if v in 'AD':
        for s,x in enumerate([77,309]):
            f.panel(x,13,'AB'[s],tit[s],220)
            f.t(x,29,Ls[s],9.65,[RUST,BLUE][s],True)
            f.r(x+222,29,'Difference (pp)',9.55,GRAY)
        f.t(2,13,'Risk versus',10.9,INK,True);f.t(2,29,'Comparator',9.5,GRAY)
        f.hr(36,c=MID)
        k=16 if v=='A' else 18
        for i,d in enumerate(labels):
            top=50+i*(k*4+17)
            f.t(2,top,d,10.2,INK,True)
            if i:f.hr(top-10.5)
            for s,x in enumerate([77,309]):
                a,b=mm[s];width=164 if v=='A' else 120
                X=lambda r:x+7+(r-a)*width/(b-a)
                for tick in range(a,b+1):
                    f.ln(X(tick),top+4,X(tick),top+4*k+2,MID if tick==0 else LITE,.75 if tick==0 else .4,[2,2] if tick==0 else None)
                    # Axis labels at bottom only.
                f.r(x+222,top,'Δ' if v=='A' else 'Δ  [95% interval]',9,GRAY,True,face='CB')
                for j in range(4):
                    y=top+(j+1)*k-4;col=[RUST,BLUE][s]
                    a0,l,h=vals[i,j,s]
                    if s==0:f.t(3,y+3.2,pol[j],10.3,INK,j==3)
                    f.interval(X,y,(a0,l,h),col,j>=2,'s' if v=='A' else 'o',2.4)
                    f.r(x+222,y+3.1,rnd(a0,3) if v=='A' else f'{rnd(a0)}  [{rnd(l)}, {rnd(h)}]',9.55 if v=='A' else 9.15,col if j==3 else INK,j==3,w=91)
        # Axes between groups share their scale. Repeat for the second group.
        for s,x in enumerate([77,309]):
            a,b=mm[s];width=164 if v=='A' else 120
            for tick in range(a,b+1):
                f.m(x+7+(tick-a)*width/(b-a),top+4*k+13,u(tick),9,GRAY)
    elif v=='B':
        for i,(x,label) in enumerate([(3,'UAVDT'),(109,'EVD4UAV candidates')]):
            f.dot(x+4,11,2.85,[BLUE,RUST][i],WHITE if i else BLUE,'o' if i==0 else 'd')
            f.t(x+13,14,label,10.3,INK,True)
        f.r(537,14,'Risk minus comparator (pp)  ·  95% intervals',9.9,GRAY)
        f.hr(22,c=MID)
        for s,x in enumerate([2,275]):
            f.panel(x,39,'AB'[s],tit[s],143);f.r(x+260,39,Ls[s],9.5,GRAY)
            a,b=mm[s];X=lambda t:x+59+193*(t-a)/(b-a)
            f.axis(X,list(range(a,b+1)),48,166,179)
            f.ln(X(0),48,X(0),166,MID,.82,[2,2])
            for j in range(4):
                y=61+j*30;f.t(x+1,y+3.3,pol[j],10.4,INK,j==3)
                for i in range(2):f.interval(X,y-4+i*8,vals[i,j,s],[BLUE,RUST][i],not i,'o' if not i else 'd',2.3)
                if j<3:f.hr(y+15,x,x+259)
    elif v=='C':
        for i,x in enumerate([2,276]):
            f.t(x,12,labels[i],12,INK,True);f.r(x+260,12,'Risk minus comparator (pp)',9.55,GRAY)
            f.hr(19,x,x+261,MID)
            for s in range(2):
                y=34+s*88
                f.t(x,y,'AB'[s]+str(i+1),10.6,RUST,True,face='AB');f.t(x+20,y,tit[s],11.3,INK,True);f.r(x+261,y,Ls[s],9.3,GRAY)
                a,b=mm[s] if not i else (-2.1,1)
                X=lambda t:x+56+(t-a)*157/(b-a)
                ticks=list(range(math.ceil(a),int(b)+1))
                f.axis(X,ticks,y+6,y+61,y+73)
                f.ln(X(0),y+6,X(0),y+61,MID,.7,[2,2])
                for j in range(4):
                    yy=y+13+j*14;f.t(x,yy+3,pol[j],9.8,INK,j==3)
                    f.interval(X,yy,vals[i,j,s],[RUST,BLUE][s],j>=2,'s',2.3)
                    f.r(x+261,yy+3,rnd(vals[i,j,s][0],3),9.55,INK,j==3)
            f.hr(113,x,x+261)
    else:
        f.t(2,12,'Risk minus comparator',11.7,INK,True);f.r(537,12,'Percentage points   /   95% paired intervals',9.9,GRAY)
        f.hr(20,c=MID)
        for s,x in enumerate([4,277]):
            f.panel(x,37,'AB'[s],tit[s],150);f.r(x+257,37,Ls[s],9.45,GRAY)
            a,b=mm[s];Y=lambda t:149-98*(t-a)/(b-a)
            for tick in range(a,b+1):
                f.r(x+14,Y(tick)+3,u(tick),9.25,GRAY)
                f.ln(x+20,Y(tick),x+257,Y(tick),LITE if tick else MID,.42 if tick else .78,[2,2] if not tick else None)
            for j in range(4):
                X=x+49+j*59
                f.m(X,165,pol[j],9.95,INK,j==3)
                for i in range(2):
                    p,l,h=vals[i,j,s];xx=X-6+12*i;c=[BLUE,RUST][i]
                    f.ln(xx,Y(l),xx,Y(h),c,.95)
                    for y in (Y(l),Y(h)):f.ln(xx-2.8,y,xx+2.8,y,c,.8)
                    f.dot(xx,Y(p),2.55,c,c if not i else WHITE,'o' if not i else 'd')
        f.hr(173)
        for i,x in enumerate([113,254]):
            f.dot(x,185,2.6,[BLUE,RUST][i],WHITE if i else BLUE,'d' if i else 'o');f.t(x+9,188,labels[i],10,INK,True)
    f.save()

def trade_data(i):
    out=[]
    for j in range(5):out.append((pol[j],q(i,0)-q(i,j),q(i,0,1)-q(i,j,1)))
    if not i:
        for name in ['U','S','U-wide']:
            row=one(rows('earlier'),method=name)
            out.append((name,*num(row,'positive_withdrawn_vs_D1','negative_lost_vs_D1')))
    return [(name,a,b,100*a/q(i,0),100*b/q(i,0,1,'denominator')) for name,a,b in out]
assert [x[1:3] for x in trade_data(0)][:5]==[(0,0),(21,68),(35,173),(37,226),(67,233)]
def fig4(v):
    f=F(4,v,dict(A=187,B=208,C=192,D=199,E=194)[v])
    if v in 'ACD':
        count=v=='D'
        for i,x in enumerate([2,276]):
            data=trade_data(i);mx=[4.6,1.10][i] if not count else [650,65][i];my=68 if not count else [75,12][i]
            f.panel(x,12,'AB'[i],labels[i],235)
            f.t(x,27,'Positive passes withdrawn'+(' (regions)' if count else ' (% of D1 errors)'),9.6,GRAY)
            X=lambda t:x+24+206*t/mx
            Y=lambda t:f.h-34-(f.h-72)*t/my
            if i==0:
                xg=423 if count else 100*423/14101; yg=31 if count else 100*31/122
                if v!='C':f.rect(X(0),Y(my),X(xg)-X(0),Y(yg)-Y(my),'#F1F5F6')
                f.ln(X(xg),Y(my),X(xg),Y(0),MID,.75,[3,2])
                f.ln(X(0),Y(yg),X(mx),Y(yg),MID,.75,[3,2])
            for t in (([0,20,40,60] if not i else [0,3,6,9,12]) if count else [0,20,40,60]):
                f.hr(Y(t),X(0),X(mx),LITE,.47);f.r(X(0)-6,Y(t)+3,t,9.5,GRAY)
            for t in (([0,150,300,450,600] if not i else [0,15,30,45,60]) if count else ([0,1,2,3,4] if not i else [0,.25,.5,.75,1])):
                f.m(X(t),Y(0)+13,t,9.4,GRAY)
            f.m(x+131,f.h-4,'Negative clearances lost (regions)' if count else 'Negative clearance lost (pp)',10,INK,True)
            if v=='C':
                # Light guides for individual observed operating points only.
                for j in [3,4]:
                    _,_,_,yp,xp=data[j]
                    f.ln(X(xp),Y(0),X(xp),Y(yp),COL[j],.6,[1.3,2.6])
                    f.ln(X(0),Y(yp),X(xp),Y(yp),COL[j],.6,[1.3,2.6])
            for j,(name,a,b,py,px) in enumerate(data):
                xx=X(b if count else px);yy=Y(a if count else py)
                c=COL[j] if j<5 else GRAY
                if v=='D' and j in [2,3,4]:
                    if i or j==4:f.ln(xx,yy+3,xx,Y(0),c,.5,[1.2,2.8])
                f.dot(xx,yy,2.95 if j==4 else 2.65,c,c if j in [2,4] else WHITE,('s' if j>=5 else ['o','o','d','s','s'][j]),1.05)
                offsets=([(6,-5),(6,-2),(-7,-7),(6,-6),(7,-1),(-8,11),(5,-5),(-1,13)] if not i else [(6,-4),(6,0),(-7,-5),(7,2),(7,0)])
                dx,dy=offsets[j]
                if j==7:dx,dy=(-6,14)
                if v=='C' and j in [3,4]:dy=-7
                f.t(xx+dx,yy+dy,name,9.95 if j<5 else 9.45,c,True,'r' if dx<0 else 'l')
        f.ln(268,3,268,f.h-2,LITE,.6)
    else:
        both=v=='B'
        for i,x in enumerate([2,277]):
            data=trade_data(i)
            f.panel(x,12,'AB'[i],labels[i],240);f.hr(19,x,x+260,MID)
            f.t(x,34,'Policy',9.45,GRAY,True)
            for j in range(2):
                x0=x+50+j*110
                f.m(x0+50,34,['Withdrawn (%)','Lost (pp)'][j],9.6,INK,True)
            for k,(name,a,b,py,px) in enumerate(data):
                y=49+k*(17.3 if both else 16)
                if k==5:f.hr(y-8.5,x,x+259,MID,.6)
                f.t(x,y+3.3,name,10.1,COL[k] if k<5 else GRAY,k in [3,4])
                for j,val in enumerate([py,px]):
                    x0=x+50+j*110;wid=64
                    limit=65 if j==0 else 4.15
                    p=x0+wid*val/limit;c=[BLUE,RUST][j]
                    f.ln(x0,y,x0+wid,y,LITE,.62)
                    if both:
                        if val:f.rect(x0,y-2.35,p-x0,4.7,c if k<5 else WHITE,c,.52)
                    else:
                        f.ln(x0,y,p,y,c,.88);f.dot(p,y,2.45,c,WHITE if k>=5 else c,'s' if k>=5 else 'o')
                    f.r(x0+97,y+3.1,pct(val),9.55,INK,k==4)
            if not i:
                for j,t in enumerate([100*31/122,100*423/14101]):
                    xg=x+50+j*110+64*t/[65,4.15][j];f.ln(xg,41,xg,y+6,GRAY,.65,[2.3,1.9])
            else:
                f.hr(y+12,x,x+257)
                f.t(x,y+28,'UAVDT count criteria',9.7,INK,True)
                f.t(x,y+42,'At least 31 withdrawals and at most 423 losses.',9.25,GRAY)
        f.hr(f.h-21)
        f.t(2,f.h-6,'Withdrawn = share of D1 errors prevented.   Lost = decrease in the negative pass rate.   Dashed lines mark UAVDT cutoffs.',9.45,GRAY,w=534)
    f.save()

subs=['Top three','Other 17','All 20'];pairs=['Original','Score'];mss=rows('matched_subsets')
def net(k,i,s):
    r=one(mss,subset=subs[k],comparator=pairs[i],state=states[s]);delta=int(r['delta_n'])
    assert delta==int(r['risk_pass'])-int(r['comparator_pass'])
    g=[z for z in bgs if z['dataset']=='UAVDT' and z['scope']=='frozen' and z['state']==states[s] and z['comparator']==ids[2+i] and (k==2 or (z['group'] in ['M0701','M1004','M1009'])==(k==0))]
    assert len(g)==[3,17,20][k] and sum(int(z['delta_n']) for z in g)==delta
    return delta
def fig6(v):
    f=F(6,v,dict(A=166,B=152,C=186,D=165,E=177)[v]);f.t(2,12,'UAVDT   /   Net change in clearances',11.75,INK,True);f.r(537,12,'Risk minus comparator (regions)',9.85,GRAY)
    f.hr(19,c=MID)
    if v in 'AB':
        for x,lab in [(2,'Sequences'),(87,'Comparator'),(246,'Positive passes'),(435,'Negative passes')]:
            f.t(x,33,lab,10.2,INK,True,'m' if x>100 else 'l')
        for k,lab in enumerate(subs):
            y=48+k*(36 if v=='A' else 32)
            if k==2:f.rect(2,y-8,536,30 if v=='A' else 28,LT)
            f.t(2,y+10,lab,10.5,INK,True)
            for i,nm in enumerate(pairs):
                yy=y+i*(15 if v=='A' else 13)
                f.t(87,yy+3.3,nm,10.12,INK,i==1)
                for s,x,scale,c in [(0,321,3.85,RUST),(1,443, .86,BLUE)]:
                    r=net(k,i,s);p=x+scale*r
                    if v=='A':f.rect(min(p,x),yy-2.85,abs(p-x),5.7,c if i else WHITE,c,.75)
                    else:
                        f.ln(x,yy,p,yy,c,.95)
                        f.dot(p,yy,2.8,c,c if i else WHITE,'d' if i else 'o')
                    f.t(p+(6 if r>0 else -6),yy+3.2,sg(r),9.95,c,i==1,'l' if r>0 else 'r')
            if k==0:f.hr(yy+11)
        for x in [321,443]:f.ln(x,40,x,yy+7,MID,.67)
    elif v=='C':
        for s,x in enumerate([2,280]):
            f.panel(x,36,'AB'[s],['Positive passes','Negative passes'][s],205)
            for i in range(2):
                xo=x+46+i*117
                f.m(xo+43,51,pairs[i],10.15,INK,True)
                values=[net(k,i,s) for k in range(3)]
                Y=lambda t:67-1.92*t if not s else 84-.56*t
                f.ln(xo-12,Y(0),xo+101,Y(0),MID,.68)
                for k,p in enumerate(values):
                    src=0 if k!=1 else values[0];dest=src+p
                    xx=xo-8+k*37;col=RUST if s==0 else BLUE
                    f.rect(xx,min(Y(src),Y(dest)),23,abs(Y(dest)-Y(src)),WHITE if k==1 else col,col,.8)
                    if k<2:f.ln(xx+23,Y(dest),xx+37,Y(dest),MID,.75,[2,1])
                    f.m(xx+11.5,Y(dest)+(11 if p<0 else -4),sg(p),9.4,col,True)
                    f.m(xx+11.5,158,['Top 3','Rest','Net'][k],9.1,GRAY)
            f.ln(269,24,269,163,LITE,.6)
    elif v=='D':
        for x,lab in [(3,'Sequences'),(202,'Positive passes'),(423,'Negative passes')]:
            f.t(x,36,lab,10.2,INK,True,'m' if x>10 else 'l')
        for k,lab in enumerate(subs):
            y=57+30*k;f.t(3,y+3.4,lab,10.5,INK,True)
            for s,x0,ratio,col in [(0,277,4.2,RUST),(1,428,1.0,BLUE)]:
                a,b=[net(k,i,s) for i in range(2)]
                xs=[x0+z*ratio for z in [a,b]];f.ln(xs[0],y-3,xs[1],y+3,col,.85)
                for i,(p,x) in enumerate(zip([a,b],xs)):
                    yy=y+6*i-3;f.dot(x,yy,2.6,col,col if i else WHITE,'s' if i else 'o')
                    f.t(x-7 if not i else x+7,yy+3,sg(p),9.95,col,True,'r' if not i else 'l')
            if not k==2:f.hr(y+15)
        for x in [277,428]:f.ln(x,44,x,128,MID,.65,[2,2])
        for i,x in enumerate([146,322]):f.dot(x,137,2.3,GRAY,GRAY if i else WHITE,'s' if i else 'o');f.t(x+8,140,pairs[i],9.45,GRAY,True)
    else:
        for k,x in enumerate([3,184,365]):
            f.m(x+84,37,subs[k],11.3,INK,True)
            f.hr(44,x,x+169)
            for s,lab in enumerate(['Positive','Negative']):
                y=58+s*50;f.t(x,y,lab,9.6,GRAY,True)
                base=x+110;scale=1.46 if not s else .62
                for i in range(2):
                    yy=y+12+i*14;z=net(k,i,s);X=base+scale*z;col=[RUST,BLUE][s]
                    f.t(x,yy+3.1,pairs[i],9.9,INK,i==1)
                    f.rect(min(X,base),yy-2.7,abs(X-base),5.4,col if i else WHITE,col,.68)
                    f.r(x+170,yy+3.2,sg(z),9.8,col,True)
                f.ln(base,y+6,base,yy+6,GRAY,.6)
    f.hr(f.h-19,c=MID);f.t(2,f.h-5,'Top three: M0701, M1004 and M1009.  Negative values indicate fewer passes under Risk.',9.75,GRAY)
    f.save()
def build():
    fig3('D')
    fig4('D')
    fig6('D')
    fig7('B')
    assert not issues,issues
if __name__=='__main__':build()
