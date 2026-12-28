"""Rebuild the published Figure 2. Source and license in inputs/source.json.
The STVD frame is illustrative. All numerical results in B are from UAVDT.
Run with Python 3.12, Pillow, ReportLab, pypdfium2 and Times New Roman/Arial Bold.
"""
import csv, hashlib, json, math, os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from PIL import Image
import pypdfium2 as pdf

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "inputs", ROOT / "figures"
OUT.mkdir(exist_ok=True)
P = Path(os.environ.get("FIGURE_FONT_DIR", str(Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts")))
for face, name in (("T","times"), ("TB","timesbd"), ("AB","arialbd")):
    fm.registerFont(TTFont(face,str(P/(name+".ttf"))))

def rows(name):
    with (DATA/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def verify():
    meta = json.loads((DATA/"source.json").read_text(encoding="utf-8"))
    image = DATA/(meta["frame"]+".jpg")
    assert hashlib.sha256(image.read_bytes()).hexdigest() == meta["sha256"]
    with Image.open(image) as im:
        W0,H0=im.size
    assert (W0,H0)==(1920,1080)
    disks=rows("STVD_queries.csv")
    byid={d["id"]:d for d in disks}
    assert len(byid)==len(disks)==24
    for d in disks:
        assert d["frame"]==meta["frame"] and d["dataset"]=="STVD"
        i,j=map(int,d["id"].split(":")[-2:])
        x,y,r=map(float,[d["cx"],d["cy"],d["radius"]])
        assert (x,y,r)==((j+.5)*W0/6,(i+.5)*H0/4,.08*min(W0,H0))
        boxes=json.loads(d["reference_boxes"])
        assert len(boxes)==int(d["targets"])
        assert bool(boxes)==(d["label"]=="positive")
        for box in boxes:
            l,t,u,b=box["xyxy"]
            assert math.hypot((l+u)/2-x,(t+b)/2-y)<=r
    selected=[byid[k] for k in meta["query_ids"]]
    assert [[(o["line"],int(o["category"])) for o in json.loads(d["reference_boxes"])] for d in selected]==[[(1,0),(12,0)],[(29,2)]]
    data=rows("UAVDT_counts.csv")
    budget,=rows("budget.csv")
    assert budget["dataset"]=="UAVDT"
    assert len(data)==15 and all(d["dataset"]=="UAVDT" and d["scope"]=="frozen" for d in data)
    assert all(sum(int(d[k]) for k in ["PASS","NONPASS","CONFIRM"])==int(d["denominator"]) for d in data)
    def total(policy,field):
        a=[d for d in data if d["policy"]==policy]
        assert len(a)==3 and {d["state"] for d in a}=={"positive","negative","unresolved"}
        return sum(int(d[field]) for d in a)
    frames,regions,passes,pool,k=[int(budget[key]) for key in ["images","regions","D1_pass","M1_pass","K_per_arm"]]
    assert frames*24==regions==total("D1","denominator")==24000
    assert passes==total("D1","PASS")==13391
    assert pool==total("M1","PASS")==13220
    assert passes-pool==total("M1","CONFIRM")-total("D1","CONFIRM")==171
    assert total("D1","NONPASS")==total("M1","NONPASS")==9673
    assert total("D1","CONFIRM")==936
    for policy in ("ORIGINAL","D1_SCORE_SV","M1_RISK_SV"):
        assert total(policy,"selected")==k==2299 and pool-k==10921
        assert all(int(d["review_budget"])==k for d in data if d["policy"]==policy)
    return image,selected

def fmw(s,face,size):return fm.stringWidth(str(s),face,size)
INK='#152D3B'; BLUE='#355975'; RUST='#9C4936'; GRAY='#546976'; MID='#8396A3'; LITE='#D5DEE3'; WHITE='#FFFFFF'
LT='#EEF3F5';LT2='#F6EDE9';DARK='#213C53'; STEEL='#718798'; W=540
issues=[]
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
    def save(self):
        self.g.save()
        render(self.path)
def render(path):
    doc=pdf.PdfDocument(str(path))
    page=doc[0]
    page.render(scale=8).to_pil().convert('RGB').save(path.with_suffix('.png'),dpi=(576,576))
    page.close()
    doc.close()

def embed(f,file,x,y,w,h,X,Y,cw,ch):
    g=f.g; g.saveState()
    iw,ih=Image.open(file).size;g0=w/cw;assert abs(g0-h/ch)<.00001
    f.rect(x,y,w,h,'#9DA0A2')
    p=g.beginPath();p.rect(x,f.h-y-h,w,h);g.clipPath(p,stroke=0,fill=0)
    g.drawImage(str(file),x-X*g0,f.h-y+(Y-ih)*g0,iw*g0,ih*g0)
    g.restoreState()
def ring(f,x,y,r,red=False):
    for col,width in [('#FFFDF9' if red else '#172938',2.15),('#AC3825' if red else WHITE,1.0)]:
        f.g.setLineWidth(width);f.g.setStrokeColor(HexColor(col));f.g.circle(x,f.h-y,r,fill=0,stroke=1)
def methodnote(f,x,y,w):
    f.hr(y,x,x+w,MID)
    for j,(lab,desc) in enumerate([('Yes','NONPASS'),('No','PASS'),('Unsure / invalid','CONFIRM')]):
        xx=x+(j+.5)*w/3;f.m(xx,y+12,lab,9.7,GRAY,w=w/3-4);f.m(xx,y+25,desc,9.85,[RUST,BLUE,GRAY][j],True)
        if j:f.ln(x+j*w/3,y+4,x+j*w/3,y+27,LITE,.5)

def draw():
    image,queries=verify()
    f=F(2,"A",281)
    f.g.setTitle("DropJudge | Figure 2 | STVD reference examples and UAVDT screening")
    f.g.setAuthor("DropJudge | STVD image by Kristina Telegraph and Christos Kyrkou, CC BY 4.0")
    f.g.setSubject("STVD v1, https://doi.org/10.5281/zenodo.11468690 | cropped and annotated | https://creativecommons.org/licenses/by/4.0/")
    f.panel(2,12,"A","One STVD frame, two queries",292)
    f.r(537,12,"DJI_002_cut_737     ·     6 × 4 grid",10,GRAY)
    left,top,width=3,21,220
    h=width*1080/1920
    gap=(534-width-2*h)/2
    embed(f,image,left,top,width,h,0,0,1920,1080)
    f.m(left+width/2,155,"Marked regions in the original frame",9.4,GRAY)
    for i,d in enumerate(queries):
        cx,cy,r=map(float,[d["cx"],d["cy"],d["radius"]])
        ox,oy,R=left+width*cx/1920,top+width*cy/1920,width*r/1920
        ring(f,ox,oy,R,True)
        bx,by=ox+(-5 if i==0 else 5),oy-R-7
        f.dot(bx,by,5.8,WHITE,RUST,"o",.68)
        f.m(bx,by+3.1,str(i+1),9.6,WHITE,True,check=False)
        # Exact 4r crop in native frame coordinates, without integer window rounding.
        x=left+width+gap+i*(gap+h)
        u,v=cx-2*r,cy-2*r
        assert u>=0 and v>=0 and u+4*r<=1920 and v+4*r<=1080
        embed(f,image,x,top,h,h,u,v,4*r,4*r)
        ring(f,x+h/2,top+h/2,h/4,True)
        scale=h/(4*r)
        for obj in json.loads(d["reference_boxes"]):
            l,t,right,bottom=obj["xyxy"]
            a,b=x+(l-u)*scale,top+(t-v)*scale
            bw,bh=(right-l)*scale,(bottom-t)*scale
            for c,weight in [(WHITE,1.65),("#103D70",.95)]:
                f.rect(a,b,bw,bh,None,c,weight)
            f.dot(a+bw/2,b+bh/2,1.5,WHITE,"#103D70","o",.65)
        f.m(x+h/2,155,["1   ·   Two vehicle centers","2   ·   One vehicle center"][i],9.35,INK,True,w=h+9)
    # Identical panel B geometry and typography to the preceding accepted figure.
    y=f.h-108
    f.hr(y-14,c=MID);f.panel(2,y,'B','UAVDT screening and review',250);f.r(537,y,'24,000 regions   /   1,000 frames',9.75,GRAY)
    nodes=[('D1 detection','13,391 passes','9,673 NONPASS','936 CONFIRM'),('M1 referral','13,220 eligible','171 new referrals','≥ 3 of 5 votes'),('Allocate 2,299','Original / Score / Risk','10,921 unselected','Retain PASS'),('Visual review','Overview + crop','Any vehicle','overlap?')]
    for j,(a,b,c,d) in enumerate(nodes):
        x=3+138*j;col=BLUE if j!=3 else RUST
        f.rect(x,y+10,120,32,LT if j!=3 else LT2)
        f.m(x+60,y+23,a,10.6,col,True);f.m(x+60,y+36,b,9.65,INK,False,w=116)
        if j!=3:f.arrow(x+121,y+26,x+135,y+26)
        f.m(x+60,y+55,c,9.6,GRAY,True);f.m(x+60,y+67,d,9.65,GRAY)
    methodnote(f,3,y+77,534)

    assert not issues,issues
    f.save()
    print("Verified STVD boxes and UAVDT decisions. Wrote Figure2.pdf and Figure2.png.")

if __name__=="__main__":
    draw()
