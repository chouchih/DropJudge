"""DropJudge manuscript figures. Run with Pillow on Windows or Linux. No model calls."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import hashlib, math, json, csv, os
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
def data(name):
    with open(ROOT/(name+'.csv'),encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pick(rows,**fields):
    a=[r for r in rows if all(r[k]==v for k,v in fields.items())]
    assert len(a)==1,fields
    return a[0]
def cols(r,*names):return [int(r[k]) for k in names]
B=data('inputs/budget')
A=data('inputs/Table1_methods')
E=data('inputs/Table2_paired_effects')
R=data('reach')
C=data('uavdt_concentration')
G=data('joint_group_effects')
DS=['UAVDT','EVD4UAV']
risk='M1_RISK_SV'
cases=json.loads((ROOT/'cases/records.json').read_text(encoding='utf8'))
INK,MUTED,TEAL,BLUE,RUST,GRID,PALE,SLATE,WHITE='#1A3440','#485F6B','#007468','#296185','#99481D','#D9E2E4','#E7F2EF','#8295A1','#FFFFFF'
S=6
def sc(x):return round(S*x)
def xy(*a):return tuple(map(sc,a))
@lru_cache(None)
def font(n,b):
    for path in [Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/('arialbd.ttf' if b else 'arial.ttf'),Path('/usr/share/fonts/truetype/liberation2')/('LiberationSans-Bold.ttf' if b else 'LiberationSans-Regular.ttf'),Path('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')]:
        try:return ImageFont.truetype(str(path),sc(n))
        except OSError:pass
    raise OSError('Install Arial, Liberation Sans or DejaVu Sans.')
class Figure:
    def __init__(self,name,h):
        self.name=name;self.img=Image.new('RGB',xy(502,h),WHITE);self.d=ImageDraw.Draw(self.img)
    def text(self,x,y,s,size=8.25,color=INK,b=False,al='l',width=None):
        s=str(s);f=font(size,b)
        if width and f.getlength(s)>width*S:f=font(round(size*width*S/f.getlength(s),2),b)
        p=xy(x,y)
        box=self.d.textbbox(p,s,font=f,anchor=al+'s')
        assert box[0]>=-3 and box[1]>=-3 and box[2]<=self.img.width+3 and box[3]<=self.img.height+3,(self.name,s,box)
        self.d.text(p,s,font=f,fill=color,anchor=al+'s')
    def line(self,x,y,u,v,c=GRID,w=.7,dash=False):
        if not dash:self.d.line(xy(x,y,u,v),c,sc(w));return
        n=max(1,round(math.hypot(x-u,y-v)/5))
        for i in range(n):self.line(x+(u-x)*i/n,y+(v-y)*i/n,x+(u-x)*(i+.53)/n,y+(v-y)*(i+.53)/n,c,w)
    def rect(self,x,y,w,h,c=None,edge=None,lw=.75):
        self.d.rectangle(xy(x,y,x+w,y+h),fill=c,outline=edge,width=sc(lw))
    def circ(self,x,y,r,edge=TEAL,c=None,lw=1):
        self.d.ellipse(xy(x-r,y-r,x+r,y+r),fill=c,outline=edge,width=sc(lw))
    def arrow(self,x,y,u,v,c=MUTED):
        self.line(x,y,u,v,c,1);a=math.atan2(v-y,u-x)
        self.d.polygon([xy(u,v)]+[xy(u-4*math.cos(a+t),v-4*math.sin(a+t)) for t in [-.52,.52]],fill=c)
    def save(self):self.img.save(OUT/(self.name+'.png'),dpi=(432,432))
def photos():
    f=Figure('Figure1',230)
    for i,case in enumerate(cases[:3]):
        r=case['row'];x=2+168*i;assert r['dataset']=='STVD' and r['D1']=='PASS' and r['selected']=='1' and r['review']=='NONPASS'
        p=ROOT/'cases'/(r['frame']+'.jpg')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==case['sha256']
        im=Image.open(p).convert('RGB');W,H=im.size
        assert W==int(r['width']) and H==int(r['height'])
        cx,cy,rad=map(float,(r['cx'],r['cy'],r['radius']))
        det=[z for z in case['veto'] if z['inside'] and z['conf']>=.05]
        positive=r['label']=='positive'; col=TEAL if positive else RUST
        title='Negative pass withdrawn' if not positive else 'Veto corrects a pass' if det else 'Visual answer corrects a pass'
        f.text(x,11,chr(65+i)+'   '+title,8.9,col,True)
        for crop in [False,True]:
            if crop:
                a,b,e,d=map(round,(cx-2*rad,cy-2*rad,cx+2*rad,cy+2*rad))
                tile=Image.new('RGB',(e-a,d-b),(156,158,160));valid=max(a,0),max(b,0),min(e,W),min(d,H)
                tile.paste(im.crop(valid),(valid[0]-a,valid[1]-b))
                left,top,w=x+26,93,108
            else:tile=im;a=b=0;left,top,w=x+16,17,128
            scale=w/tile.width
            f.img.paste(tile.resize(xy(w,tile.height*scale),Image.Resampling.LANCZOS),xy(left,top))
            for color,lw in [(INK,2.6),(WHITE,1)]:
                f.circ(left+(cx-a)*scale,top+(cy-b)*scale,rad*scale+lw/2,color,None,lw)
            if not crop:continue
            for t in json.loads(r['reference_boxes']):
                l,y,rr,bb=t['xyxy']
                for color,lw in [(INK,2.1),('#13E9E7',1.1)]:f.rect(left+(l-a)*scale-lw/2,top+(y-b)*scale-lw/2,(rr-l)*scale+lw,(bb-y)*scale+lw,None,color,lw)
            for z in det:
                l,y,ww,hh=z['bbox'];X=left+(l-a)*scale;Y=top+(y-b)*scale;u=X+ww*scale;v=Y+hh*scale
                for z0 in [(X,Y,u,Y),(X,Y,X,v),(X,v,u,v),(u,Y,u,v)]:f.line(*z0,'#FF9739',1.45,True)
        veto=(det[0]['cls']+' %.3f'%det[0]['conf']) if det else 'none'
        f.text(x,213,'Visual: '+r['u_answer']+'   /   veto: '+veto,8.2,MUTED)
        f.text(x,226,('Positive' if positive else 'Negative')+' circle: PASS → WITHHOLD',8.35,INK,True)
    f.save()

if __name__=="__main__":photos()
