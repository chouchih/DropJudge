"""CPU-only raw annotation geometry and review contact rendering.
Not a classifier, no model inference. Produces strictly separated diagnostic candidates.
"""
import argparse,csv,io,json,hashlib,math,collections,zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import Image,ImageDraw,ImageFont
EXPECTED_REVIEW='32210dc8b3366448551a663ad99d60358a4a2c2b8234ab2c52b4ecb8f7b8d2e4'
EXPECTED_ORIGINAL='b61f45d756684f8019cee500610ab465297bc4f5bba58312c56b081c92db078d'
PANEL='70302903009caf8242f9054777e68dfdcdba0a1e86a4e39ff46cc2fbfa0ac826'
REGIONS='5dd4520b89aa07d08db3ebf9dbb5bfd2733069531270e02d7957f13276fbf03a'
TARGETS={'car','bus','truck'}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bsha(b):return hashlib.sha256(b).hexdigest()
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rs,fields=None):
 with open(p,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rs[0]));w.writeheader();w.writerows(rs)
def hit(b,q):
 x,y,r=q
 return ((b[0]+b[2])/2-x)**2+((b[1]+b[3])/2-y)**2<=r*r
def touch(b,q):
 x,y,r=q
 return max(b[0]-x,0,x-b[2])**2+max(b[1]-y,0,y-b[3])**2<=r*r
def iou(a,b):
 u=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
 return u/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-u)
def font(n):return ImageFont.truetype('DejaVuSans.ttf',n)
def groupby(rs,k):
 z=collections.defaultdict(list)
 for r in rs:z[r[k]].append(r)
 return z
def build(review,original,panel,regions,out):
 assert sha(review)==EXPECTED_REVIEW and sha(original)==EXPECTED_ORIGINAL
 assert sha(panel)==PANEL and sha(regions)==REGIONS
 P=rows(panel);R=rows(regions);qby=groupby(R,'image_id');assert len(P)==400 and len(R)==9600 and all(len(v)==24 for v in qby.values())
 z=zipfile.ZipFile(review);o=zipfile.ZipFile(original);ids={p['image_id'] for p in P};xml={}
 for _,e in ET.iterparse(o.open('EVD4UAV/mask_attribute.xml'),events=('end',)):
  if e.tag!='image':continue
  k=Path(e.get('name')).stem
  if k in ids:
   assert k not in xml
   x=[]
   for obj in e.findall('polygon'):
    t=obj.find("attribute[@name='type']").text
    xx,yy=zip(*(tuple(map(float,p.split(','))) for p in obj.get('points').split(';')))
    x.append((t,(min(xx),min(yy),max(xx),max(yy))))
   xml[k]=x
  e.clear()
 assert set(xml)==ids
 out.mkdir(parents=True,exist_ok=False);(out/'frames').mkdir();(out/'leads').mkdir();(out/'empty').mkdir()
 geoms=[];frameinfo=[];high=[];empty=[]
 for idx,p in enumerate(P):
  k=p['image_id'];pre='frames/'+k+'/'
  b=z.read(pre+'original.jpg');assert bsha(b)==p['file_sha256'] and b==o.read(p['name'])
  raw=Image.open(io.BytesIO(b)).convert('RGB')
  H=[];X=xml[k];hname='EVD4UAV/bb/'+k+'.txt'
  if hname in o.namelist():
   bt=o.read(hname);assert bt==z.read(pre+'hbb_original.txt')
   for line in bt.decode('utf-8-sig').splitlines():
    if line.strip():
     a=line.split();H.append((a[0],tuple(map(float,a[1:]))))
  assert all(len(bb)==4 and bb[2]>bb[0] and bb[3]>bb[1] and all(map(math.isfinite,bb)) for _,bb in H+X)
  T=[(j+1,bb) for j,(tt,bb) in enumerate(X) if tt in TARGETS];U=[(j+1,bb) for j,(tt,bb) in enumerate(X) if tt not in TARGETS]
  exists=bool(H or X);frame=[]
  for q in qby[k]:
   x,y,r=map(float,(q['cx'],q['cy'],q['radius']));qv=(x,y,r)
   hc=[j+1 for j,(_,bb) in enumerate(H) if hit(bb,qv)];xc=[j for j,bb in T if hit(bb,qv)]
   ht=[j+1 for j,(_,bb) in enumerate(H) if touch(bb,qv)];xt=[j for j,bb in T if touch(bb,qv)]
   u=[j for j,bb in U if touch(bb,qv)]
   shared=[(j,l,round(iou(H[j-1][1],X[l-1][1]),4)) for j in hc for l in xc if iou(H[j-1][1],X[l-1][1])>=.5]
   diff=bool(hc)!=bool(xc) or bool(ht)!=bool(xt) or bool(u)
   if not exists:cat='EMPTY_BOTH'
   elif shared:cat='CENTER_SUPPORTED'
   elif hc or xc:cat='CENTER_UNSUPPORTED'
   elif ht or xt or u:cat='PARTIAL_OR_UNKNOWN'
   else:cat='NO_ANNOTATION_CONTACT'
   rr=dict(region_id=q['id'],image_id=k,component=p['candidate_group'],row=q['row'],col=q['col'],cx=x,cy=y,radius=r,H_center='|'.join(map(str,hc)),X_center='|'.join(map(str,xc)),H_touch='|'.join(map(str,ht)),X_touch='|'.join(map(str,xt)),unknown_touch='|'.join(map(str,u)),matched_centers=json.dumps(shared,separators=(',',':')),geometry_difference=int(diff),candidate=cat)
   geoms.append(rr);frame.append(rr)
  fi=dict(image_id=k,component=p['candidate_group'],image_index=idx,H=len(H),X=len(X),no_contact=sum(q['candidate']=='NO_ANNOTATION_CONTACT' for q in frame),supported=sum(q['candidate']=='CENTER_SUPPORTED' for q in frame),difference=sum(q['geometry_difference'] for q in frame),both_empty=int(not exists));frameinfo.append(fi)
  # Exact original pixels, resized for screen; draw only circles and small IDs; no algorithm scores.
  # Negative candidate rings cyan, center agreement lime, remaining orange; empty images grey.
  tile=raw.resize((960,540),Image.Resampling.LANCZOS);d=ImageDraw.Draw(tile)
  colors={'NO_ANNOTATION_CONTACT':'#76ecff','CENTER_SUPPORTED':'#c5ff58','CENTER_UNSUPPORTED':'#ffb347','PARTIAL_OR_UNKNOWN':'#ffb347','EMPTY_BOTH':'#c9d0d7'}
  for q in frame:
   x,y,r=[float(q[f])/2 for f in ('cx','cy','radius')];c=colors[q['candidate']]
   d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=2)
   label=f"{q['row']}{q['col']}";d.rectangle((x-12,y-10,x+12,y+9),fill='#101820');d.text((x,y),label,font=font(12),fill='white',anchor='mm')
  tile.save(out/'frames'/f'{idx:03d}.jpg',quality=91)
  if not exists:
   empty.append((idx,k))
  for q in frame:
   if not q['geometry_difference']:continue
   high.append(q)
   rr=round(q['radius']+40);cx,cy=round(q['cx']),round(q['cy']);rect=(cx-rr,cy-rr,cx+rr,cy+rr)
   crop=raw.crop(rect);ims=[]
   for which in ('raw','H','X'):
    im=crop.copy();d=ImageDraw.Draw(im);d.ellipse((rr-q['radius'],rr-q['radius'],rr+q['radius'],rr+q['radius']),outline='#f7f7f7',width=2)
    labs=H if which=='H' else X if which=='X' else []
    for j,(t,bb) in enumerate(labs,1):
     b2=tuple(v-rect[i%2] for i,v in enumerate(bb))
     if b2[2]<0 or b2[3]<0 or b2[0]>2*rr or b2[1]>2*rr:continue
     c='#24f4ef' if t in TARGETS or which=='H' else '#ff7adb';d.rectangle(b2,outline=c,width=2)
     x0,y0=max(0,b2[0]),max(0,b2[1]);d.text((x0,y0),str(j),font=font(12),fill='#fff000',stroke_width=1,stroke_fill='#181818')
     if which!='raw':
      x0=(b2[0]+b2[2])/2;y0=(b2[1]+b2[3])/2;d.ellipse((x0-2,y0-2,x0+2,y0+2),fill='#ff4a50')
    ims.append(im.resize((200,200),Image.Resampling.LANCZOS))
   strip=Image.new('RGB',(606,225),'white');d=ImageDraw.Draw(strip);d.text((3,3),q['region_id'],font=font(14),fill='#182b42')
   for i,im in enumerate(ims):strip.paste(im,(i*202,24))
   strip.save(out/'leads'/f'{len(high):03d}.jpg',quality=93)
 write(out/'GEOMETRY_9600.csv',geoms);write(out/'FRAME_INFO.csv',frameinfo);write(out/'LEADS_154.csv',high)
 # 2x3 frames per contact sheet (960x540 each, full half-res). 2 columns x 5 strips per lead sheet.
 def frame_sheets(seq,dirname,per):
  path=out/dirname;path.mkdir(exist_ok=True)
  for off in range(0,len(seq),per):
   batch=seq[off:off+per];col=2;rows=math.ceil(len(batch)/col);w=1928;h=rows*568
   sh=Image.new('RGB',(w,h),'#ffffff');d=ImageDraw.Draw(sh)
   for i,(ix,k) in enumerate(batch):
    x=(i%col)*964;y=(i//col)*568;d.text((x+4,y+3),f'{ix:03d} {k}',font=font(18),fill='#17243c')
    sh.paste(Image.open(out/'frames'/f'{ix:03d}.jpg'),(x,y+25))
   sh.save(path/f'{off//per+1:03d}.jpg',quality=93)
 frame_sheets([(i,p['image_id']) for i,p in enumerate(P)],'all',4)
 frame_sheets(empty,'empty',4)
 for off in range(0,len(high),10):
  batch=high[off:off+10];sh=Image.new('RGB',(1216,math.ceil(len(batch)/2)*227),'white')
  for i,_ in enumerate(batch):sh.paste(Image.open(out/'leads'/f'{off+i+1:03d}.jpg'),((i%2)*608,(i//2)*227))
  sh.save(out/'leads'/f'page_{off//10+1:02d}.jpg',quality=94)
 print(json.dumps({'frames':len(P),'regions':len(R),'candidate_counts':collections.Counter(r['candidate'] for r in geoms),'leads':len(high),'empty_frames':len(empty)},indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k in ('review','original','panel','regions','out'):ap.add_argument('--'+k,type=Path,required=True)
 a=ap.parse_args();build(a.review,a.original,a.panel,a.regions,a.out)
