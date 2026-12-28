from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib,csv,json,re,zipfile,gzip,sys,io,math
from PIL import Image,ImageDraw
import numpy as np
REF=Path(__file__).resolve().parents[1]/'refs'
def sha(b):return hashlib.sha256(b).hexdigest()
def need(test,msg):
 if not test:raise ValueError(msg)
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,r,fields=None):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(r[0]));w.writeheader();w.writerows(r)
def inputs(path):
 d={}
 for entry in read(REF/'archives.csv'):
  p=Path(path)/entry['file']
  with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==entry['sha256'],'incorrect part '+p.name)
  z=zipfile.ZipFile(p)
  for v in z.infolist():
   s=Path(v.filename).name
   need(s not in d and re.fullmatch(r'L[1-7]\d{4}_frame_\d{4}\.(txt|jpg)',s),s)
   d[s]=(z,v)
 need(len(d)==7434 and {s[:-4] for s in d if s.endswith('.txt')}=={s[:-4] for s in d if s.endswith('.jpg')},'file pairing')
 return d
def raw(d,k):
 z,i=d[k];return z.read(i)
def openim(d,k):return Image.open(io.BytesIO(raw(d,k+'.jpg'))).convert('RGB')
def parse(b):
 a=[]
 for i,l in enumerate(b.decode('utf-8-sig').splitlines(),1):
  if not l.strip():continue
  c,*v=l.split();x,y,w,h=map(float,v)
  need(c in ['0','1','2','3'] and min(w,h)>0 and all(0<=n<=1 for n in (x,y,w,h)),l)
  r=((x-w/2)*1280,(y-h/2)*720,(x+w/2)*1280,(y+h/2)*720)
  need(min(r[0],r[1],1280-r[2],720-r[3])>=-0.001,l)
  a.append((i,c,tuple(v),r))
 return a
def dhash(img):
 a=np.asarray(img.convert('L').resize((9,8),Image.Resampling.LANCZOS))
 return '%016x'%int.from_bytes(np.packbits(a[:,:-1]>a[:,1:],bitorder='little').tobytes(),'little')
def frame(f,s):
 b=raw(f,s+'.jpg');t=raw(f,s+'.txt')
 img=Image.open(io.BytesIO(b));img.load();need(img.size==(1280,720) and img.format=='JPEG',s)
 tags=len(img.getexif());rgb=img.convert('RGB');boxes=parse(t)
 r=dict(stem=s,prefix=s[:6],candidate=s[:2],part=f[s+'.jpg'][0].filename.name if isinstance(f[s+'.jpg'][0].filename,Path) else Path(f[s+'.jpg'][0].filename).name,file_sha=sha(b),rgb_sha=sha(rgb.tobytes()),label_sha=sha(t),dh=dhash(rgb),exif=tags,n=len(boxes))
 return r,np.asarray(rgb.convert('L').resize((320,180),Image.Resampling.BOX)),boxes
def changes(im,boxes):
 # Rank only. Maximum unlabelled 16x16 patch vs two neighbouring time windows.
 ids=np.arange(len(im));p=np.maximum(ids-3,0);q=np.minimum(ids+3,len(im)-1);p[0]=1;q[-1]=len(im)-2
 x=im.astype(np.int16)
 diff=np.minimum(abs(x-x[p]),abs(x-x[q]))
 for i,bb in enumerate(boxes):
  for _,_,_,(l,t,r,b) in bb:diff[i,max(0,int(t/4)-2):int(b/4)+3,max(0,int(l/4)-2):int(r/4)+3]=0
 ii=np.pad(diff.cumsum(1,dtype=np.int32).cumsum(2,dtype=np.int32),((0,0),(1,0),(1,0)))
 val=ii[:,4:,4:]+ii[:,:-4,:-4]-ii[:,4:,:-4]-ii[:,:-4,4:]
 for patch in val:
  y,x=map(int,np.unravel_index(patch.argmax(),patch.shape));yield dict(peak=float(patch[y,x])/16,focus_x=x*4+8,focus_y=y*4+8)
def compare(rows,dest):
 b=gzip.decompress((REF/'index.csv.gz').read_bytes())
 need(sha(b)==json.loads((REF/'reference.json').read_text())['index_csv_sha256'],'reference digest')
 old=defaultdict(list)
 for r in csv.DictReader(io.StringIO(b.decode())):old[r['dataset']].append(r)
 matches=[];stats=[];near=[];mins=[]
 for ds,base in old.items():
  index=defaultdict(list)
  for r in base:
   for k in ['file_sha','rgb_sha']:index[k,r[k]].append(r['key'])
  local=[dict(stem=r['stem'],dataset=ds,kind=k,key=key) for r in rows for k in ['file_sha','rgb_sha'] for key in index.get((k,r[k]),[])]
  matches+=local
  use=[r for r in base if r['dh']]
  minimum=65;count=0
  if use:
   v=np.array([int(r['dh'],16) for r in use],dtype=np.uint64)
   for j in range(0,len(rows),32):
    cur=rows[j:j+32];u=np.array([int(r['dh'],16) for r in cur],dtype=np.uint64)
    delta=np.bitwise_count(u[:,None]^v[None,:])
    for r,di in zip(cur,delta):
     k=int(di.argmin());d=int(di[k]);minimum=min(minimum,d)
     mins.append(dict(stem=r['stem'],dataset=ds,nearest=use[k]['key'],hamming=d))
     for k in np.flatnonzero(di<=6):
      near.append(dict(stem=r['stem'],dataset=ds,key=use[k]['key'],hamming=int(di[k])));count+=1
  stats.append(dict(dataset=ds,records=len(base),byte_hits=sum(t['kind']=='file_sha' for t in local),rgb_hits=sum(t['kind']=='rgb_sha' for t in local),dh_records=len(use),min_distance=minimum if use else 'NA',distance_le6=count))
 save(dest/'history_summary.csv',stats);save(dest/'exact_matches.csv',matches,['stem','dataset','kind','key']);save(dest/'near_leads.csv',near,['stem','dataset','key','hamming']);save(dest/'nearest.csv',mins)
 print(stats,flush=True)
def scan(f,out):
 summary=[];g=defaultdict(list);allrows=[]
 for s in sorted(f):
  if s.endswith('.jpg'):g[s[:6]].append(s[:-4])
 with ThreadPoolExecutor(max_workers=5) as pool:
  for pre,ss in g.items():
   z=list(pool.map(lambda s:frame(f,s),ss));rows,thumbs,boxes=zip(*z)
   for r,m in zip(rows,changes(np.stack(thumbs),boxes)):r.update(m)
   allrows+=rows
   for r in sorted(rows,key=lambda r:-r['peak'])[:15]:summary.append(r)
 save(out/'frames.csv',allrows);save(out/'top_per_view.csv',summary)
 compare(allrows,out)
 print('Decoded',len(allrows),flush=True)
def contact(f,rows,out,cols=6):
 im=Image.new('RGB',(cols*208,math.ceil(len(rows)/cols)*148),'white');d=ImageDraw.Draw(im)
 for i,r in enumerate(rows):
  x=max(104,min(1176,int(r['focus_x'])));y=max(64,min(656,int(r['focus_y'])))
  src=openim(f,r['stem']);u=i%cols*208;v=i//cols*148;crop=src.crop((x-104,y-64,x+104,y+64))
  d.text((u+2,v+2),str(i+1)+' '+r['stem']+' '+str(int(float(r['peak']))),fill='black');im.paste(crop,(u,v+18))
 im.save(out,quality=95)
if __name__=='__main__':
 f=inputs(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(parents=True,exist_ok=True);scan(f,dest)
