"""Offline package checks. No model calls. Python >=3.11 and Pillow."""
from pathlib import Path
import csv, hashlib, io, json, re
from PIL import Image
from collections import Counter
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,rows):
    rows=list(rows)
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def save(p,data):
    with p.open('x',encoding='utf8') as f:f.write(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def manifest(p):
    return ''.join(digest(f)+'  '+f.relative_to(p).as_posix()+'\n' for f in sorted(p.rglob('*')) if f.is_file() and f!=p/'MANIFEST.sha256' and '__pycache__' not in f.parts)
def grid(ids):
    for i in ids:
        for r in range(4):
            for c in range(6):
                yield dict(id=f'{i}-r{r}c{c}',image_id=i,row=r,col=c,cx=(c+.5)*1280/6,cy=(r+.5)*720/4,radius=57.6,image_width=1280,image_height=720)
def rgb(b):
    with Image.open(io.BytesIO(b)) as im:
        need(im.format=='JPEG' and im.size==(1280,720),'jpeg size')
        return sha(im.convert('RGB').tobytes())
def check(p):
    need((p/'MANIFEST.sha256').read_text()==manifest(p),'manifest')
    frames=read(p/'FRAMES.csv');ids=[f['image_id'] for f in frames]
    need(len(ids)==len(set(ids))==420 and ids==sorted(ids),'roster')
    need(Counter(i[:2] for i in ids)=={f'L{k}':60 for k in range(1,8)},'group')
    need({i+'.jpg' for i in ids}=={f.name for f in (p/'images').iterdir()},'images')
    need(read(p/'QUERIES.csv')==[{k:str(v) for k,v in r.items()} for r in grid(ids)],'grid')
    for f in frames:
        i=f['image_id'];need(re.fullmatch('L[1-7][0-9]{4}_frame_[0-9]{4}',i),'name')
        b=(p/'images'/(i+'.jpg')).read_bytes()
        need(sha(b)==f['file_sha256'] and rgb(b)==f['rgb_sha256'],i)
    print('VERIFIED 420 JPEG / 10080 circles | no inference')
if __name__=='__main__':check(Path(__file__).resolve().parent)
