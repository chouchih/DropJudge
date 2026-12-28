"""Optional host-side copy of only the three hash-matched historical Python modules."""
from pathlib import Path
import argparse,os,hashlib,json
def hashed(b):return hashlib.sha256(b).hexdigest()
def stage(dst,identity,uid):
    data={}
    for p,h in identity['dependencies'].items():
        n=Path(p).name
        if n not in ('dets.py','judge.py','visdrone_io.py'):continue
        b=Path(p).read_bytes()
        if hashed(b)!=h:raise ValueError('source SHA '+n)
        data[n]=b
    if len(data)!=3:raise ValueError('expected exactly three verified files')
    dst.mkdir(mode=0o700,exist_ok=False)
    for n,b in data.items():
        p=dst/n
        with p.open('xb') as w:w.write(b)
        if p.read_bytes()!=b:raise ValueError('copy '+n)
        if uid!=os.geteuid():os.chown(p,uid,-1)
        p.chmod(0o400);print(n,hashed(b))
    if uid!=os.geteuid():os.chown(dst,uid,-1)
    dst.chmod(0o500)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if os.geteuid() not in (0,64211):raise ValueError('source owner or runtime user required')
    stage(a.out,json.loads((Path(__file__).resolve().parents[1]/'inputs/D1_SUCCESSFUL_IDENTITY.json').read_text()),64211)
