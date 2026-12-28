"""Second computation from original TXT, using floating point and clamped rectangle distance."""
from verify import *
from collections import defaultdict
import math,zipfile,sys
ROOT=Path(__file__).resolve().parents[1]
def run(src):
    out=read(ROOT/'results/reference.csv');ids={a['image_id'] for a in out}
    reg={a['stem']:a for a in read(ROOT/'inputs/frames.csv')}
    lin={(a['stem'],int(a['src_line'])):a for a in read(ROOT/'inputs/source_lineage.csv') if a['stem'] in ids}
    risk={a['stem'] for a in read(ROOT/'inputs/pending.csv') if a['reason'] not in ('SUBTYPE_CONFLICT','TINY_NONVEHICLE','CENTER_ALTERNATIVES','TINY_BOX')}
    boxes=defaultdict(lambda:defaultdict(list));seen=set();lines=0
    for a in read(ROOT/'inputs/archives.csv'):
        p=src/a['file'];need(digest(p)==a['sha256'],'archive')
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                s=Path(n).stem
                if s not in ids or not n.endswith('.txt'):continue
                b=z.read(n);need(s not in seen and sha(b)==reg[s]['label_sha'],'TXT');seen.add(s)
                for j,l in enumerate(b.decode('utf-8-sig').splitlines(),1):
                    if not l.strip():continue
                    a=lin[s,j];lines+=1
                    need(l.split()==[a[k] for k in ['orig_id','cx','cy','width','height']],'lineage')
                    if l.split()[0]=='3':continue
                    x,y,w,h=map(float,l.split()[1:]);boxes[s][a['vehicle_rep_line']].append((1280*x,720*y,640*w,360*h))
    need(seen==ids and lines==len(lin),'source completeness')
    for a in out:
        s=a['image_id'];r,c=map(int,re.search(r'-r(\d)c(\d)$',a['id']).groups());x=(2*c+1)*320/3;y=90+180*r
        touch=hit=False
        for opts in boxes[s].values():
            allin=True
            for u,v,h,k in opts:
                px=min(u+h,max(x,u-h));py=min(v+k,max(y,v-k))
                touch|=math.hypot(x-px,y-py)<=57.6+1e-9
                allin&=(min(h,k)>=2 and math.hypot(x-u,y-v)<=57.6+1e-9)
            hit|=allin
        val='POSITIVE_CANDIDATE' if hit else 'UNRESOLVED' if touch or s in risk or not int(reg[s]['n']) else 'NEGATIVE_CANDIDATE'
        need(val==a['proxy'],a['id'])
    print('TXT verified',len(seen),'lines',lines,'region matches',len(out))
if __name__=='__main__':run(Path(sys.argv[1]))
