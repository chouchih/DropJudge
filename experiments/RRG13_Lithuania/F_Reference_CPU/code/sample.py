"""Image-only sampling. Never loads a TXT or a label count."""
from pathlib import Path
from collections import defaultdict,Counter
from bisect import bisect_right
import re,sys,shutil,zipfile
from verify import digest,need,read,dump,save,grid,sha,rgb,manifest
ROOT=Path(__file__).resolve().parents[1]
def spread(xs,k,gap=10):
    # DP over sorted indices; ties choose lexicographically earliest entire vector.
    xs=sorted(xs);n=len(xs);prev=[(0,())]*(n+1)
    for j in range(k):
        target=2*k*xs[0]+(2*j+1)*(xs[-1]-xs[0])
        now=[None]
        for i,x in enumerate(xs):
            best=now[-1];a=prev[bisect_right(xs,x-gap,0,i)]
            if a is not None:
                b=(a[0]+abs(2*k*x-target),a[1]+(x,))
                if best is None or b<best:best=b
            now.append(best)
        prev=now
    need(prev[-1] is not None,'spacing infeasible')
    return prev[-1][1]
def run(src,d):
    files={};views=defaultdict(list)
    for r in read(ROOT/'inputs/archives.csv'):
        p=src/r['file'];need(digest(p)==r['sha256'],'part SHA')
        z=zipfile.ZipFile(p)
        for member in z.namelist():
            if not member.endswith('.jpg'):continue
            s=Path(member).stem;need(s not in files and re.fullmatch('L[1-7][0-9]{4}_frame_[0-9]{4}',s),'bad or duplicate stem')
            files[s]=(z,member);views[s[:6]].append(int(s[-4:]))
    need(len(files)==3717 and len(views)==13,'universe')
    counts=Counter(k[:2] for k in views)
    names=[]
    for v,xs in sorted(views.items()):
        k,m=divmod(60,counts[v[:2]]);need(not m,'view quota')
        names.extend(f'{v}_frame_{x:04d}' for x in spread(xs,k))
    need(len(set(names))==len(names)==420,'roster')
    d.mkdir();(d/'images').mkdir()
    dump(d/'QUERIES.csv',grid(names));frames=[]
    for s in names:
        z,n=files[s];b=z.read(n);(d/'images'/(s+'.jpg')).write_bytes(b)
        frames.append(dict(image_id=s,image_name=s+'.jpg',group_hint=s[:2],prefix=s[:6],frame_number=int(s[-4:]),file_sha256=sha(b),rgb_sha256=rgb(b),width=1280,height=720))
    dump(d/'FRAMES.csv',frames)
    save(d/'PANEL_LOCK.json',dict(sample_sha256=digest(Path(__file__)),archives_csv=digest(ROOT/'inputs/archives.csv'),queries=digest(d/'QUERIES.csv'),frames=digest(d/'FRAMES.csv'),n=420,regions=10080,per_group=60,min_frame_index_gap=10,mode='CPU_ONLY_NO_INFERENCE'))
    shutil.copyfile(ROOT/'code/verify.py',d/'verify.py');shutil.copyfile(ROOT/'code/BLIND.txt',d/'README.txt')
    (d/'MANIFEST.sha256').write_text(manifest(d))
    print('panel',digest(d/'MANIFEST.sha256'))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
