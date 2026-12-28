"""RRG-12B. Offline image and request digest checks. No client, server or inference."""
import sys,os,argparse,zipfile,io,hashlib,json,re,csv
from pathlib import Path as P
from collections import Counter,defaultdict
from contextlib import nullcontext
ROOT=P(__file__).resolve().parent
LOCK='1bbee8e0bbf09923e7affbdfe20d12ac66bbeec32b160038eb14135acc07b902'
def need(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def verify():
    p=ROOT/'DATA.sha256';need(sha(p.read_bytes())==LOCK,'modified data manifest')
    for r in p.read_text().splitlines():
        expected,key=r.split('  ',1)
        need(sha((ROOT/key).read_bytes())==expected,'modified '+key)
verify()
from data.render import views,payload,digest
CFG=json.loads((ROOT/'data/protocol.json').read_bytes())
SPECS={'UAVDT':(519,364,315,2299,1024,540,43.2),'EVD4UAV':(323,204,152,890,1920,1080,86.4)}
def parse(ds,key):
    m=re.fullmatch(r'(.+)-r([0-3])c([0-5])',key);need(m,'invalid region identifier')
    fid,i,j=m.groups();w,h,r=SPECS[ds][-3:]
    return fid,((int(j)+.5)*w/6,(int(i)+.5)*h/4,r)
def read(ds,which,cols):
    with (ROOT/'data'/(ds+'_'+which+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
        need(rows and all(list(i)==cols.split() for i in rows),'schema drift')
        return rows
def plan(ds):
    n,nf,nc,k,w,h,_=SPECS[ds]
    pending=read(ds,'pending','rank id')
    controls=read(ds,'controls','id overview local payload')
    images=read(ds,'frames','image_id member file_sha256 rgb_sha256 width height')
    ranks=[int(i['rank']) for i in pending]
    need(0<min(ranks)<=max(ranks)<=k and ranks==sorted(set(ranks)) and len(ranks)==n,'ranks')
    need(len(controls)==nc and len({i['id'] for i in pending+controls})==n+nc,'leak or duplicate control')
    frames={r['image_id']:r for r in images}
    need(len(frames)==len(images)==nf and all((int(f['width']),int(f['height']))==(w,h) for f in images),'frames')
    need({parse(ds,t['id'])[0] for t in pending}==set(frames),'coverage')
    group=defaultdict(list)
    for i in controls+pending:
        fid,q=parse(ds,i['id']);need(fid in frames,'ID')
        group[fid].append((i,q))
    return frames,group
def obtain(source,z,info,counts):
    m=info['member'];fid=info['image_id']
    names=[m,fid+'.jpg',m.split('/',1)[-1]]
    if z is not None:
        keys=[key for key in dict.fromkeys(names) if counts[key]]
        need(keys and all(counts[key]==1 and z.getinfo(key).file_size<=30000000 for key in keys),'absent, large or duplicate '+fid)
        hits=[z.read(key) for key in keys]
    else:
        hits=[]
        for name in dict.fromkeys(names):
            f=(source/name).resolve()
            if f.is_file():
                need(f.is_relative_to(source) and f.stat().st_size<=30000000,'path or size')
                hits.append(f.read_bytes())
    need(hits and all(sha(d)==info['file_sha256'] for d in hits),'missing or conflicting image '+fid)
    return hits[0]
def pixel(data,row):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as raw:
        need(raw.size==(int(row['width']),int(row['height'])),'size')
        im=raw.convert('RGB')
    need(sha(im.tobytes())==row['rgb_sha256'],'RGB mismatch '+row['image_id'])
    return im
def process(ds,source,out):
    frames,group=plan(ds)
    n,nf,nc=SPECS[ds][:3]
    info=dict(dataset=ds,tasks=n,unique_frames=nf,controls=nc,model_calls=0,download=0,prepared=0,status='PLAN_ONLY')
    if not source:return info
    import PIL
    need(PIL.__version__=='13.0.0','use existing Pillow 13.0.0 environment')
    src=source.resolve(strict=True);results=[];checked=0
    with (zipfile.ZipFile(src) if src.is_file() else nullcontext(None)) as z:
        counts=Counter(z.namelist()) if z else None
        for key,r in sorted(frames.items()):
            im=pixel(obtain(src,z,r,counts),r)
            for t,coords in group[key]:
                b=views(im,coords)
                dig=dict(overview=sha(b[0]),local=sha(b[1]),payload=digest(payload(b,CFG)))
                if 'rank' not in t:
                    need(all(dig[a]==t[a] for a in dig),'control differs '+t['id']);checked+=1
                else:results.append(dict(rank=int(t['rank']),id=t['id'],**dig))
    need(len(results)==n and checked==nc,'incomplete')
    body=''.join(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n' for row in sorted(results,key=lambda t:t['rank'])).encode()
    (out/(ds+'_prepared.jsonl')).write_bytes(body)
    info.update(status='CPU_VERIFIED_NO_INFERENCE',prepared=n,images_verified=nf,controls_verified=checked,prepared_sha256=sha(body),pillow=PIL.__version__)
    return info
def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--uavdt',type=P);p.add_argument('--evd',type=P);p.add_argument('--out',type=P,required=True)
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False)
    def save(n,info):(out/n).write_text(json.dumps(info,indent=2,ensure_ascii=False,sort_keys=True)+'\n',encoding='utf-8')
    try:
        summary={ds:process(ds,path,out) for ds,path in [('UAVDT',a.uavdt),('EVD4UAV',a.evd)]}
        summary.update(data_lock=LOCK,ranking_lock=CFG['prior_lock'],model_calls=0,prepared_total=sum(row['prepared'] for row in summary.values()))
        save('SUMMARY.json',summary);print(json.dumps(summary,indent=2))
    except Exception as er:
        save('BLOCKED.json',dict(error=str(er),calls=0));raise
if __name__=='__main__':main()
