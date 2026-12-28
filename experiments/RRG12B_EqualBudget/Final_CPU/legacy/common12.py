"""Offline R2 archive readers. Never import or execute code from input ZIPs."""
from pathlib import Path as P
import csv,io,json,hashlib,math,os,zipfile
from collections import Counter,defaultdict
ROOT=P(__file__).resolve().parent
SOURCES=json.loads((ROOT/'archives.json').read_text(encoding='utf8'))
PROTOCOL=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
U,E='UAVDT','EVD4UAV'
DS=(U,E)
STATES=('positive','negative','unresolved')
ARMS=('D1','M1','ORIGINAL','M1_RISK_SV')
ACTIONS=('PASS','NONPASS','CONFIRM')
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    with p.open('x',encoding='utf8',newline='') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True);f.write('\n')
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p,rows,fields=None):
    rows=list(rows)
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def unique(rows,k='id',n=None):
    d={}
    for r in rows:
        i=r[k];need(i and i==i.strip() and i not in d,'missing, malformed or duplicate '+k);d[i]=r
    need(n is None or len(d)==n,f'{k}: expected {n}, found {len(d)}')
    return d
def zcsv(z,k):return list(csv.DictReader(io.TextIOWrapper(z.open(k),encoding='utf-8-sig',newline='')))
def lines(z,k):
    with z.open(k) as f:
        for s in f:yield json.loads(s)
def archive(d,k):
    name,h=SOURCES[k]
    files=[p/name for p in d if (p/name).is_file()]
    need(files,'Missing original archive '+name)
    file=files[0];need(fsha(file)==h,'ZIP SHA-256 mismatch '+name)
    z=zipfile.ZipFile(file);need(len(set(z.namelist()))==len(z.namelist()),'duplicate ZIP members')
    return z
def new(p):
    p.mkdir(mode=0o700,parents=True,exist_ok=False);return p
def manifest(p):
    listing=''.join(f'{fsha(q)}  {q.relative_to(p).as_posix()}\n' for q in sorted(p.rglob('*')) if q.is_file() and q!=p/'MANIFEST.sha256')
    with (p/'MANIFEST.sha256').open('x',encoding='utf8',newline='') as f:f.write(listing)
def verify(p):
    for s in (p/'MANIFEST.sha256').read_text(encoding='utf8').splitlines():
        h,x=s.split('  ',1);q=p/x
        need(q.resolve().is_relative_to(p.resolve()) and fsha(q)==h,'modified '+x)
def score(x):
    a=float(x);need(math.isfinite(a) and 0<=a<=float(PROTOCOL['B']['threshold']),'invalid D1 PASS score');return a
def pool(d,ds):
    # No reference, response or comparison columns enter the ranker.
    if ds==U:
        prefix='results/RRG05_UAVDT_Results/'
        with archive(d,'U5') as z:
            a=unique(zcsv(z,prefix+'predictions_no_labels.csv'),n=24000)
            f=unique(zcsv(z,prefix+'features_no_labels.csv'),n=13391)
            g=unique(zcsv(z,'execution_package/data/detector_features_pass_only.csv'),n=13391)
        aa={i:(r['d1_action'],r['M1_majority']) for i,r in a.items()}
    else:
        with archive(d,'E4') as z:
            a=unique(lines(z,'RISK_DECISIONS_9600.jsonl'),n=9600)
            f=unique(lines(z,'M1_FEATURES_PASS_ONLY.jsonl'),n=7007)
        with archive(d,'E3') as z:
            b=unique(lines(z,'work/results/EVD4UAV_SUPPLEMENTARY/C0_D1_PREDICTIONS.jsonl'),n=9600)
        need(a.keys()==b.keys() and all(a[i]['D1']==b[i]['action'] and a[i]['image_id']==b[i]['image_id'] for i in a),'E3-E4 mismatch')
        g={i:r for i,r in b.items() if r['action']=='PASS'}
        aa={i:(r['D1'],r['M1']) for i,r in a.items()}
    need(all(x in ACTIONS and y in ACTIONS and (x=='PASS' or x==y) for x,y in aa.values()),'state invariants')
    need(set(g)==set(f)=={i for i,(x,y) in aa.items() if x=='PASS'},'feature ID set mismatch')
    for i,r in f.items():
        need(score(r['score_d1'])==score(g[i]['score_d1'])==max(float(r['global_score']),float(r['local_score'])),'D1 score mismatch '+i)
    v={i:score(f[i]['score_d1']) for i in f if aa[i]==('PASS','PASS')}
    need(len(v)==PROTOCOL['B'][ds][0],'pool size')
    return v
def rank(v,k):
    need(0<k<=len(v),'invalid K')
    return [dict(rank=j,id=i,score_d1=repr(score(v[i]))) for j,i in enumerate(sorted(v,key=lambda i:(-score(v[i]),i))[:k],1)]
def freeze(d,p):
    new(p);book={'phase':'12B_BLIND_LOCK','inputs':{x:SOURCES[x] for x in ['U5','E3','E4']},'protocol_sha256':fsha(ROOT/'protocol.json'),'files':{}}
    for ds in DS:
        v=pool(d,ds);K=PROTOCOL['B'][ds][1];order=rank(v,K)
        table(p/(ds+'_pool.csv'),[dict(id=i,score_d1=repr(v[i])) for i in sorted(v)])
        table(p/(ds+'_order.csv'),order)
        cut=score(order[-1]['score_d1'])
        book[ds]=dict(K=K,pool=len(v),cutoff=repr(cut),at_cutoff=sum(x==cut for x in v.values()),at_cutoff_selected=sum(float(r['score_d1'])==cut for r in order))
    book['files']={s.name:fsha(s) for s in sorted(p.glob('*.csv'))};dump(p/'LOCK.json',book);manifest(p)
    print('LOCK',fsha(p/'LOCK.json'),book[U],book[E])
def locked(p):
    expected=(ROOT/'expected_lock.sha256').read_text().strip()
    need(fsha(p/'LOCK.json')==expected,'different selection lock')
    book=load(p/'LOCK.json')
    need(book['protocol_sha256']==fsha(ROOT/'protocol.json'),'changed protocol')
    for name,h in book['files'].items():need(fsha(p/name)==h,'lock mismatch '+name)
    out={}
    for ds in DS:
        n,k=PROTOCOL['B'][ds]
        v=unique(read(p/(ds+'_pool.csv')),n=n);order=read(p/(ds+'_order.csv'))
        need(rank({i:r['score_d1'] for i,r in v.items()},k)==[dict(rank=int(r['rank']),id=r['id'],score_d1=r['score_d1']) for r in order],'ordering')
        out[ds]=(v,order)
    return out
if __name__=='__main__':
    import sys
    os.umask(0o077)
    freeze([P(x) for x in sys.argv[2:]],P(sys.argv[1]))
