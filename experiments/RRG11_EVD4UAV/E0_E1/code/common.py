from pathlib import Path,PurePosixPath
import csv,json,hashlib,re
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/'reference'
HEX=re.compile(r'^[0-9a-f]{64}$')
DH=re.compile(r'^[0-9a-f]{16}$')
SEED='DropJudge|RRG11E|20261224|400|v1'
def require(b,m):
    if not b:raise ValueError(m)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def key(*a):return hashlib.sha256('|'.join(map(str,(SEED,*a))).encode()).hexdigest()
def readcsv(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields):
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def dump(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def unique(rs,k):
    d={r[k]:r for r in rs};require(len(d)==len(rs),'duplicate '+k);return d
def confined(root,rel):
    q=PurePosixPath(rel)
    require(rel and str(q)==rel and not q.is_absolute() and '..' not in q.parts and '\\' not in rel and ':' not in rel,'unsafe path')
    p=Path(root).joinpath(*q.parts).resolve()
    require(p.is_relative_to(Path(root).resolve()),'path escape');return p
def verify_reference():
    for r in load(REF/'PROVENANCE.json'):
        require(sha(REF.parent/r['bundled'])==r['bundled_sha256'],'reference identity mismatch: '+r['bundled'])
def zero():
    return dict(gpu_calls=0,detector_calls=0,vlm_calls=0,training_calls=0,fit_calls=0,paid_api_calls=0,hazydet_sealed_test_reads=0,inference_authorized=False)
