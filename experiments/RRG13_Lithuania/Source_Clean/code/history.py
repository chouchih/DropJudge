"""Optional: reconstruct only the historical fingerprint index from A6 and HazyDet train manifests."""
from pathlib import Path
import sys,zipfile,hashlib,csv,gzip,io,collections,json
def sha(x):return hashlib.sha256(x).hexdigest()
def build(root,dest):
 root=Path(root); dest=Path(dest); dest.mkdir(exist_ok=True,parents=True)
 files={};registry=[];log=[]
 for f in ('DropJudge_RRG10R_A6_ExistingAssets_Results_20261223.zip','DropJudge_HazyDet_QualityGate_Results.zip'):
  p=root/f
  with p.open('rb') as r: h=hashlib.file_digest(r,'sha256').hexdigest()
  if h!=Path(str(p)+'.sha256').read_text().split()[0]: raise ValueError(f)
  files[f]=h
 src,hz=(zipfile.ZipFile(root/f) for f in files)
 h=zipfile.ZipFile(io.BytesIO(src.read('delivery/RRG10H_existing_result/DropJudge_RRG10H_UAVDT_HistoryAudit_Results.zip')))
 sub=zipfile.ZipFile(io.BytesIO(src.read('delivery/DropJudge_RRG10R_A6_SourcePackage_20261223.zip')))
 def get(z,n):
  b=z.read(n);log.append((n,sha(b)));return list(csv.DictReader(io.StringIO((gzip.decompress(b) if n.endswith('.gz') else b).decode('utf-8-sig'))))
 known=get(h,'HISTORY_REGISTRY_USED.csv.gz')
 prev={(v['file_sha256'],v['rgb_sha256']) for v in known if v['dataset']=='UAVDT'}
 for ds,rr in [('UAVDT',get(h,'FULL_FRAME_SIGNATURES.csv.gz')),('STVD',[v for v in known if v['dataset']=='STVD']),('EVD4UAV',get(sub,'inputs/EVD_IMAGE_AUDIT.csv')),('RoadV6',get(sub,'inputs/ROAD_IMAGE_AUDIT.csv')),('HazyDet_train',get(hz,'audit/TRAIN_IMAGE_MANIFEST.csv'))]:
  print(ds,len(rr))
  for i,v in enumerate(rr):
   if ds=='HazyDet_train' and v['split']!='train':raise ValueError('split')
   f,r=v['file_sha256'],v['rgb_sha256']
   if len(f)!=64 or len(r)!=64:raise ValueError(v)
   registry.append(dict(dataset=ds,key=v.get('image_id') or v.get('member'),file_sha=f,rgb_sha=r,dh=v.get('dhash64',''),dataset_role='historical_1000' if ds=='UAVDT' and (f,r) in prev else 'reference'))
 if len(prev)!=1000 or sum(v['dataset_role']=='historical_1000' for v in registry)!=1000:raise ValueError('history overlap')
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(registry[0]));w.writeheader();w.writerows(registry)
 (dest/'index.csv.gz').write_bytes(gzip.compress(s.getvalue().encode(),mtime=0))
 (dest/'reference.json').write_text(json.dumps(dict(archives=files,members=log,counts=collections.Counter(v['dataset'] for v in registry),index_csv_sha256=sha(s.getvalue().encode())),indent=2))
if __name__=='__main__':build(*sys.argv[1:])
