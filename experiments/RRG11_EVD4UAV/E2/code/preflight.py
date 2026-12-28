"""RRG-11E2 CPU-only projection of the original 400 JPEGs.
Custodian executes once; execution process receives projection only, not source ZIP.
No image labels, inference, model loading, training, HTTP or network calls.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math,os,re,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image,__version__ as PILLOW
from frozen.d1_views import crop_geometry
ROOT=Path(__file__).resolve().parents[1]
PANEL='EVD4UAV_SUPPLEMENTARY'
FRAME_FIELDS=('image_id','archive_member','image_name','width','height','size_bytes','file_sha256','rgb_sha256','source_prefix','frame_index','original_component')
QUERY_FIELDS=('id','image_id','row','col','cx','cy','radius','image_width','image_height')
def need(c,m):
 if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def lines(p,rows):
 with Path(p).open('x',encoding='utf-8') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
def readl(p):
 with Path(p).open(encoding='utf-8') as f:return [json.loads(l) for l in f if l.strip()]
def csvread(p,fields):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f);need(tuple(r.fieldnames or ())==fields,'unexpected fields (possible label contamination): '+Path(p).name);return list(r)
def unique(rows,k):
 d={r[k]:r for r in rows};need(len(d)==len(rows),'duplicate '+k);return d
def safe_file(p):
 return p.is_file() and not p.is_symlink()
def verify_package(root=ROOT):
 root=Path(root).resolve();p=root/'PACKAGE_SHA256SUMS';need(safe_file(p),'manifest absent')
 rows={}
 for l in p.read_text().splitlines():
  h,n=l.split('  ',1);rel=Path(n)
  need(not rel.is_absolute() and '..' not in rel.parts and n not in rows,'unsafe manifest')
  f=root/rel;need(f.resolve().is_relative_to(root) and safe_file(f) and fsha(f)==h,'package hash '+n);rows[n]=h
 # Never allow unexpected regular/symlink files. Python cache is not produced in provided commands (-B).
 actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() or p.is_symlink()}
 need(actual==set(rows)|{'PACKAGE_SHA256SUMS'},'unexpected/missing package files')
 return fsha(p)
def roster(root=ROOT):
 root=Path(root);spec=load(root/'contracts/PREFLIGHT_SPEC.json')
 fp=root/'roster/FRAMES_400.csv';qp=root/'roster/QUERIES_9600.csv'
 need(fsha(fp)==spec['projected_roster']['frames_sha256'] and fsha(qp)==spec['projected_roster']['queries_sha256'],'immutable roster')
 fr=csvread(fp,FRAME_FIELDS);q=csvread(qp,QUERY_FIELDS);by=unique(fr,'image_id');ix=unique(q,'id')
 need(len(fr)==400 and len(q)==9600 and len(ix)==9600,'panel count')
 need(len({r['image_name'] for r in fr})==400,'duplicate names')
 grid=defaultdict(set)
 for r in fr:
  name=r['image_id']+'.jpg'
  need(re.fullmatch(r'DJI_[0-9A-Za-z_]+',r['image_id']) and r['image_name']==name and r['archive_member']=='EVD4UAV/images/'+name,'source path')
  need((int(r['width']),int(r['height']))==(1920,1080),'native dimensions')
  need(all(re.fullmatch(r'[0-9a-f]{64}',r[n]) for n in ('file_sha256','rgb_sha256')),'bad digest')
 for x in q:
  f=by[x['image_id']];j=int(x['row']);k=int(x['col']);w=int(x['image_width']);h=int(x['image_height']);cx=float(x['cx']);cy=float(x['cy']);r=float(x['radius'])
  need((w,h)==(int(f['width']),int(f['height'])) and (j,k) in {(i,l) for i in range(4) for l in range(6)},'query bounds')
  need(x['id']==f['image_id']+f'-r{j}c{k}' and (cx,cy,r)==((k+.5)*w/6,(j+.5)*h/4,.08*min(w,h)),'query geometry changed')
  grid[x['image_id']].add((j,k))
  need(crop_geometry((w,h),(cx,cy,r))['circle_fully_visible'],'invalid D1 crop geometry')
 need(set(grid)==set(by) and all(len(v)==24 for v in grid.values()),'24 circles per native image')
 need([x['image_id'] for x in q[::24]]==[f['image_id'] for f in fr],'frozen image order')
 return spec,fr,q,by
def image_check(data,f):
 need(len(data)==int(f['size_bytes']) and sha(data)==f['file_sha256'],'file size/SHA mismatch '+f['image_id'])
 with Image.open(io.BytesIO(data)) as im:
  need(im.format=='JPEG' and im.mode=='RGB' and im.size==(1920,1080) and getattr(im,'n_frames',1)==1,'native JPEG required')
  im.load();need(sha(im.tobytes())==f['rgb_sha256'],'decoded RGB SHA mismatch '+f['image_id'])
def projection_rows(out,fr,q,by):
 # Original IDs are retained for the frozen routing tie break; groups are provenance metadata only.
 docs=[];ctx={}
 for x in q:
  f=by[x['image_id']];name=f['image_name'];w,h=int(f['width']),int(f['height'])
  r=dict(id=x['id'],panel=PANEL,split='supplementary_reference_only',image_id=f['image_id'],
         source_image_id='rgb-'+f['rgb_sha256'],image_name=name,image_path=str((out/'images'/name).resolve()),
         image_width=w,image_height=h,image_sha256=f['file_sha256'],image_rgb_sha256=f['rgb_sha256'],
         source_group_id=f['original_component'],source_sequence_id=f['source_prefix'],frame_id=int(f['frame_index']),
         row=int(x['row']),col=int(x['col']),cx=float(x['cx']),cy=float(x['cy']),radius=float(x['radius']),timestamp_seconds=None)
  docs.append(r)
  item=ctx.setdefault(name,dict(panel=PANEL,width=w,height=h,frame_id=r['frame_id'],sample_id=r['image_id'],source_sequence_id=r['source_sequence_id'],source_group_id=r['source_group_id'],image_sha256=r['image_sha256'],rgb_sha256=r['image_rgb_sha256'],query_circle_ids=[]))
  item['query_circle_ids'].append(r['id'])
 return docs,dict(policy_id=PANEL+'_ZERO_AREA_BOX_POLICY_V1',images=ctx)
def project(src,out,root=ROOT):
 spec,fr,q,by=roster(root)
 need(PILLOW=='13.0.0','Pillow version differs from original; stop without installing')
 src=Path(src);out=Path(out).resolve()
 need(src.name==spec['source_archive']['name'],'only named selected400 archive allowed')
 need(safe_file(src) and fsha(src)==spec['source_archive']['sha256'],'selected400 archive byte digest mismatch')
 need(not out.exists() and not out.is_symlink(),'refuse overwrite/reuse')
 out.mkdir(parents=True,mode=0o700);(out/'images').mkdir()
 # This is a new projection; only literal allowlisted JPEG entries are decoded.
 # Never extract or read the XML/TXT files and never copy the source archive.
 with zipfile.ZipFile(src) as z:
  need(len(z.namelist())==len(set(z.namelist())),'duplicate ZIP member')
  for f in fr:
   data=z.read(f['archive_member']);image_check(data,f)
   with (out/'images'/f['image_name']).open('xb') as dest:dest.write(data)
 docs,ctx=projection_rows(out,fr,q,by)
 lines(out/'D1_MANIFEST.jsonl',docs);lines(out/'names.jsonl',[dict(image=f['image_name']) for f in fr]);dump(out/'context.json',ctx)
 receipt=dict(status='PROJECTED_400_NATIVE_IMAGES_9600_QUERIES_PREFLIGHT_ONLY',file_count=400,region_count=9600,
              decoded_rgb_verified=400,read_members=400,annotation_members_read=0,
              d1_manifest_sha256=fsha(out/'D1_MANIFEST.jsonl'),names_sha256=fsha(out/'names.jsonl'),context_sha256=fsha(out/'context.json'),
              frames_sha256=spec['projected_roster']['frames_sha256'],queries_sha256=spec['projected_roster']['queries_sha256'],
              duplicate_file_hash_count=400-len({f['file_sha256'] for f in fr}),duplicate_RGB_hash_count=400-len({f['rgb_sha256'] for f in fr}),
              gpu_calls=0,detector_calls=0,vlm_calls=0,formal_GT_lock=False,task_lock=False,inference_authorized=False)
 dump(out/'PROJECTION_RECEIPT.json',receipt)
 return receipt
def verify_projection(out,root=ROOT,verify_pixels=True):
 out=Path(out).resolve();spec,fr,q,by=roster(root)
 allow={'D1_MANIFEST.jsonl','names.jsonl','context.json','PROJECTION_RECEIPT.json'}|{'images/'+f['image_name'] for f in fr}
 actual={p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() or p.is_symlink()}
 need(actual==allow and all(safe_file(out/n) for n in allow),'projection extra/missing/symlink paths')
 need(not (out/'images').is_symlink(),'unexpected image link')
 if verify_pixels:
  for f in fr:image_check((out/'images'/f['image_name']).read_bytes(),f)
 rec=load(out/'PROJECTION_RECEIPT.json')
 docs,ctx=projection_rows(out,fr,q,by)
 need(rec['inference_authorized'] is False and rec['task_lock'] is False,'unexpected authorization')
 need(rec['frames_sha256']==spec['projected_roster']['frames_sha256'] and rec['queries_sha256']==spec['projected_roster']['queries_sha256'],'receipt roster')
 need(fsha(out/'D1_MANIFEST.jsonl')==rec['d1_manifest_sha256'] and docs==readl(out/'D1_MANIFEST.jsonl'),'manifest changed or foreign path')
 need(fsha(out/'context.json')==rec['context_sha256'] and ctx==load(out/'context.json'),'audit context changed')
 need(fsha(out/'names.jsonl')==rec['names_sha256'] and readl(out/'names.jsonl')==[{'image':f['image_name']} for f in fr],'names changed')
 return dict(status='PROJECTION_ALLOWLIST_PASS',files=len(allow),native_RGB_checked=400 if verify_pixels else 0,regions=9600,unexpected_files=0,annotation_files=0,inference_authorized=False)
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--source',type=Path);a.add_argument('--out',type=Path,required=True);a.add_argument('--verify-only',action='store_true');x=a.parse_args()
 verify_package()
 if x.verify_only:
  need(x.source is None,'no archive needed by blind executor');r=verify_projection(x.out)
 else:
  need(x.source is not None,'custodian archive is required');r=project(x.source,x.out)
 print(json.dumps(r,indent=2,ensure_ascii=False))
