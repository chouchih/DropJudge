"""Offline preflight: immutable Train reference, pixel provenance and official GT diagnostics."""
from __future__ import annotations
import json, os, math, csv
from pathlib import Path
from collections import Counter
import PIL, cv2, numpy as np
from PIL import Image
from .core import *

ROOT=Path(__file__).resolve().parents[1]
def code_identity():
    files=sorted(list((ROOT/'code3').glob('*.py'))+[ROOT/'run_code3.py'])
    return digest({str(p.relative_to(ROOT)):sha_file(p) for p in files})
def write_json(path,x):
    path=Path(path); tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(tmp,path)
def write_rows(path,rows): Path(path).write_text(''.join(canonical(r)+'\n' for r in rows))
def load_reference():
    path=ROOT/'reference/TRAIN_REFERENCE.jsonl'
    if sha_file(path)!=TRAIN_SHA or sha_file(ROOT/'reference/QSVR_V3_FROZEN_ROUTER.json')!=ROUTER_SHA: raise ValueError('frozen reference hash mismatch')
    rows=read_rows(path)
    if len(rows)!=1524 or len({r['id'] for r in rows})!=1524 or any(r['split']!='train' for r in rows): raise ValueError('train scope mismatch')
    if Counter(r['label'] for r in rows)!={0:762,1:762} or len({r['group_id'] for r in rows})!=60 or sum(r['d1_action']=='PASS' for r in rows)!=724 or sum(r['router_selected'] for r in rows)!=150: raise ValueError('train contract mismatch')
    return rows

def inside_path(root,name):
    if Path(name).name!=name: raise ValueError('unsafe asset name')
    p=(root/name).resolve();
    if not p.is_relative_to(root.resolve()) or not p.is_file(): raise ValueError('missing/escaped asset '+name)
    return p

def gt_rows(path,W,H):
    """Official VisDrone DET x,y,w,h,score,category,truncation,occlusion.
    Do not regenerate frozen labels. Ignored/other/zero-area are audit-only.
    Strict unknown or malformed input blocks. Preserve unclipped raw coordinates.
    """
    out=[]
    for line_no,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        values=line.strip().rstrip(',').split(',')
        if len(values)!=8: raise ValueError(f'{path.name}:{line_no}: expected 8 fields')
        x,y,w,h,score,cat,trunc,occ=map(int,values)
        if min(w,h)<0 or cat not in range(12) or score not in (0,1) or trunc not in (0,1,2) or occ not in (0,1,2): raise ValueError(f'{path.name}:{line_no}: unsupported official GT value')
        b=[x,y,x+w,y+h];clipped=[max(0,x),max(0,y),min(W,x+w),min(H,y+h)]
        valid=score==1 and cat in DETECTOR_CLASS and clipped[2]>clipped[0] and clipped[3]>clipped[1]
        out.append({'gt_id':f'{path.stem}:{line_no}','raw_xyxy':b,'xyxy':clipped,'class_id':cat,'label':DETECTOR_CLASS.get(cat),'score':score,'truncation':trunc,'occlusion':occ,'valid':valid})
    return out

def gt_for_query(gt,q):
    valid=[b for b in gt if b['valid'] and intersects(b['xyxy'],q)]
    ignored=[b for b in gt if not b['valid'] and b['xyxy'][2]>b['xyxy'][0] and b['xyxy'][3]>b['xyxy'][1] and intersects(b['xyxy'],q)]
    return {'overlap_gt':valid,'ignored_overlap':ignored,'vehicle_overlap':any(b['label'] in VEHICLES for b in valid),'person_overlap':any(b['label']=='person' for b in valid)}

def prepare(images_root,annotations_root,run):
    images_root,annotations_root,run=map(Path,(images_root,annotations_root,run)); rows=load_reference()
    if run.exists(): raise FileExistsError('new run directory required')
    run.mkdir(parents=True);(run/'views').mkdir();(run/'records').mkdir()
    items=[]; gt_records=[]; assets={}; current=None; im=None; ann=None
    # Source image order, not label order; labels only copied to separate offline GT audit.
    for r in sorted(rows,key=lambda z:(z['image_name'],z['id'])):
        name=r['image_name'];q=[r['cx'],r['cy'],r['r']]
        if name!=current:
            src=inside_path(images_root,name); ap=inside_path(annotations_root,Path(name).stem+'.txt')
            if sha_file(src)!=r['image_sha256']: raise ValueError('image file identity mismatch '+name)
            with Image.open(src) as f: im=f.convert('RGB')
            if im.size!=(r['width'],r['height']) or rgb_sha(im)!=r['image_rgb_sha256']: raise ValueError('decoded RGB identity mismatch '+name)
            ann=gt_rows(ap,*im.size);assets[name]={'image_sha256':sha_file(src),'gt_sha256':sha_file(ap),'image_size':list(im.size),'gt_rows':len(ann)};current=name
        if assets[name]['image_sha256']!=r['image_sha256'] or im.size!=(r['width'],r['height']) or rgb_sha(im)!=r['image_rgb_sha256']: raise ValueError('reference image mismatch')
        gt_records.append({'id':r['id'],'official_gt_sha256':assets[name]['gt_sha256'],**gt_for_query(ann,q)})
        if r['d1_action']!='PASS': continue
        vs={}
        for key,(data,meta) in render(im,q).items():
            fp=run/'views'/ (meta['sha256']+'.jpg')
            if not fp.exists(): fp.write_bytes(data)
            if sha_file(fp)!=meta['sha256']:raise ValueError('view cache hash mismatch')
            vs[key]=meta
        # Only label-blind inputs are carried to model runners.
        items.append({'id':r['id'],'image_sha256':r['image_sha256'],'q':q,'views':vs})
    items.sort(key=lambda x:x['id']);gt_records.sort(key=lambda x:x['id']);write_rows(run/'PLAN.jsonl',items);write_rows(run/'GT_DIAGNOSTICS.jsonl',gt_records);write_json(run/'ASSETS.json',assets)
    prompts={a:{'prompt':prompt(a),'schema':schema(a)} for a in ARMS};write_json(run/'PROMPTS.json',prompts)
    det_shas={v['sha256'] for item in items for v in item['views'].values()}; ref_by={r['id']:r for r in rows};g={r['id']:r for r in gt_records}
    status={'status':'CPU_PREFLIGHT_READY_FOR_REVIEW','version':VERSION,'code_sha':code_identity(),'train_sha':TRAIN_SHA,'router_sha':ROUTER_SHA,'plan_sha':sha_file(run/'PLAN.jsonl'),'gt_sha':sha_file(run/'GT_DIAGNOSTICS.jsonl'),'asset_sha':sha_file(run/'ASSETS.json'),'prompts_sha':sha_file(run/'PROMPTS.json'),'n_queries':len(items),'vlm_requests':len(items)*4,'detector_unique_jpegs':len(det_shas),'detector_view_associations':len(items)*6,'num_source_images':len(assets),'raw_and_enh_geometry_identical':True,'clahe':CLAHE,'versions':{'pillow':PIL.__version__,'opencv':cv2.__version__,'numpy':np.__version__},'gt_label_disagreement_count':sum(bool(g[r['id']]['overlap_gt'])!=bool(r['label']) for r in rows),'vehicle_overlap_frozen_unsafe':sum(r['label']==1 and g[r['id']]['vehicle_overlap'] for r in rows),'vehicle_overlap_d1_misses':sum(r['label']==1 and r['d1_action']=='PASS' and g[r['id']]['vehicle_overlap'] for r in rows),'gt_source_note':'official annotation root supplied by CC; source archive/license and hash provenance require review. No frozen labels overwritten.'}
    write_json(run/'PREFLIGHT.json',status);return status

def load_plan(run,*,verify_images=False):
    run=Path(run);p=strict_load((run/'PREFLIGHT.json').read_text());rows=load_reference()
    if p['status']!='CPU_PREFLIGHT_READY_FOR_REVIEW' or p['train_sha']!=TRAIN_SHA or p['router_sha']!=ROUTER_SHA or p['code_sha']!=code_identity(): raise ValueError('wrong preflight')
    for f,k in [('PLAN.jsonl','plan_sha'),('GT_DIAGNOSTICS.jsonl','gt_sha'),('ASSETS.json','asset_sha'),('PROMPTS.json','prompts_sha')]:
        if sha_file(run/f)!=p[k]: raise ValueError('preflight artifact changed '+f)
    if strict_load((run/'PROMPTS.json').read_text())!={a:{'prompt':prompt(a),'schema':schema(a)} for a in ARMS}:raise ValueError('prompt contract changed')
    plan=read_rows(run/'PLAN.jsonl'); expected={r['id']:r for r in rows if r['d1_action']=='PASS'}
    if len(plan)!=724 or {x['id'] for x in plan}!=set(expected):raise ValueError('plan must be exact frozen D1 pass set')
    verified=set()
    for x in plan:
        r=expected[x['id']]
        if set(x)!={'id','image_sha256','q','views'} or x['image_sha256']!=r['image_sha256'] or x['q']!=[r['cx'],r['cy'],r['r']] or set(x['views'])!={'overview_marked','overview_clean','local_raw_marked','local_raw_clean','local_enh_marked','local_enh_clean'}: raise ValueError('query identity mismatch')
        for key,v in x['views'].items():
            sha=v['sha256'];
            if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('view identity malformed')
            if verify_images and sha not in verified:
                if sha_file(run/'views'/(sha+'.jpg'))!=sha:raise ValueError('view changed')
                verified.add(sha)
        for m in ('marked','clean'):
            a,b=x['views']['local_raw_'+m],x['views']['local_enh_'+m]
            if a['source_window']!=b['source_window'] or a['size']!=b['size']:raise ValueError('geometry changed')
    return p,plan,rows
