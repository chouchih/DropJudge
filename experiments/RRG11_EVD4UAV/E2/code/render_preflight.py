"""Synthetic CPU-only validation of original RRG09 raw views and request builder.
Exact historical source temporarily staged; no run/infer/health/network calls.
"""
import argparse,ast,hashlib,io,json,math,sys,tempfile,shutil,importlib.util
from pathlib import Path
from PIL import Image,__version__ as PILLOW
from preflight import ROOT,need,verify_package,sha,roster
def load_raw_view():
 source=ROOT/'archived/rrg09_repaired.py.source';tree=ast.parse(source.read_text())
 f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='raw_views')
 ns={'math':math,'io':io,'require':need}
 exec(compile(ast.Module(body=[f],type_ignores=[]),str(source),'exec'),ns)
 return ns['raw_views']
def synthetic_image():
 # Fixture only: deterministic RGB gradient, not target data or detector output.
 import numpy as np
 w,h=1920,1080
 x=np.arange(w,dtype=np.uint16)[None,:];y=np.arange(h,dtype=np.uint16)[:,None]
 a=np.stack(((x+y)%256,(3*x+y)%256,(x+5*y)%256),axis=-1).astype('uint8')
 return Image.fromarray(a,'RGB')
def raw_only():
 need(PILLOW=='13.0.0','Pillow mismatch')
 im=synthetic_image();raw=load_raw_view();results=[]
 for i in range(4):
  for j in range(6):
   q=((j+.5)*1920/6,(i+.5)*1080/4,86.4);b=raw(im,q)
   need(len(b)==2 and all(isinstance(x,bytes) and len(x)>0 for x in b),'two JPEG fixtures')
   results.append({'row':i,'col':j,'overview_sha':sha(b[0]),'local_sha':sha(b[1])})
 return dict(status='SYNTHETIC_RAW_VIEW_CPU_PASS_NOT_FULL_REFERENCE_EQUIVALENCE',fixtures=24,results=results,detector_calls=0,vlm_calls=0)
def full_compare():
 import cv2
 need(cv2.__version__=='5.0.0','historical OpenCV mismatch')
 need(PILLOW=='13.0.0','historical Pillow mismatch')
 with tempfile.TemporaryDirectory(prefix='e2_synthetic_only_') as tmp:
  p=Path(tmp);(p/'frozen').mkdir();(p/'views').mkdir()
  for s in (ROOT/'archived/rrg09_frozen').rglob('*.source'):
   d=p/'frozen'/str(s.relative_to(ROOT/'archived/rrg09_frozen')).removesuffix('.source');d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(s,d)
  shutil.copyfile(ROOT/'archived/rrg09_repaired.py.source',p/'rrg09.py')
  shutil.copyfile(ROOT/'contracts/FROZEN_S_CONTRACT.json',p/'frozen/FROZEN_S_CONTRACT.json')
  s=importlib.util.spec_from_file_location('rrg09_cpu_fixture',p/'rrg09.py');mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)
  im=synthetic_image()
  for i in range(4):
   for j in range(6):
    q=((j+.5)*1920/6,(i+.5)*1080/4,86.4);req,digs=mod.historical_exact(im,q,p/'views')
    need(len(digs)==2 and req['model']=='qwen3vl_8b' and req['temperature']==0 and req['max_tokens']==1024,'request mismatch')
 return dict(status='FULL_HISTORICAL_RENDER_REQUEST_CPU_EQUIVALENCE_SYNTHETIC_PASS',fixtures=24,detector_calls=0,vlm_calls=0)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--full-historical',action='store_true');args=a.parse_args();verify_package();print(json.dumps(full_compare() if args.full_historical else raw_only(),indent=2))
