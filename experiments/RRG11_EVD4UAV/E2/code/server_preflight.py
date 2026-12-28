"""Read-only server identity and isolation preflight. No imports of torch,
ultralytics or vLLM, no weight loading, network service, inference or approval.
All model file checks are streamed byte hashes; failures are logged and stop.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from preflight import ROOT,need,fsha,load,dump,verify_package,verify_projection,safe_file
from render_preflight import full_compare
def run(cmd,timeout=60):
 p=subprocess.run([str(c) for c in cmd],check=True,capture_output=True,text=True,timeout=timeout)
 return p.stdout
def version_check(p):
 need(Path(p).is_file(),'interpreter missing')
 code="import importlib.metadata as m,json,sys; import PIL, numpy, cv2; print(json.dumps({'python':sys.version.split()[0],'Pillow':PIL.__version__,'numpy':numpy.__version__,'opencv':cv2.__version__,**{k:m.version(k).split('+')[0] for k in ('torch','ultralytics','vllm')}}))"
 v=json.loads(run([p,'-B','-c',code]))
 expect={'Pillow':'13.0.0','numpy':'2.3.5','opencv':'5.0.0','torch':'2.9.0','ultralytics':'8.4.203','vllm':'0.12.0'}
 need(all(v.get(k)==x for k,x in expect.items()),'runtime mismatch '+str(v))
 return v
def model_hashes(d1,qwen):
 d=load(ROOT/'contracts/D1_SUCCESSFUL_IDENTITY.json');o=load(ROOT/'contracts/OFFICIAL_MODEL_METADATA.json');s=load(ROOT/'contracts/QWEN_SUCCESSFUL_RUN_IDENTITY.json')
 d1=Path(d1);qwen=Path(qwen)
 need(d1.is_file() and fsha(d1)==d['weight_sha'],'D1 weight byte mismatch')
 need(o['resolved_revision']==s['revision']=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b' and set(o['files'])==set(s['files']),'Qwen identity manifest mismatch')
 verified={}
 for n,m in sorted(o['files'].items()):
  need(Path(n).name==n,'bad file name')
  p=qwen/n;need(p.is_file() and p.stat().st_size==m['size_bytes'],'Qwen file absent/size mismatch '+n)
  h=fsha(p);need(h==s['files'][n]['sha256'],'successful-run bytes differ '+n)
  if m['official_lfs_sha256']:need(h==m['official_lfs_sha256'],'Qwen shard SHA differs '+n)
  else:
   b=p.read_bytes();git=hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
   need(git==m['official_git_blob_oid'],'support file Git identity mismatch '+n)
  verified[n]={'sha256':h,'size_bytes':m['size_bytes']}
 shards={n for n in verified if n.endswith('.safetensors')}
 need(len(shards)==4 and set(load(qwen/'model.safetensors.index.json')['weight_map'].values())==shards,'shard index mismatch')
 need({p.name for p in qwen.glob('*.safetensors')}==shards,'unexpected additional weights')
 need('Qwen3VLForConditionalGeneration' in load(qwen/'config.json')['architectures'],'architecture mismatch')
 need(not any((qwen/n).exists() for n in ('adapter_config.json','adapter_model.safetensors','pytorch_model.bin','chat_template.jinja','processor_config.json','model.bin')),'alternate model artifact')
 return {'D1_sha256':d['weight_sha'],'Qwen_revision':s['revision'],'Qwen_files':verified,'bytes':sum(m['size_bytes'] for m in verified.values())}
def dependencies(code2,p1):
 d=load(ROOT/'contracts/D1_SUCCESSFUL_IDENTITY.json');actual={}
 for old,h in d['dependencies'].items():
  if old.endswith('/dropjudge_code2/views.py'):p=Path(code2)/'dropjudge_code2/views.py'
  else:p=Path(p1)/'plateau'/Path(old).name
  need(p.is_file() and fsha(p)==h,'dependency byte mismatch '+str(p));actual[Path(old).name]=h
 return actual
def boundary(private):
 # Only inspect permissions, never open target annotation/reference files.
 # A root worker with apparent absence/unreadability is not treated as verified.
 need(len(private)>=2,'both original archive and research reference path required')
 checks=[]
 for p in private:
  p=Path(p)
  readable=os.access(p,os.R_OK)
  checks.append({'path':str(p),'exists_visible':p.exists(),'read_access':readable})
 return dict(status='FENCE_READ_CHECK_ONLY_NEEDS_CUSTODIAN_ATTESTATION' if os.geteuid()!=0 and not any(x['read_access'] for x in checks) else 'BOUNDARY_NOT_DEMONSTRATED',euid=os.geteuid(),checks=checks,formal_blind_certification=False)
def main(a):
 out=Path(a.out);need(not out.exists(),'refuse overwrite');out.mkdir(parents=True,mode=0o700)
 result={}
 def gate(name,fn):
  try:result[name]={'status':'PASS','evidence':fn()}
  except Exception as e:result[name]={'status':'BLOCKED','error':str(e)[:800]}
 gate('execution_package',verify_package)
 if result['execution_package']['status']!='PASS':
  dump(out/'SERVER_PREFLIGHT.json',dict(status='BLOCKED_PACKAGE',gates=result,inference_authorized=False));raise SystemExit(2)
 gate('blind_projection',lambda:verify_projection(a.blind))
 gate('existing_runtime',lambda:version_check(a.python))
 gate('weight_bytes',lambda:model_hashes(a.d1_weight,a.qwen_dir))
 gate('existing_dependencies',lambda:dependencies(a.code2_root,a.p1_root))
 # Historical equivalence inside the verified original interpreter, zero real image or model requests.
 gate('historical_renderer_synthetic',lambda:json.loads(run([a.python,'-B',ROOT/'code/render_preflight.py','--full-historical'],timeout=180)))
 gate('gpu_snapshot_read_only',lambda:run(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv'],timeout=20))
 def port():
  t=run(['ss','-ltnH'],timeout=20)
  return {'port_8000_listeners':[l for l in t.splitlines() if any(x.endswith(':8000') for x in l.split())],'no_port_substitution':True}
 gate('port_snapshot_read_only',port)
 gate('private_fence_readability',lambda:boundary(a.private_path))
 if result['port_snapshot_read_only']['status']=='PASS' and result['port_snapshot_read_only']['evidence']['port_8000_listeners']:
  result['port_snapshot_read_only']['status']='BLOCKED_PORT_OCCUPIED_NO_CHANGE'
 if result['private_fence_readability']['status']=='PASS' and result['private_fence_readability']['evidence']['status']=='BOUNDARY_NOT_DEMONSTRATED':
  result['private_fence_readability']['status']='BLOCKED_FENCE_NOT_DEMONSTRATED'
 failures=[k for k,v in result.items() if v['status']!='PASS']
 receipt=dict(status='SERVER_PREFLIGHT_CHECKS_BLOCKED' if failures else 'SERVER_TECHNICAL_CHECKS_COMPLETED_NOT_AUTHORIZED',gates=result,failed=failures,
   inference_authorized=False,formal_task_lock=False,formal_GT=False,source_admission=False,
   authority='Requires separate actual reference-scope and rights approval, custody/fence evidence, detector-only run approval, and final S-V budget lock and separate approval.',
   GPU_model_calls=0,detector_calls=0,vlm_calls=0,fit=0,training=0,downloads=0,hazydet_test_reads=0)
 dump(out/'SERVER_PREFLIGHT.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2));return 2 if failures else 0
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 for k in ('blind','python','d1-weight','qwen-dir','code2-root','p1-root','out'):ap.add_argument('--'+k,type=Path,required=True)
 ap.add_argument('--private-path',type=Path,action='append',required=True)
 sys.exit(main(ap.parse_args()))
