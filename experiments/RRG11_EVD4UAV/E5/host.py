"""Host launcher for RRG-11E5. Default is CPU-only. No GT or reference material."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,traceback,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
UID=64211
DEFAULT_STAGE=Path('/var/tmp/DropJudge_RRG11E5_Run1')
def need(cond,msg):
    if not cond:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def verify(root):
    seen=set()
    for line in (root/'PACKAGE_SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);p=root/n
        need(n not in seen and p.resolve().is_relative_to(root) and not p.is_symlink() and p.is_file() and sha(p)==h,'package '+n);seen.add(n)
    need({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() or p.is_symlink()}==seen|{'PACKAGE_SHA256SUMS'},'package member set')
    return sha(root/'PACKAGE_SHA256SUMS')
def stage_model(src,dst):
    # Make an allowlist-only local copy for non-root. No chmod on source.
    ident=load(ROOT/'frozen/QWEN_SUCCESSFUL_RUN_IDENTITY.json')
    files=ident['files'];need(len([n for n in files if n.endswith('.safetensors')])==4,'weight shard roster')
    for n,r in files.items():
        f=src/n;need(Path(n).name==n and f.is_file() and f.stat().st_size==r['size_bytes'],'missing or wrong model file '+n)
    dst.mkdir(mode=0o700)
    for n,r in files.items():
        f=src/n;q=dst/n
        subprocess.run(['cp','-L','--reflink=auto','--',str(f),str(q)],check=True)
        need(sha(q)==r['sha256'],'RRG09 byte identity '+n)
        os.chown(q,0,UID);q.chmod(0o640)
    os.chown(dst,0,UID);dst.chmod(0o750)
def approved(a):
    return a.mode=='infer' and a.confirm_execute=='E5_1592' and bool(a.approval_reference.strip())
def collect(run,stage,mode,ok):
    # Strict evidence allowlist. No rendered images, original JPEGs, weights or labels.
    names=['PREFLIGHT.json','PREPARED_REQUESTS.jsonl','FRAME_AUDIT.jsonl']
    if mode=='infer':names+=['RUN_STATUS.json','MODEL_IDENTITY.json','GPU_BEFORE.json','RUN_CONTRACT.json','SERVER_LAUNCH.json','HEALTH.json','RESOURCE_RELEASE.json','ATTEMPTS.jsonl','RESULTS.jsonl','SV_ANSWERS.jsonl','ACTIONS_9600.jsonl','PREDICTION_LOCK.json','INFERENCE_FAILURE.json']
    if ok:need(all((run/n).is_file() for n in names if n!='INFERENCE_FAILURE.json'),'missing evidence')
    base='DropJudge_RRG11E5_'+('CPU_Prepared' if mode=='prepare' else 'SV_Results')+('' if ok else '_Blocked')
    zpath=stage/(base+'.zip');members={}
    need(not run.is_symlink() and run.resolve().is_relative_to(stage),'unexpected work path')
    for n in names:
        p=run/n
        if p.exists():
            need(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(stage),'evidence path')
            members[n]=p
    for n in [mode+'_HOST.json',mode+'_ERROR.log']:
        if (stage/n).is_file():members[n]=stage/n
    text=''.join(sha(p)+'  '+n+'\n' for n,p in sorted(members.items()))
    with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in members.items():z.write(p,n)
        z.writestr('RESULT_SHA256SUMS',text)
    with zipfile.ZipFile(zpath) as z:
        need(z.testzip() is None,'zip CRC')
        for line in text.splitlines():
            h,n=line.split('  ',1);need(hashlib.sha256(z.read(n)).hexdigest()==h,'zip hash '+n)
    (stage/(base+'.zip.sha256')).write_text(sha(zpath)+'  '+zpath.name+'\n');print(zpath)
def main(a):
    need(os.geteuid()==0,'launch under host coordinator, worker is nonroot')
    if a.mode=='infer':need(approved(a),'separate E5 owner approval required')
    stage=a.stage.resolve()
    need(a.stage.is_absolute() and stage.is_relative_to(Path('/var/tmp')) and stage!=Path('/var/tmp') and not stage.is_relative_to(ROOT),'dedicated /var/tmp stage')
    digest=verify(ROOT);pkg=stage/'package';work=stage/'work';run=work/'run';home=work/'home'
    if a.mode=='prepare':
        stage.mkdir(mode=0o755);stage.chmod(0o755);shutil.copytree(ROOT,pkg)
        for p in [pkg,*pkg.rglob('*')]:
            need(not p.is_symlink(),'package symlink');p.chmod(0o755 if p.is_dir() else 0o644)
        for p in (work,home):p.mkdir(mode=0o700);os.chown(p,UID,UID)
    else:
        need(stage.is_dir() and stage.stat().st_uid==0 and stage.stat().st_mode&0o022==0 and work.resolve()==work and run.resolve()==run and home.resolve()==home,'unexpected stage')
        need(load(stage/'prepare_HOST.json')['status']=='PREPARED_NO_VLM','CPU receipt')
        need(sha(run/'PREFLIGHT.json')==load(stage/'prepare_HOST.json')['preflight_sha256'],'preflight identity changed')
        need(not (stage/'INFER_ONCE.json').exists() and not (stage/'infer_HOST.json').exists(),'previous launch or failure, no retry')
    need(verify(pkg)==digest,'staged package mismatch')
    rt=load(a.runtime_receipt);python=Path(rt['python'])
    need(rt['status']=='HOST_RUNTIME_RELOCATION_PASS_NO_INFERENCE' and rt['comparison']['isolated_and_normal_numpy_match'] and sha(python)==rt['relocated_identity']['exe_sha256'],'E3 runtime')
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','PYTHONSTARTUP','VIRTUAL_ENV','CONDA_PREFIX','HF_HOME','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE','TORCH_HOME','XDG_CACHE_HOME','XDG_CONFIG_HOME','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY','VLLM_API_KEY','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TMPDIR','PYTHONPYCACHEPREFIX')}
    env.update(HOME=str(home),USER='dropjudge',LOGNAME='dropjudge',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PATH=str(python.parent)+':'+env.get('PATH','/usr/bin:/bin'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',VLLM_NO_USAGE_STATS='1',CUDA_VISIBLE_DEVICES='' if a.mode=='prepare' else str(a.gpu_index))
    if rt['ld_library_path'] is None:env.pop('LD_LIBRARY_PATH',None)
    else:env['LD_LIBRARY_PATH']=rt['ld_library_path']
    cmd=[sys.executable,'-B',str(pkg/'drop_exec.py'),str(python),'-B',str(pkg/'e5.py'),a.mode,'--run',str(run)]
    rec=dict(phase='RRG-11E5',status='BLOCKED',mode=a.mode,package_sha256=digest,started_unix=time.time(),inference_authorized=approved(a),worker_uid=UID)
    ok=False
    try:
        if a.mode=='prepare':
            cmd+=['--images',str(a.images.resolve())]
        else:
            with (stage/'INFER_ONCE.json').open('x') as f:json.dump({'owner_approval_reference':a.approval_reference,'budget':1592,'gpu_index':a.gpu_index,'created_unix':time.time()},f)
            model=stage/'model'
            if a.accessible_model:
                model=a.accessible_model.resolve()
            else:
                stage_model(a.model_source,model)
            cmd+=['--model-dir',str(model),'--gpu-index',str(a.gpu_index),'--confirm-execute','E5_1592','--approval-reference',a.approval_reference]
        with (stage/(a.mode+'_ACTUAL.log')).open('x') as log:
            rc=subprocess.run(cmd,cwd=home,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        rec['exit_code']=rc;need(rc==0,'worker stopped, inspect '+a.mode+'_ACTUAL.log')
        rec['preflight_sha256']=sha(run/'PREFLIGHT.json')
        if a.mode=='prepare':
            need(load(run/'PREFLIGHT.json')['rendered_exact']==1592,'prepared count');rec['status']='PREPARED_NO_VLM'
        else:
            need(load(run/'PREDICTION_LOCK.json')['status']=='E5_LOCKED_NO_GT','prediction lock');rec['status']='E5_LOCKED_NO_GT'
        ok=True
    except Exception as e:
        rec['error']=str(e);(stage/(a.mode+'_ERROR.log')).write_text(traceback.format_exc())
    finally:
        rec['ended_unix']=time.time();(stage/(a.mode+'_HOST.json')).write_text(json.dumps(rec,indent=2)+'\n')
        print(json.dumps(rec,indent=2));collect(run,stage,a.mode,ok)
    return 0 if ok else 2
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='prepare',choices=['prepare','infer']);p.add_argument('--stage',type=Path,default=DEFAULT_STAGE)
    p.add_argument('--images',type=Path,default=Path('/var/tmp/DropJudge_RRG11E3_CustodyHost_Run_V2/blind/images'))
    p.add_argument('--runtime-receipt',type=Path,default=Path('/var/tmp/DropJudge_RRG11E3_Runtime_Relocated_V2/RUNTIME_RELOCATION.json'))
    p.add_argument('--model-source',type=Path,default=Path('/root/autodl-tmp/DropJudge_V4_work/e0_admission_20261111_2001/models/qwen3vl_8b'))
    p.add_argument('--accessible-model',type=Path,help='Existing non-root accessible exact verified model to avoid copying')
    p.add_argument('--gpu-index',type=int,default=0);p.add_argument('--confirm-execute',default='');p.add_argument('--approval-reference',default='')
    raise SystemExit(main(p.parse_args()))
