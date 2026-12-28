#!/usr/bin/env python3
"""RRG-12B. Default and verify are offline. No implicit transition into execution."""
import argparse,sys,os,shutil,subprocess,zipfile,time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import preflight as p
from ledger import (need,ROOT,canonical,sha,fsha,load,durable,once,verify_files,verify_zip,strict,rows,
                    CAP,PLAN_HASH,SPECS,final_data,frozen)
from worker import STAGE,REQUESTS,WORK,INC,CPU,GATE,UID,request_path
RT=Path('/var/tmp/DropJudge_RRG11E3_Runtime_Relocated_V2/RUNTIME_RELOCATION.json')
U=Path('/root/autodl-tmp/DropJudge_V4_work/Code2_NewConfirmation_Preflight_20261203/private/raw/UAV-benchmark-M.zip')
E=Path('/var/tmp/DropJudge_RRG11E3_CustodyHost_Run_V2/blind/images')
PKG=STAGE/'pkg'
APP=STAGE/'APPROVAL.txt'
def access(q,mode,owner=0):
    need(q.resolve()==q,'unexpected symlink')
    os.chown(q,owner,UID);os.chmod(q,mode)
def store(q,b):
    with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    access(q,0o440)
def materialize(jobs,inputs):
    import PIL
    need(PIL.__version__=='13.0.0','Pillow 13.0.0 required for faithful rendering')
    byid={(j['dataset'],j['id']):j for j in jobs};written=set();counts={}
    for ds,src in inputs.items():
        src=src.resolve(strict=True);frames,groups=p.plan(ds)
        n,nf,nc=SPECS[ds][:3];made=0;controls=0
        with (zipfile.ZipFile(src) if src.is_file() else nullcontext(None)) as z:
            roster=Counter(z.namelist()) if z else None
            for fid,info in sorted(frames.items()):
                im=p.pixel(p.obtain(src,z,info,roster),info)
                for item,xy in groups[fid]:
                    blobs=p.views(im,xy);request=canonical(p.payload(blobs,p.CFG)).encode()
                    t=byid[(ds,item['id'])] if 'rank' in item else item
                    need((sha(blobs[0]),sha(blobs[1]),sha(request))==(t['overview'],t['local'],t['payload']),'digest mismatch '+item['id'])
                    if 'rank' not in item:controls+=1;continue
                    need(t['rank']==int(item['rank']) and t['seq'] not in written,'rank or duplicate')
                    store(request_path(t),request);written.add(t['seq']);made+=1
            need((made,len(frames),controls)==(n,nf,nc),'dataset coverage')
            counts[ds]=dict(images=nf,payloads=made,controls=controls)
            print(ds,counts[ds],flush=True)
    need(written==set(range(1,CAP+1)),'payload gap')
    return counts
def child(mode):
    rt=load(PKG/'runtime.json');runtime=load(RT)
    need(runtime['status']=='HOST_RUNTIME_RELOCATION_PASS_NO_INFERENCE','host runtime unavailable')
    vpython=Path(rt['actual_launch_command'][0])
    env={k:os.environ[k] for k in ('LANG','LC_ALL','TZ','CUDA_HOME','CUDA_PATH','NVIDIA_VISIBLE_DEVICES','NVIDIA_DRIVER_CAPABILITIES') if k in os.environ}
    env.update(rt['environment_allowlist'])
    env.update(HOME=str(WORK/'home'),USER='dropjudge',LOGNAME='dropjudge',PATH=str(vpython.parent)+':'+os.environ.get('PATH','/usr/bin:/bin'),
               PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CPATH=str(INC))
    if runtime.get('ld_library_path'):env['LD_LIBRARY_PATH']=runtime['ld_library_path']
    if mode=='probe':env['CUDA_VISIBLE_DEVICES']=''
    cmd=[sys.executable,'-I','-B',str(PKG/'drop_exec.py'),str(vpython),'-I','-B',str(PKG/'worker.py'),mode]
    with (STAGE/(mode+'.log')).open('xb') as log:
        result=subprocess.run(cmd,cwd=STAGE,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    need(result.returncode==0,mode+' stopped. Inspect private '+str(STAGE/(mode+'.log')))
def prepare(jobs,manifest,u,e):
    need(not STAGE.exists() and not STAGE.is_symlink(),'existing stage, do not overwrite')
    need(u.exists() and e.exists() and RT.is_file(),'missing input images or runtime receipt')
    need(shutil.disk_usage(STAGE.parent).free>2*1024**3,'insufficient staging space')
    STAGE.mkdir(mode=0o700);access(STAGE,0o750)
    shutil.copytree(ROOT,PKG,ignore=shutil.ignore_patterns('__pycache__'))
    for q in [PKG]+list(PKG.rglob('*')):access(q,0o550 if q.is_dir() else 0o440)
    REQUESTS.mkdir();access(REQUESTS,0o750)
    for q in (WORK,WORK/'home'):q.mkdir();access(q,0o700,UID)
    counts=materialize(jobs,{'UAVDT':u,'EVD4UAV':e})
    access(REQUESTS,0o550)
    durable(CPU,dict(manifest_sha256=manifest,plan=PLAN_HASH,payloads=CAP,counts=counts,model_calls=0))
    access(CPU,0o440);child('probe')
    check_stage(manifest)
    print('STAGED_NO_INFERENCE',CPU,WORK/'PROBE.json')
    print(canonical(load(CPU)));print(canonical(load(WORK/'PROBE.json')))
def check_stage(manifest):
    for q in (STAGE,PKG,CPU,REQUESTS,WORK,WORK/'PROBE.json'):
        need(q.resolve()==q and q.stat().st_uid==(UID if q==WORK or q.parent==WORK else 0) and not q.stat().st_mode&0o022,'stage owner or permissions')
    need(not any(os.path.lexists(k) for k in (GATE,APP,STAGE/'execute.log')),'existing authorization or run marker, do not repeat')
    need(set(t.name for t in WORK.iterdir())=={'home','PROBE.json'},'not a fresh run directory')
    probe=load(WORK/'PROBE.json')
    need(probe['manifest_sha256']==manifest==fsha(PKG/'MANIFEST.sha256')==load(CPU)['manifest_sha256'] and probe['status']=='CPU_OK','stage receipt')
    for row in (PKG/'MANIFEST.sha256').read_text().splitlines():
        h,n=row.split('  ',1);q=PKG/n
        need(q.resolve()==q and q.stat().st_uid==0 and not q.stat().st_mode&0o022 and fsha(q)==h,'copied code drift')
def approval(text,token):
    need(token=='RRG12B_842_ONCE' and text and text.startswith('批准 RRG-12B') and all(i in text for i in ('842','Qwen','零重试')) and len(text)<=1000 and not any(i in text for i in ('不批准','暂不','禁止','取消','暂停')),'fresh owner approval required. No default.')
def read_receipt(q):
    need(q.resolve()==q and q.is_file() and q.stat().st_size<=40000000,'unsafe receipt')
    return q.read_bytes()
def package(manifest,complete,why=''):
    name='DropJudge_RRG12B_842_'+('Results' if complete else 'Blocked')+'.zip'
    q=STAGE/name
    files={'CPU.json':read_receipt(CPU),'ONCE.json':read_receipt(GATE)}
    for n in ('PROBE.json','WORKER_ONCE.json','GPU.json','LAUNCH.json','RELEASE.json','ATTEMPTS.jsonl','RESPONSES.jsonl'):
        if (WORK/n).is_file():files[n]=read_receipt(WORK/n)
    attempts=len(files.get('ATTEMPTS.jsonl',b'').splitlines())
    responses=len(files.get('RESPONSES.jsonl',b'').splitlines())
    if complete:
        need(strict(files['RELEASE.json'])['stopped'] and strict(files['RELEASE.json'])['started'],'no release evidence')
        answers,lock=final_data(frozen(),files.__getitem__)
        files['SV_ANSWERS.jsonl']=answers
        files['PREDICTION_LOCK.json']=(canonical(lock)+'\n').encode()
        status=lock['status']
    else:status='BLOCKED_NO_PREDICTION_LOCK'
    summary=dict(status=status,manifest_sha256=manifest,plan_sha256=PLAN_HASH,max_calls=CAP,reservations=attempts,
                 response_entries=responses,retries=0,stage_error=why,read_gt=False,missing_is_negative=False)
    files['SUMMARY.json']=(canonical(summary)+'\n').encode()
    files['RESULT_SHA256SUMS']=''.join(sha(v)+'  '+n+'\n' for n,v in sorted(files.items())).encode()
    with zipfile.ZipFile(q,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,v in sorted(files.items()):z.writestr(n,v)
    with zipfile.ZipFile(q) as z:need(z.testzip() is None and all(z.read(n)==v for n,v in files.items()),'export CRC')
    with Path(str(q)+'.sha256').open('x') as f:f.write(fsha(q)+'  '+q.name+'\n')
    if complete:print(verify_zip(q))
    print(summary,q)
def execute(manifest,text,token):
    approval(text,token);check_stage(manifest)
    store(APP,(text+'\n').encode())
    once(GATE,dict(plan=PLAN_HASH,manifest_sha256=manifest,approval_sha256=fsha(APP),cap=CAP,created_ns=time.time_ns(),
                   cpu_sha256=fsha(CPU),probe_sha256=fsha(WORK/'PROBE.json')))
    access(GATE,0o440)
    try:
        child('execute')
        package(manifest,True)
    except BaseException as ex:
        if not (STAGE/'DropJudge_RRG12B_842_Results.zip').exists():package(manifest,False,type(ex).__name__)
        raise
def main():
    os.umask(0o077)
    a=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.add_argument('step',nargs='?',default='verify',choices=('verify','stage','run-once','verify-result'))
    a.add_argument('--uavdt',type=Path,default=U);a.add_argument('--evd',type=Path,default=E)
    a.add_argument('--owner-text');a.add_argument('--confirm');a.add_argument('--result',type=Path)
    args=a.parse_args();manifest=verify_files();jobs=frozen()
    if args.step=='verify':
        print('CPU_PLAN_VERIFIED | UAVDT 519 + EVD4UAV 323 | 467 CPU controls | 0 model calls | 0 downloads')
        return
    if args.step=='verify-result':
        need(args.result,'supply --result');print(verify_zip(args.result));return
    need(sys.platform=='linux' and os.geteuid()==0 and sys.flags.isolated==1,'use original Linux host with python3 -I -B')
    if args.step=='stage':
        prepare(jobs,manifest,args.uavdt,args.evd)
    else:execute(manifest,args.owner_text,args.confirm)
if __name__=='__main__':main()
