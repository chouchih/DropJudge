"""Original E5 stage only. Never re-render or edit the blocked attempt."""
import sys,os,json,zipfile,shutil,subprocess,fcntl,tempfile,time,traceback,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guard import *
from verify_output import verify_result,OK
import compat,headers
PYFILES=['headers.py','probe_kernel.py','triton_check.py','worker.py','transport_r2.py','guard.py','verify_output.py']
def fixed(pkg):
    need(digest(HERE/'OWNER_APPROVAL.json')==OWNER,'approval mismatch')
    inner=HERE/'DropJudge_RRG11E5_SV_Execution.zip'
    need(digest(inner)==INNER,'unverified E5 source')
    with zipfile.ZipFile(inner) as z:
        need(not z.testzip(),'E5 CRC')
        if not pkg.exists():z.extractall(pkg)
        expected={n for n in z.namelist() if not n.endswith('/')}
        need({str(p.relative_to(pkg)) for p in pkg.rglob('*') if p.is_file() or p.is_symlink()}==expected,'unexpected package entries')
        for n in expected:need((pkg/n).resolve()==pkg/n and digest(pkg/n)==sha(z.read(n)),'frozen source drift '+n)
    sys.path.insert(0,str(pkg))
    import e5
    need(e5.package()==MAN and len(e5.inputs()[2])==1592,'E4 task set')
    return e5
def write(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,indent=2);f.flush();os.fsync(f.fileno())
def collect(ok):
    path=S/(OUT if ok else 'DropJudge_RRG11E5_R2_Blocked.zip')
    members={'infer_HOST.json':S/'R2_infer_HOST.json','R2_ONCE.json':S/'R2_ONCE.json'}
    for n in STARTUP:
        if n=='SERVER.log':continue
        f=RUN/('R2_'+n)
        if f.is_file():members[n]=f
    for n in 'PREFLIGHT.json PREPARED_REQUESTS.jsonl FRAME_AUDIT.jsonl ATTEMPTS.jsonl RESULTS.jsonl SV_ANSWERS.jsonl ACTIONS_9600.jsonl PREDICTION_LOCK.json'.split():
        f=RUN/n
        if f.is_file():members[n]=f
    if ok:need('INFERENCE_FAILURE.json' not in members and len(members)==17,'incomplete result roster')
    for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json'):
        members['STARTUP0_'+n]=RUN/n
    for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json'):
        members['STARTUP1_'+n]=RUN/('R1_'+n)
    members['R2_PREFLIGHT.json']=S/'R2_PREFLIGHT.json'
    hashes={}
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name,p in members.items():
            need(p.resolve()==p and p.is_file() and p.stat().st_nlink==1,'bad output path')
            data=p.read_bytes();hashes[name]=sha(data);z.writestr(name,data)
        z.writestr('RESULT_SHA256SUMS',''.join(h+'  '+n+'\n' for n,h in sorted(hashes.items())))
    with Path(str(path)+'.sha256').open('x') as f:f.write(digest(path)+'  '+path.name+'\n')
    need(zip_members(path)==hashes,'output integrity')
    print('Saved',path,digest(path),flush=True)
    return path
def env_for(rt):
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','TZ','CUDA_HOME','CUDA_PATH','NVIDIA_VISIBLE_DEVICES','NVIDIA_DRIVER_CAPABILITIES') if k in os.environ}
    env.update(HOME=str(S/'work/home'),USER='dropjudge',LOGNAME='dropjudge',PATH=str(VENV/'bin')+':'+env.get('PATH','/usr/bin:/bin'),
               PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',VLLM_NO_USAGE_STATS='1')
    if rt['ld_library_path'] is not None:env['LD_LIBRARY_PATH']=rt['ld_library_path']
    env.update(CPATH=str(INC))
    return env
def child(mode,env,stream):
    cmd=[sys.executable,'-B',str(PKG/'drop_exec.py'),str(VENV/'bin/python'),'-B']
    if mode=='isolated':cmd+=['-I']
    cmd+=[str(FIX/'worker.py'),mode]
    return subprocess.run(cmd,env=env,cwd=S/'work/home',stdout=stream,stderr=subprocess.STDOUT,text=True)
def coordinator(args):
    need(os.geteuid()==0 and sys.platform=='linux','original Linux host coordinator required')
    for p in [S,PKG,S/'work',RUN,S/'work/home']:
        need(p.resolve()==p and p.is_dir() and p.stat().st_uid==(0 if p in (S,PKG) else 64211) and not p.stat().st_mode&0o022,'wrong owner/path '+str(p))
    e5=fixed(PKG)
    if (S/OUT).exists():
        verify_result(S/OUT,e5);return
    first=both(e5)
    rt=read(RT);py=Path(rt['python'])
    need(rt['status']=='HOST_RUNTIME_RELOCATION_PASS_NO_INFERENCE' and rt['comparison']['isolated_and_normal_numpy_match'] and
         py==RT.parent/'venv/bin/python' and digest(py)==rt['relocated_identity']['exe_sha256'],'wrong E3 runtime')
    FIX.mkdir(mode=0o755,exist_ok=True)
    need(FIX.resolve()==FIX and FIX.stat().st_uid==0 and not FIX.stat().st_mode&0o022,'unsafe compat directory')
    for name in PYFILES:
        dst=FIX/name
        if not os.path.lexists(dst):
            with dst.open('xb') as f:f.write((HERE/name).read_bytes())
            dst.chmod(0o444)
        need(dst.resolve()==dst and dst.stat().st_uid==0 and digest(dst)==digest(HERE/name),'compatibility file changed')
    need(VENV.is_dir() and VENV.resolve()==VENV,'existing R1 environment required')
    details=compat.build(py.parent.parent,compat.SOURCE,VENV)
    need(details==read(S/'R1_ONCE.json')['runtime'],'R1 NumPy copy or venv changed')
    pre=S/'R2_PREFLIGHT.json'
    if args.recover_once:
        need(pre.is_file() and pre.resolve()==pre and pre.stat().st_uid==0 and not pre.stat().st_mode&0o022,'run --preflight separately first')
        passed=read(pre)
        prefix=Path(passed['prefix'])
    else:
        prefix=(args.python_prefix or Path('/root/miniconda3')).resolve()
    evidence=headers.stage(prefix,py,INC)
    print('Matched headers',evidence,flush=True)
    binding=dict(evidence=first,header=evidence,compatibility=details,prefix=str(prefix),
                 code_sha256=digest(HERE/'SHA256SUMS'),compiler_sha256=digest(Path('/usr/bin/gcc')))
    env=env_for(rt)
    before=e5.t.gpu_check(0);e5.t.free_port()
    if not args.recover_once:
        if pre.exists():
            check_pre(read(pre),binding)
            print('Existing R2_PREFLIGHT_PASS verified. No service start.');return
        probes=[]
        for mode in ('isolated','cuda','probe'):
            cp=child(mode,env,subprocess.PIPE)
            print(cp.stdout[-6000:],flush=True)
            lines=[x for x in cp.stdout.splitlines() if x.startswith('R2_PROBE=')]
            need(cp.returncode==0 and len(lines)==1,'no service launched, probe failed: '+mode)
            probes.append(json.loads(lines[0].split('=',1)[1]))
        passed=dict(status='R2_PREFLIGHT_PASS',requests=0,probes=probes,binding=binding,prefix=str(prefix),
                    gpu_uuid=before['uuid'],finished_unix=time.time())
        check_pre(passed,binding)
        need(first==both(e5),'prior evidence changed')
        write(pre,passed)
        print('R2_PREFLIGHT_PASS. Service NOT started. Qwen requests 0. Receipt',pre,digest(pre),flush=True)
        return
    check_pre(passed,binding)
    probes=passed['probes']
    need(passed['gpu_uuid']==before['uuid'] and first==both(e5),'GPU or prior evidence changed')
    marker=dict(**first,owner=OWNER,started=time.time(),probes=probes,runtime=details,worker_sha256=digest(FIX/'worker.py'),
                transport_sha256=digest(FIX/'transport_r2.py'),recovery_manifest_sha256=digest(HERE/'SHA256SUMS'),
                header_path=str(INC),header_sha256=evidence['headers_sha256'],r2_preflight_sha256=digest(pre),original_once_preserved=True,automatic_retry=False)
    write(S/'R2_ONCE.json',marker)
    rec=dict(phase='RRG-11E5-R2',package_sha256=MAN,inference_authorized=True,worker_uid=64211,
             status='BLOCKED',started_unix=time.time(),prior_requests=0,marker_sha256=digest(S/'R2_ONCE.json'))
    print('Starting single controlled service launch. Log',S/'R2_infer_ACTUAL.log',flush=True)
    try:
        with (S/'R2_infer_ACTUAL.log').open('x') as log:rc=child('run',env,log).returncode
        rec['exit_code']=rc
        need(rc==0,'worker stopped, preserve R2_infer_ACTUAL.log and work/run/R2_SERVER.log')
        need(read(RUN/'PREDICTION_LOCK.json')['status']==OK,'no prediction lock')
        rec['status']=OK
    except BaseException as ex:
        rec['error']=str(ex)
        traceback.print_exc()
    finally:
        rec['ended_unix']=time.time()
        write(S/'R2_infer_HOST.json',rec)
        path=collect(rec['status']==OK)
    need(rec['status']==OK,'blocked after R2 marker, no repeat')
    verify_result(path,e5)
    lock=read(RUN/'PREDICTION_LOCK.json')
    print(json.dumps({k:lock[k] for k in ('status','actual_requests','retries','answer_counts','actions')},indent=2))
def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--recover-once',action='store_true')
    g.add_argument('--check-package',action='store_true')
    g.add_argument('--verify-result',type=Path)
    g.add_argument('--preflight',action='store_true')
    p.add_argument('--python-prefix',type=Path,help='existing, byte-matched Python 3.12.3 prefix for preflight only')
    args=p.parse_args()
    if args.python_prefix and not args.preflight:p.error('prefix override is only for --preflight')
    if not (args.preflight or args.recover_once or args.verify_result or args.check_package):
        p.print_help();return
    if args.check_package or args.verify_result:
        with tempfile.TemporaryDirectory() as d:
            e5=fixed(Path(d)/'pkg')
            if args.verify_result:verify_result(args.verify_result,e5)
            else:print('Frozen E5 source and tasks verified. No inference.')
        return
    need(S.is_dir() and S.resolve()==S,'original stage absent, do not recreate')
    fd=os.open(S,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        coordinator(args)
    finally:os.close(fd)
if __name__=='__main__':
    os.umask(0o022)
    try:main()
    except Exception as exc:
        print('STOP. No automatic retry. Preserve all evidence.',repr(exc),file=sys.stderr)
        sys.exit(2)
