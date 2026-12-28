"""Only the frozen non-root Linux environment can launch the local service."""
import os,sys,time,subprocess,importlib.metadata as md
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ledger import (ROOT,need,strict,fsha,verify_files,load,frozen,PLAN_HASH,CAP,
                    body,run_list,durable,once)
from local_service import gpu_check,http,own_listener,free_port,stop_owned
STAGE=Path('/var/tmp/DropJudge_RRG12B_842_Run1')
REQUESTS=STAGE/'requests'
WORK=STAGE/'work'
CPU=STAGE/'CPU.json'
GATE=STAGE/'ONCE.json'
INC=Path('/var/tmp/DropJudge_RRG11E5_Run1/R2_compat/include')
UID=64211
def request_path(j):return REQUESTS/('%04d.json'%j['seq'])
def fence(rt):
    need(sys.platform=='linux' and os.getuid()==os.geteuid()==os.getegid()==UID and not os.getgroups(),'wrong execution identity')
    st=Path('/proc/self/status').read_text().splitlines()
    need('NoNewPrivs:\t1' in st and int(next(x.split()[1] for x in st if x.startswith('CapEff:')),16)==0,'privilege check')
    need(ROOT==STAGE/'pkg' and sys.flags.isolated==1,'host path or isolation')
    for p in (ROOT,STAGE,REQUESTS,CPU):
        need(p.resolve()==p and p.stat().st_uid==0 and not os.access(p,os.W_OK),'host stage permissions')
    need(WORK.resolve()==WORK and WORK.stat().st_uid==UID and not WORK.stat().st_mode&0o077,'work permissions')
    need(len(rt['read_probes'])==13 and all(not os.access(p,os.R_OK) for p in rt['read_probes']),'custody path accessible')
def version_checks(rt):
    command=rt['actual_launch_command']
    need(Path(sys.executable)==Path(command[0]) and Path(command[1]).is_file(),'different vLLM environment')
    need(sys.version_info[:3]==(3,12,3) and os.environ['CPATH']==str(INC),'historical Python')
    for h in ('Python.h','pyconfig.h','patchlevel.h','cpython/object.h'):
        need((INC/h).is_file(),'missing '+h)
    versions={k:md.version(k) for k in ('numpy','numba','vllm')}
    need(versions==dict(numpy='2.2.6',numba='0.61.2',vllm='0.12.0'),'version mismatch '+str(versions))
    import numpy as np
    need(np.__version__=='2.2.6' and Path(np.__file__).resolve().is_relative_to(Path(command[0]).parents[1]),'NumPy path')
    return versions
def model(rt):
    weights=load(ROOT/'weights.json')
    path=Path(rt['actual_launch_command'][3]);files=weights['files']
    need(str(path)==weights['model_dir'] and weights['revision']==rt['revision'] and path.is_dir() and not os.access(path,os.W_OK),'model path or revision')
    need(len(files)==14 and {q.name for q in path.glob('*.safetensors')}=={k for k in files if k.endswith('.safetensors')},'shard set')
    for k,r in files.items():
        p=path/k
        need(p.is_file() and p.stat().st_size==r['size_bytes'] and not os.access(p,os.W_OK) and fsha(p)==r['sha256'],'weight drift '+k)
def check_requests(jobs):
    need({p.name for p in REQUESTS.iterdir()}=={request_path(j).name for j in jobs},'staged request list')
    for j in jobs:
        p=request_path(j)
        need(p.resolve()==p and p.stat().st_uid==0 and not os.access(p,os.W_OK) and fsha(p)==j['payload'],'private payload mismatch')
def ready(proc,rt):
    until=time.monotonic()+900
    while time.monotonic()<until:
        need(proc.poll() is None,'vLLM startup failed, inspect local server log')
        try:own_listener(proc)
        except (ValueError,OSError):
            time.sleep(2);continue
        try:status,text=http('GET','/v1/models',timeout=5)
        except (OSError,TimeoutError):
            time.sleep(2);continue
        if status==200:
            need([v['id'] for v in strict(text)['data']]==[rt['model']],'unexpected model ID')
            return
        time.sleep(2)
    raise TimeoutError('local service unavailable')
def gate(rt,manifest):
    need(GATE.is_file() and GATE.resolve()==GATE and GATE.stat().st_uid==0 and not os.access(GATE,os.W_OK),'no host gate')
    g=load(GATE)
    need(g['manifest_sha256']==manifest and g['cpu_sha256']==fsha(CPU) and g['plan']==PLAN_HASH and g['cap']==CAP and g['probe_sha256']==fsha(WORK/'PROBE.json') and g['approval_sha256']==fsha(STAGE/'APPROVAL.txt'),'uncoupled gate')
    need(all(os.environ.get(k)==v for k,v in rt['environment_allowlist'].items()),'inference environment')
def run(rt,jobs,manifest):
    gate(rt,manifest)
    once(WORK/'WORKER_ONCE.json',{'gate':fsha(GATE)})
    proc=None
    try:
        model(rt)
        free_port()
        gpu=gpu_check(0)
        durable(WORK/'GPU.json',{k:v for k,v in gpu.items() if k not in ('query','compute_query','uuid')})
        with (WORK/'server.log').open('xb') as log:
            proc=subprocess.Popen(rt['actual_launch_command'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                  cwd=WORK,start_new_session=True)
            durable(WORK/'LAUNCH.json',dict(pid=proc.pid,command=rt['actual_launch_command'],start_ns=time.time_ns()))
            ready(proc,rt)
            def prepare(j):
                need(proc.poll() is None,'server ended')
                own_listener(proc)
                return body(request_path(j).read_bytes(),j)
            def post(data):
                return http('POST','/v1/chat/completions',body=data,timeout=180)
            run_list(jobs,WORK,prepare,post)
    finally:
        released=stop_owned(proc)
        durable(WORK/'RELEASE.json',released)
        need(released['stopped'],'task service exit not confirmed')
def main(mode):
    os.umask(0o077)
    rt=load(ROOT/'runtime.json');fence(rt)
    manifest=verify_files();jobs=frozen();cpu=load(CPU)
    need(cpu['manifest_sha256']==manifest and cpu['payloads']==CAP and cpu['plan']==PLAN_HASH,'CPU receipt')
    versions=version_checks(rt);check_requests(jobs)
    if mode=='probe':
        need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not GATE.exists(),'wrong preflight mode')
        model(rt)
        durable(WORK/'PROBE.json',dict(status='CPU_OK',uid=UID,unreadable_paths=13,versions=versions,weight_files=14,
                   payloads=CAP,model_calls=0,weights_sha256=rt['model_identity_sha256'],manifest_sha256=manifest))
    else:
        need(mode=='execute','invalid mode')
        run(rt,jobs,manifest)
if __name__=='__main__':main(sys.argv[1])
