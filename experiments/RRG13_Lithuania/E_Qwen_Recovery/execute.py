"""RRG-13E-LT. No inference during prepare, probe, verify or test."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel import *
import traceback
from recovery_gate import BLOCKED_RUN, PREP, QPY, RECOVERY_OUT, claim_recovery, review_prior, wait_for_idle_gpu
BASE=Path('/var/tmp/DropJudge_RRG11E5_Run1')
MODEL_PATH=Path('/autodl-fs/data/DropJudge_RRG11E5_Assets.1uxFrMfY/qwen3vl_8b')
ONCE=Path('/var/tmp/DropJudge_RRG13E_LT_2138_ONCE.json')
TOKEN='RRG13E_LT_GPU_SETTLE_RECOVERY_ONCE'
def runtime(model,inc):
    require(sys.version_info[:3]==(3,12,3),'R2 Python 3.12.3')
    versions={k:importlib.metadata.version(k) for k in ('numpy','numba','vllm')}
    require(versions=={'numpy':'2.2.6','numba':'0.61.2','vllm':'0.12.0'},'R2 versions '+str(versions))
    require((Path(sys.executable).parent/'vllm').is_file(),'vllm executable')
    require((inc/'Python.h').is_file() and (inc/'pyconfig.h').is_file(),'R2 headers')
    os.environ['CPATH']=str(inc)
    from headers import cprobe
    c=cprobe(inc,(3,12,3))
    ident=verify_model(model);expected=readj(ROOT/'frozen/QWEN_SUCCESSFUL_RUN_IDENTITY.json')
    require(len(expected['files'])==len(ident['files'])==14,'model member count')
    for n,row in expected['files'].items():
        require(ident['files'][n]['sha256']==row['sha256'] and not os.access(model/n,os.W_OK),'model identity/read-only '+n)
    return dict(model=ident,versions=versions,abi=c,python=sys.executable,include=str(inc),launch=launch_cmd(model))
def collect_payloads(d,prep,rows,contract_sha,proc):
    valid=0
    for j,row in enumerate(rows,1):
        require(j<=CAP and row['rank']==j and proc.poll() is None,'cap/order/service')
        req=load_request(prep,row)
        require(digest(req)==row['payload_sha'],'drift before sending')
        a={k:row[k] for k in ['key','rank','image_shas','payload_sha']}
        a.update(contract_sha=contract_sha,at_unix=time.time())
        append(d/'ATTEMPTS.jsonl',a)
        start=time.monotonic()
        status,body=http('POST','/v1/chat/completions',req)
        try:r=make_result(a,status,body,time.monotonic()-start)
        except BaseException:
            append(d/'RESULTS.jsonl',dict(key=a['key'],attempt_sha=digest(a),http_status=status,response_text=body,failure='malformed envelope'));raise
        append(d/'RESULTS.jsonl',r)
        require(status==200,'HTTP failure')
        valid+=int(r['parsed']['valid'])
        if j==1:require(valid==1,'invalid first smoke')
        if j%50==0 or j==CAP:print('requests',j,'/',CAP,flush=True)
def start(d,prep,model,rows,info,approval):
    require(approval==TOKEN and len(rows)==CAP,'approval or plan')
    for n in ('ATTEMPTS.jsonl','RESULTS.jsonl','CONTRACT.json','SERVER.log'):
        require(not (d/n).exists(),'prior attempt')
    allowed=readj(ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')['actual_launch_environment_allowlist']
    env=os.environ.copy();env.update(allowed)
    for k in ('VLLM_USE_V1','VLLM_ATTENTION_BACKEND','VLLM_USE_MODELSCOPE','HF_ENDPOINT','PYTHONPATH','VLLM_CONFIG_ROOT','VLLM_API_KEY'):
        require(not env.get(k),'unreviewed environment override '+k)
    cmd=launch_cmd(model)
    contract=dict(phase='RRG-13E-LT',cap=CAP,logical=2979,K=993,revision=REV,model=MODEL,inputs=BIND,smoke_included=True,retries=0,launch=cmd,env=allowed,identity=digest(info['model']),package=fsha(ROOT/'MANIFEST.sha256'))
    writej(d/'CONTRACT.json',contract);contract_sha=digest(contract)
    before=wait_for_idle_gpu(d/'GPU_SETTLE.jsonl');free_port();writej(d/'GPU_BEFORE.json',before)
    writej(ONCE,dict(run=str(d),contract_sha=contract_sha,cap=CAP))
    proc=None
    try:
        with (d/'SERVER.log').open('x') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            writej(d/'LAUNCH.json',dict(pid=proc.pid,command=cmd,start=time.time()))
            for _ in range(180):
                require(proc.poll() is None,'vLLM exited')
                try:
                    st,body=http('GET','/v1/models',timeout=3)
                    if st==200:
                        require([x.get('id') for x in strict_load(body)['data']]==[MODEL],'wrong endpoint model')
                        own_listener(proc);break
                except (OSError,http_client.HTTPException):pass
                time.sleep(3)
            else:raise RuntimeError('health timeout')
            collect_payloads(d,prep,rows,contract_sha,proc)
    finally:
        release=stop_owned(proc);writej(d/'RELEASE.json',release)
        require(release['stopped'],'task group not stopped')
        writej(d/'GPU_AFTER.json',dict(gpu=cmdout(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader']),processes=cmdout(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader'])))
def replay(d):
    f,q,l,sets,rows=roster();con=readj(d/'CONTRACT.json')
    require(con['inputs']==BIND and con['revision']==REV and con['model']==MODEL and con['cap']==CAP and con['retries']==0 and con['K']==993,'contract')
    aa=readl(d/'ATTEMPTS.jsonl');rr=readl(d/'RESULTS.jsonl')
    require(len(aa)==len(rr)==len(ix(aa))==len(ix(rr))==CAP,'incomplete responses')
    answers={}
    for x,a,r in zip(rows,aa,rr,strict=True):
        require(all(x[k]==a[k] for k in ['key','rank','payload_sha','image_shas']) and a['contract_sha']==digest(con),'ledger drift')
        parsed=validate_result(a,r)
        require(a['rank']!=1 or parsed['valid'],'smoke')
        answers[a['key'].split('|')[0]]=parsed['answers']['answer']
    actions=[]
    for i in sorted(l['D1']):
        b=l['M1'][i];orig=l['D1'][i]
        require(b==orig or (orig,b)==('PASS','CONFIRM'),'M1 change')
        actions.append(dict(id=i,image_id=l['image_id'][i],D1=orig,M1=b,**{k:visual_action(answers[i]) if i in v else b for k,v in sets.items()}))
    return answers,actions
def finalize(d,verify=False):
    answers,actions=replay(d)
    out=[dict(id=i,answer=a) for i,a in answers.items()]
    if not verify:
        writec(d/'answers.csv',out);writec(d/'actions.csv',actions)
    require(readc(d/'answers.csv')==out and readc(d/'actions.csv')==actions,'actions replay')
    counts={k:dict(Counter(a[k] for a in actions)) for k in ('D1','M1','Original','Score','Risk')}
    files={n:fsha(d/n) for n in ['ATTEMPTS.jsonl','RESULTS.jsonl','CONTRACT.json','answers.csv','actions.csv']}
    result=dict(status='RRG13E_LOCKED_NO_GT',attempts=CAP,responses=CAP,retries=0,answers=dict(Counter(answers.values())),actions=counts,files=files)
    if verify:require(result==readj(d/'PREDICTION_LOCK.json'),'lock drift')
    else:writej(d/'PREDICTION_LOCK.json',result)
    return result
def pack(d):
    dest=Path(str(d)+'.zip')
    files=[p for p in sorted(d.iterdir()) if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log','.csv')]
    m=''.join(fsha(p)+'  '+p.name+'\n' for p in files)
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.name)
        z.writestr('RESULT_SHA256SUMS',m)
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None,'archive CRC')
        for line in m.splitlines():
            h,n=line.split('  ',1);require(sha(z.read(n))==h,n)
    with Path(str(dest)+'.sha256').open('x') as f:f.write(fsha(dest)+'  '+dest.name+'\n')
    print(dest,fsha(dest))
def auth(a):
    if a.mode=='run':require(a.approval==TOKEN and not os.path.lexists(ONCE),'explicit single-run approval required or prior run exists')
    else:require(not a.approval,'nonexecution mode')
def main(a):
    auth(a);pkg=manifest(ROOT)
    d=a.out.resolve()
    if a.mode=='verify':
        print(finalize(d,True));return 0
    require(os.geteuid()==64211,'use prior UID 64211')
    require(not d.is_relative_to(ROOT) and not any(os.path.lexists(str(d)+s) for s in ('','.zip','.zip.sha256')),'new separate output directory')
    require(a.mode!='prepare' or (a.blind and not d.is_relative_to(a.blind.resolve())),'provide separate blind root')
    require(a.mode!='run' or a.prepared,'prepared directory missing')
    os.umask(0o077)
    prior=None
    if a.mode=='run':
        require(d==RECOVERY_OUT and a.prepared.resolve()==PREP and Path(sys.executable)==QPY
                and a.model.resolve()==MODEL_PATH and a.include.resolve()==BASE/'R2_compat/include',
                'use the original ready inputs and the scoped recovery output')
        prior=review_prior(BLOCKED_RUN,ONCE)
        claim_recovery(BLOCKED_RUN,d)
    d.mkdir(mode=0o700)
    begin=time.monotonic()
    report=dict(mode=a.mode,package=pkg,status='BLOCKED',GT_reads=0,training_calls=0,detector_calls=0,retries=0)
    try:
        if a.mode=='prepare':
            os.environ['CUDA_VISIBLE_DEVICES']=''
            prepare(a.blind.resolve(),d);check_prepared(d)
            report['status']='CPU_PREPARED_NO_INFERENCE'
        else:
            model=a.model.resolve();inc=a.include.resolve()
            os.environ['CUDA_VISIBLE_DEVICES']='' if a.mode=='probe' else '0'
            info=runtime(model,inc);writej(d/'RUNTIME.json',info)
            if a.mode=='probe':report['status']='OFFLINE_RUNTIME_VERIFIED_NO_INFERENCE'
            else:
                writej(d/'RECOVERY_ORIGIN.json',prior)
                require(info['launch']==prior['prior_contract']['launch']
                        and digest(info['model'])==prior['prior_contract']['identity'],
                        'model bytes, arguments or runtime path differ from original attempt')
                prep=a.prepared.resolve();rows=check_prepared(prep)
                require(readj(prep/'STATUS.json')['status']=='CPU_PREPARED_NO_INFERENCE','incomplete preparation')
                os.environ['PATH']=str(Path(sys.executable).parent)+':'+os.environ.get('PATH','/usr/bin:/bin')
                (d/'home').mkdir();os.environ['HOME']=str(d/'home')
                os.environ.update(readj(ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')['actual_launch_environment_allowlist'])
                gpu_check(0);free_port()
                with (d/'TRITON.log').open('x') as log:
                    subprocess.run([sys.executable,'-B',str(ROOT/'triton_check.py')],stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
                start(d,prep,model,rows,info,a.approval)
                finalize(d);report.update(finalize(d,True))
    except BaseException as exc:
        report['error']=str(exc);(d/'ERROR.log').write_text(traceback.format_exc())
    finally:
        report['elapsed_seconds']=time.monotonic()-begin
        for k in ('ATTEMPTS','RESULTS'):
            p=d/(k+'.jsonl')
            report[k.lower()+'_rows']=sum(1 for line in p.open('rb') if line.strip()) if p.exists() else 0
        writej(d/'STATUS.json',report);print(report,flush=True);pack(d)
    return int(report['status']=='BLOCKED')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','probe','run','verify'])
    parser.add_argument('--blind',type=Path);parser.add_argument('--prepared',type=Path)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--approval')
    parser.add_argument('--model',type=Path,default=MODEL_PATH)
    parser.add_argument('--include',type=Path,default=BASE/'R2_compat/include')
    sys.exit(main(parser.parse_args()))
