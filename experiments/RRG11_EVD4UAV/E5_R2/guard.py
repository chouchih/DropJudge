import os,json,zipfile
from pathlib import Path
from verify_output import need,read,sha,digest,MAN
S=Path('/var/tmp/DropJudge_RRG11E5_Run1')
RUN=S/'work/run'
PKG=S/'package'
FIX=S/'R2_compat'
VENV=S/'R1_compat/venv'
INC=FIX/'include'
RT=Path('/var/tmp/DropJudge_RRG11E3_Runtime_Relocated_V2/RUNTIME_RELOCATION.json')
MODEL=Path('/autodl-fs/data/DropJudge_RRG11E5_Assets.1uxFrMfY/qwen3vl_8b')
PID=218163
SERVER='c63dde659e4374521584c014961ca31b64d5d21b3c03e503d8a8a85421b2faad'
OWNER='37652963a534dde64b055fc16ab405ad86053c51404c133a389b1923daf18719'
INNER='f5cad326ea00f22f8921e82933558b185c7d9082bc0033e0af1ce56a2b30c786'
OUT='DropJudge_RRG11E5_SV_Results.zip'
STARTUP='RUN_STATUS.json RUN_CONTRACT.json INFERENCE_FAILURE.json MODEL_IDENTITY.json GPU_BEFORE.json SERVER.log SERVER_LAUNCH.json HEALTH.json RESOURCE_RELEASE.json'.split()
ZERO='ATTEMPTS.jsonl RESULTS.jsonl SV_ANSWERS.jsonl ACTIONS_9600.jsonl PREDICTION_LOCK.json HEALTH.json WRITER.lock'.split()
def clean(run):
    for n in ZERO:need(not os.path.lexists(run/n),'existing evidence or writer: '+n)
    need(not list(run.glob('R2_*')),'prior R2 execution evidence')
def check_zero(status,fail,released,launch,pid=PID):
    need(status['status']=='PARTIAL_OR_BLOCKED' and status['new_retry_count']==status['cache_count']==0 and status['logical_planned']==1592,'original status')
    for row in (status,fail):
        need(row['actual_attempts']==row['recorded_responses']==0 and row['error']=="ValueError('task vLLM exited before ready')",'not the zero-request startup failure')
    need(fail['automatic_retry'] is False and status['resource_release']==released and released['stopped'] is True and released['exit_code']==1 and released['pid']==launch['pid']==pid and launch['task_owned'] is True,'release mismatch')
def zip_members(zpath):
    side=Path(str(zpath)+'.sha256')
    need(not zpath.is_symlink() and not side.is_symlink() and side.read_text().split()==[digest(zpath),zpath.name],'blocked ZIP sha256')
    with zipfile.ZipFile(zpath) as z:
        need(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),'blocked CRC')
        hashes={}
        for line in z.read('RESULT_SHA256SUMS').decode().splitlines():
            h,n=line.split('  ',1)
            need(Path(n).name==n and n not in hashes and sha(z.read(n))==h,'blocked member integrity')
            hashes[n]=h
        need(set(z.namelist())==set(hashes)|{'RESULT_SHA256SUMS'},'blocked member roster')
        return hashes
def original(e5):
    clean(RUN)
    need(not os.path.lexists(S/OUT) and not os.path.lexists(S/'R2_ONCE.json') and not list(S.glob('R2_infer*')),'prior launch or completed result')
    need(e5.package()==MAN,'frozen manifest')
    _,_,tasks=e5.inputs()
    need(len(tasks)==1592,'wrong E4 tasks')
    old=S/'DropJudge_RRG11E5_SV_Results_Blocked.zip'
    hashes=zip_members(old)
    expected=set(STARTUP)-{'SERVER.log','HEALTH.json'}|{'PREFLIGHT.json','FRAME_AUDIT.jsonl','PREPARED_REQUESTS.jsonl','infer_HOST.json','infer_ERROR.log'}
    need(set(hashes)==expected,'blocked ZIP roster differs')
    for n,h in hashes.items():
        p=(S if n.startswith('infer_') else RUN)/n
        need(p.resolve()==p and p.is_file() and digest(p)==h,'changed original evidence '+n)
    need((RUN/'SERVER.log').resolve()==RUN/'SERVER.log' and digest(RUN/'SERVER.log')==SERVER,'startup trace differs')
    check_zero(*(read(RUN/n) for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json','SERVER_LAUNCH.json')))
    h=read(S/'infer_HOST.json');auth=read(S/'INFER_ONCE.json')
    need(h['status']=='BLOCKED' and h['inference_authorized'] is True and h['worker_uid']==64211 and h['package_sha256']==MAN and h['started_unix']==1798182395.3612573,'wrong run')
    need(auth['budget']==1592 and auth['gpu_index']==0 and OWNER in auth['owner_approval_reference'],'original approval')
    c=read(RUN/'RUN_CONTRACT.json');pr=read(S/'prepare_HOST.json')
    need(c['package_sha256']==pr['package_sha256']==MAN and pr['status']=='PREPARED_NO_VLM' and
         pr['preflight_sha256']==c['preflight_sha256']==hashes['PREFLIGHT.json'] and c['model_identity_sha256']==hashes['MODEL_IDENTITY.json'] and
         c['e4_tasks_sha256']==e5.TASKSHA and c['max_new_attempts']==1592 and c['cache']==0 and
         c['actual_launch_command'][3]==str(MODEL) and c['revision']==e5.t.REV,'original contract binding')
    return dict(blocked_sha256=digest(old),startup_log_sha256=SERVER,original_host_sha256=hashes['infer_HOST.json'],
                authorization_sha256=digest(S/'INFER_ONCE.json'),previous_requests=0,previous_responses=0,
                preflight_sha256=hashes['PREFLIGHT.json'],model_identity_sha256=hashes['MODEL_IDENTITY.json'],max_new_attempts=1592)

R1ZIP='a47b0ca57497aa80d53a0f4a0a9d895f2b90c5807f1d68bf11a5a009cf3fcdd5'
R1LOG='ee4225c8209b72a51cca27e5d57b23e034024827f472d4f3c4a689c663327866'
def both(e5):
    out=original(e5)
    blocked=S/'DropJudge_RRG11E5_R1_Blocked.zip'
    need(digest(blocked)==R1ZIP,'not the reported R1 archive')
    hashes=zip_members(blocked)
    paths={'R1_ONCE.json':S/'R1_ONCE.json','infer_HOST.json':S/'R1_infer_HOST.json'}
    for n in ('PREFLIGHT.json','PREPARED_REQUESTS.jsonl','FRAME_AUDIT.jsonl'):paths[n]=RUN/n
    for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json'):paths['STARTUP0_'+n]=RUN/n
    for n in STARTUP:
        if n not in ('SERVER.log','HEALTH.json'):paths[n]=RUN/('R1_'+n)
    need(set(paths)==set(hashes),'unexpected R1 archive roster')
    for n,p in paths.items():
        need(p.resolve()==p and digest(p)==hashes[n],'R1 evidence changed '+n)
    need(not os.path.lexists(RUN/'R1_HEALTH.json') and digest(RUN/'R1_SERVER.log')==R1LOG,'wrong R1 log or healthy startup')
    check_zero(*(read(paths[n]) for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json','SERVER_LAUNCH.json')),pid=229696)
    gate=read(paths['R1_ONCE.json']);host=read(paths['infer_HOST.json'])
    need(host['status']=='BLOCKED' and host['marker_sha256']==hashes['R1_ONCE.json'] and host['inference_authorized'] is True and
         gate['owner']==OWNER and gate['previous_requests']==0 and gate['max_new_attempts']==1592 and
         gate['preflight_sha256']==out['preflight_sha256'] and gate['blocked_sha256']==out['blocked_sha256'],'R1 permit mismatch')
    need(hashes['MODEL_IDENTITY.json']==out['model_identity_sha256'],'model identity differs')
    out.update(r1_zip_sha256=R1ZIP,r1_once_sha256=hashes['R1_ONCE.json'],r1_server_sha256=R1LOG,r1_requests=0,r1_responses=0)
    return out

def check_pre(p,binding):
    need(p['status']=='R2_PREFLIGHT_PASS' and p['requests']==0 and p['binding']==binding and p['prefix']==binding['prefix'],'preflight binding changed')
    a,b,c=p['probes']
    for v in (a,c):
        need((v['python'],v['numpy'],v['numba'],v['vllm'],v['uid'])==('3.12.3','2.2.6','0.61.2','0.12.0',64211),'runtime version or UID mismatch')
    need(a['isolated']==1 and c['isolated']==0 and c['gpu_worker_import'] and c['verified_prepared']==1592 and c['files']==14 and c['gt_reads']==0,'R1 replay check')
    d=b['driver'];cmod=b['c_extension']
    need(cmod['loaded'] and cmod['compiled'] and cmod['gcc_sha256']==binding['compiler_sha256'] and
         d['vlm_requests']==0 and d['cold_cache'] and d['cuda_utils_loaded'] and d['kernel_copy_16_pass'] and d['backend']=='cuda','Triton cold compilation required')
