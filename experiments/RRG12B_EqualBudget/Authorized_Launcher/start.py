"""One approved run on the original DropJudge host. Default is offline check."""
from pathlib import Path
import argparse,hashlib,io,json,os,subprocess,sys,tempfile,zipfile
HERE=Path(__file__).resolve().parent
INNER="DropJudge_RRG12B_842_Execution.zip"
INNER_SHA="3ab4a55b63bdfd231cf546bfcc49fd180c2957c4154cc0f3acf5f43e04607c2c"
NOTE_SHA="9081971205faa702e641c384219d2b25e552e4d5b2e72545ab6145e2ec193da5"
STAGE=Path("/var/tmp/DropJudge_RRG12B_842_Run1")
RESULT=STAGE/"DropJudge_RRG12B_842_Results.zip"
BLOCK=STAGE/"DropJudge_RRG12B_842_Blocked.zip"
def need(v,m):
    if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def checked(q,expected):
    need(q.is_file() and not q.is_symlink(),q.name+' missing or symlink')
    b=q.read_bytes();need(sha(b)==expected,q.name+' hash mismatch');return b
def unpack(dest):
    text=checked(HERE/'OWNER_TEXT.txt',NOTE_SHA).decode('utf-8').removesuffix('\n')
    with zipfile.ZipFile(io.BytesIO(checked(HERE/INNER,INNER_SHA))) as z:
        need(len(z.infolist())==len(set(z.namelist()))==25 and z.testzip() is None,'inner archive')
        z.extractall(dest)
    return text
def step(dest,script,*args):
    command=[sys.executable,'-I','-B',script,*[str(x) for x in args]]
    code=subprocess.run(command,cwd=dest,stdin=subprocess.DEVNULL).returncode
    need(code==0,'failed '+script+' '+(str(args[0]) if args else 'tests')+' rc='+str(code))
def mode_for_stage(stage):
    if not os.path.lexists(stage):return 'fresh'
    need(stage.is_dir() and stage.resolve()==stage,'unexpected stage or symlink')
    if (stage/RESULT.name).is_file():return 'verify-only'
    raise RuntimeError('Existing stage or partial attempt. Do not touch it. No new launch allowed.')
def verify_final(dest):
    step(dest,'run.py','verify-result','--result',RESULT)
    with zipfile.ZipFile(RESULT) as z:
        gate=json.loads(z.read('ONCE.json'));summary=json.loads(z.read('SUMMARY.json'))
        lock=json.loads(z.read('PREDICTION_LOCK.json'))
        need(gate['approval_sha256']==NOTE_SHA,'receipt belongs to another authorization')
        need(lock['status']==summary['status']=='RRG12B_LOCKED_NO_GT' and
             lock['valid']==lock['attempts']==842 and lock['retries']==0,'invalid lock')
        need({k:sum(v.values()) for k,v in lock['answers_by_dataset'].items()}=={'UAVDT':519,'EVD4UAV':323},'dataset totals')
    print('VERIFIED LOCK ONLY | NO GT',RESULT,str(RESULT)+'.sha256',flush=True)
def check_inputs(legacy,args):
    need(sys.platform=='linux' and os.geteuid()==0,'original Linux host root launcher required')
    need(sys.version_info[:3]==(3,12,3),'use the existing server Python 3.12.3')
    import PIL
    need(PIL.__version__=='13.0.0','use existing Pillow 13.0.0 in isolated mode')
    rt=legacy.load(legacy.ROOT/'runtime.json')
    cmd=rt['actual_launch_command']
    u=args.uavdt or legacy.U
    e=args.evd or legacy.E
    for q in (u,e,legacy.RT,legacy.INC/'Python.h',Path(cmd[0]),Path(cmd[1]),Path(cmd[3])):
        need(q.exists(),'missing original input or runtime '+str(q))
    need(Path(cmd[3]).is_dir() and legacy.load(legacy.RT)['status']=='HOST_RUNTIME_RELOCATION_PASS_NO_INFERENCE','prior host runtime unavailable')
    return u.resolve(),e.resolve()
def idle():
    from local_service import gpu_check,free_port
    free_port()
    g=gpu_check(0)
    print("GPU 0 idle and local service port free",g['free_MiB'],'MiB',flush=True)
def dispatch(dest,text,args):
    sys.path.insert(0,str(dest))
    import run as legacy
    need(legacy.ROOT==dest and legacy.STAGE==STAGE,'different deployment path')
    legacy.approval(text,'RRG12B_842_ONCE')
    step(dest,'run.py','verify')
    step(dest,'test_all.py')
    if args.mode=='check':
        print('OFFLINE CHECK ONLY. No real model calls. No stage created.')
        return
    state=mode_for_stage(STAGE)
    if state=='verify-only':
        print('Prior result found. Verifying only. No launch.')
        verify_final(dest);return
    need(args.mode=='execute','no result archive found')
    u,e=check_inputs(legacy,args)
    idle()
    step(dest,'run.py','stage','--uavdt',u,'--evd',e)
    legacy.check_stage(legacy.verify_files())
    idle()
    print('One run only. First smoke included. No request retry.',flush=True)
    step(dest,'run.py','run-once','--confirm','RRG12B_842_ONCE','--owner-text',text)
    verify_final(dest)
def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('mode',choices=['check','execute','verify-only'],nargs='?',default='check')
    p.add_argument('--uavdt',type=Path);p.add_argument('--evd',type=Path)
    a=p.parse_args()
    need(sys.flags.isolated and sys.dont_write_bytecode,'invoke python3 -I -B start.py')
    os.umask(0o077)
    # Private transient copy of launcher code only. All run markers, evidence and payloads persist on the original host.
    with tempfile.TemporaryDirectory(prefix='RRG12B_launcher_') as td:
        dest=Path(td).resolve()
        text=unpack(dest)
        dispatch(dest,text,a)
if __name__=='__main__':
    try:main()
    except (Exception,KeyboardInterrupt) as err:
        print('STOP | No automatic retry. Preserve the original directory.',type(err).__name__,str(err),file=sys.stderr)
        if BLOCK.is_file():print('Blocked receipt:',BLOCK,file=sys.stderr)
        sys.exit(1)
