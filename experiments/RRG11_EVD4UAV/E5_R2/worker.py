"""Only the unprivileged E3 identity may run this program."""
import sys,os,json,importlib.metadata as metadata
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
sys.path.insert(0,str(PKG))
import e5
import transport_r2 as r2

def probe(full):
    import numpy as np, numba
    need(np.__version__=='2.2.6' and metadata.version('numpy')=='2.2.6' and
         Path(np.__file__).resolve().is_relative_to(VENV) and Path(sys.prefix)==VENV,'NumPy import path')
    need(metadata.version('vllm')=='0.12.0','vLLM version')
    info={'numpy':np.__version__,'numba':numba.__version__,'vllm':metadata.version('vllm'),
          'python':sys.version.split()[0],'uid':os.getuid(),'isolated':sys.flags.isolated,'numpy_path':np.__file__}
    if full:
        from vllm.v1.spec_decode.ngram_proposer import NgramProposer
        import vllm.v1.worker.gpu_worker
        info['gpu_worker_import']=True
        e5.prepared_for_run(RUN)
        need(MODEL.is_dir() and not os.access(MODEL,os.W_OK),'model directory writable or absent')
        frozen=read(PKG/'frozen/QWEN_SUCCESSFUL_RUN_IDENTITY.json')['files']
        for name,ref in frozen.items():
            path=MODEL/name
            need(not os.access(path,os.W_OK) and digest(path)==ref['sha256'],'model identity '+name)
        need(len(frozen)==14 and r2.verify_model(MODEL)==read(RUN/'MODEL_IDENTITY.json'),'model manifest changed')
        info.update(files=14,verified_prepared=1592,gt_reads=0)
    print('R2_PROBE='+json.dumps(info),flush=True)
def main(mode):
    e5.fence()
    need(e5.package()==MAN and Path(sys.executable)==VENV/'bin/python','wrong runtime/package')
    clean(RUN)
    need(os.environ.get('CPATH')==str(INC) and sys.version_info[:3]==(3,12,3),'compile path or interpreter mismatch')
    if mode=='cuda':
        from headers import cprobe
        c=cprobe(INC,(3,12,3))
        from triton_check import cold_check
        print('R2_PROBE='+json.dumps(dict(c_extension=c,driver=cold_check())),flush=True)
        return
    if mode in ('isolated','probe'):
        probe(mode=='probe')
        return
    need(mode=='run','mode')
    gate=S/'R2_ONCE.json'
    need(gate.is_file() and not gate.is_symlink() and gate.stat().st_uid==0 and not os.access(gate,os.W_OK),'host marker')
    auth=read(gate)
    need(auth['r2_preflight_sha256']==digest(S/'R2_PREFLIGHT.json') and auth['r1_once_sha256']==digest(S/'R1_ONCE.json') and auth['header_path']==str(INC),'prior stage identity')
    need(auth['previous_requests']==0 and auth['max_new_attempts']==1592 and auth['owner']==OWNER and
         auth['startup_log_sha256']==digest(RUN/'SERVER.log') and auth['preflight_sha256']==digest(RUN/'PREFLIGHT.json') and
         auth['worker_sha256']==digest(Path(__file__)) and auth['transport_sha256']==digest(Path(r2.__file__)),'gate binding')
    need(metadata.version('numpy')=='2.2.6','compatibility runtime')
    r2.infer(SimpleNamespace(run=RUN,model_dir=MODEL,gpu_index=0,confirm_execute='E5_1592',approval_reference=auth['owner']))
    r2.finalize(RUN)
if __name__=='__main__':main(sys.argv[1])
