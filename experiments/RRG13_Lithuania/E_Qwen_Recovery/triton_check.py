"""Real Triton cold-cache driver and kernel probe. No model or dataset inputs."""
import os,tempfile
from pathlib import Path
from transport import require as need, fsha as digest
def cold_check():
    import sys
    need('triton' not in sys.modules,'cold compiler process required')
    with tempfile.TemporaryDirectory(prefix='dj-triton-check-') as folder:
        os.environ['TRITON_CACHE_DIR']=folder
        events=[]
        def observe(event,args):
            if event=='subprocess.Popen' and len(args)>=2 and isinstance(args[1],(tuple,list)):
                if any(str(x).endswith('/cuda_utils.c') for x in args[1]):
                    events.append('cuda_utils.c')
        sys.addaudithook(observe)
        import torch,triton
        need(torch.cuda.is_available() and torch.cuda.device_count()==1,'expected one visible GPU')
        target=triton.runtime.driver.active.get_current_target()
        need(target.backend=='cuda','wrong backend')
        from probe_kernel import copy16
        x=torch.arange(16,device='cuda',dtype=torch.int32)
        y=torch.zeros_like(x)
        copy16[(1,)](x,y,num_warps=1)
        torch.cuda.synchronize()
        need(torch.equal(y,x),'kernel output mismatch')
        artifacts={q.name:digest(q) for q in Path(folder).rglob('*.so')}
        # The driver loads the native helper dynamically. Some Triton versions rename the cache file.
        maps=Path('/proc/self/maps').read_text()
        need(events or any('cuda_utils' in n for n in artifacts) or any(folder in l and 'cuda_utils' in l for l in maps.splitlines()),'no fresh CUDA helper evidence')
        return {'triton':triton.__version__,'torch':str(torch.__version__),'backend':str(target.backend),
                'gpu':torch.cuda.get_device_name(0),'cold_cache':True,'cuda_utils_loaded':True,
                'helper_compiler_observed':bool(events),'compiled_extensions':artifacts,'kernel_copy_16_pass':True,'vlm_requests':0}

if __name__=='__main__':print(cold_check())
