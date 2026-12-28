"""In-memory transport only. Temporary data, no service start, no external network."""
import tempfile,unittest,json,sys,os,contextlib,io,hashlib,base64,csv,shutil,subprocess
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import recover as h,guard as g,compat
TMP=tempfile.TemporaryDirectory()
e=h.fixed(Path(TMP.name)/'pkg')
import transport_r2 as t
def tearDownModule():TMP.cleanup()
class Check(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
        self.s=Path(d.name).resolve();self.run=self.s/'work/run';self.run.mkdir(parents=True)
    def test_frozen_source_delta(self):
        source=(e.ROOT/'transport.py').read_text()
        v=source[source.index('def infer(args):'):]+'\n'
        src=(e.ROOT/'e5.py').read_text()
        v+=src[src.index('def finalize('):src.index('def worker(')]
        for n in g.STARTUP:v=v.replace("'"+n+"'","'R2_"+n+"'")
        v=v.replace("'path_migration_only':True","'path_migration_only':False,'recovery':'E5_R2_CPATH_PY3123','prior_attempts':0")
        actual=Path(t.__file__).read_text()
        self.assertEqual(v,actual[actual.index('def infer(args):'):])
    def test_frozen_routes(self):
        f,l,ts=e.inputs()
        self.assertEqual([len(f),len(l['D1']),len(ts),len(set(l['old'])&set(l['new']))],[400,9600,1592,188])
    def test_blocked_state(self):
        rel={'stopped':True,'exit_code':1,'pid':g.PID};launch={'pid':g.PID,'task_owned':True}
        fail=dict(actual_attempts=0,recorded_responses=0,error="ValueError('task vLLM exited before ready')",automatic_retry=False)
        status=dict(**fail,status='PARTIAL_OR_BLOCKED',logical_planned=1592,new_retry_count=0,cache_count=0,resource_release=rel)
        g.check_zero(status,fail,rel,launch)
        for row,k,v in [(status,'actual_attempts',1),(fail,'recorded_responses',1),(status,'error','other'),(fail,'automatic_retry',True),(rel,'stopped',False),(launch,'pid',55)]:
            with patch.dict(row,{k:v}):self.assertRaises(ValueError,g.check_zero,status,fail,rel,launch)
    def test_original_archive_chain(self):
        import host
        status=dict(actual_attempts=0,recorded_responses=0,error="ValueError('task vLLM exited before ready')",automatic_retry=False)
        release=dict(stopped=True,exit_code=1,pid=g.PID)
        for n,v in [('INFERENCE_FAILURE.json',status),('RESOURCE_RELEASE.json',release),('SERVER_LAUNCH.json',dict(pid=g.PID,task_owned=True)),
                    ('RUN_STATUS.json',dict(**status,status='PARTIAL_OR_BLOCKED',logical_planned=1592,new_retry_count=0,cache_count=0,resource_release=release)),
                    ('PREFLIGHT.json',{}),('MODEL_IDENTITY.json',{}),('GPU_BEFORE.json',{})]:h.write(self.run/n,v)
        for n in ('FRAME_AUDIT.jsonl','PREPARED_REQUESTS.jsonl','SERVER.log'):(self.run/n).write_text('fixture')
        pre=g.digest(self.run/'PREFLIGHT.json')
        h.write(self.run/'RUN_CONTRACT.json',dict(package_sha256=g.MAN,preflight_sha256=pre,model_identity_sha256=g.digest(self.run/'MODEL_IDENTITY.json'),e4_tasks_sha256=e.TASKSHA,max_new_attempts=1592,cache=0,actual_launch_command=['','','',str(g.MODEL)],revision=e.t.REV))
        h.write(self.s/'prepare_HOST.json',dict(package_sha256=g.MAN,preflight_sha256=pre,status='PREPARED_NO_VLM'))
        h.write(self.s/'INFER_ONCE.json',dict(budget=1592,gpu_index=0,owner_approval_reference=g.OWNER))
        h.write(self.s/'infer_HOST.json',dict(status='BLOCKED',package_sha256=g.MAN,inference_authorized=True,worker_uid=64211,started_unix=1798182395.3612573))
        (self.s/'infer_ERROR.log').touch()
        with contextlib.redirect_stdout(io.StringIO()):host.collect(self.run,self.s,'infer',False)
        with patch.multiple(g,S=self.s,RUN=self.run,SERVER=g.digest(self.run/'SERVER.log')):
            self.assertEqual(g.original(e)['previous_requests'],0)
            (self.run/'RUN_STATUS.json').write_text('modified')
            self.assertRaises(ValueError,g.original,e)
    def test_r1_pair(self):
        import zipfile
        path=self.s/'DropJudge_RRG11E5_R1_Blocked.zip'
        original=dict(blocked_sha256='orig',preflight_sha256='prep',model_identity_sha256='mock')
        self.assertFalse((self.s/'R2_ONCE.json').exists())
        rel=dict(stopped=True,exit_code=1,pid=229696)
        err=dict(actual_attempts=0,recorded_responses=0,error="ValueError('task vLLM exited before ready')",automatic_retry=False)
        gate=dict(owner=g.OWNER,previous_requests=0,max_new_attempts=1592,preflight_sha256='prep',blocked_sha256='orig')
        h.write(self.s/'R1_ONCE.json',gate)
        rows={'R1_ONCE.json':self.s/'R1_ONCE.json','infer_HOST.json':self.s/'R1_infer_HOST.json'}
        h.write(rows['infer_HOST.json'],dict(status='BLOCKED',marker_sha256=g.digest(rows['R1_ONCE.json']),inference_authorized=True))
        for n in ('FRAME_AUDIT.jsonl','PREPARED_REQUESTS.jsonl','PREFLIGHT.json'):
            rows[n]=self.run/n;rows[n].touch()
        for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json'):
            rows['STARTUP0_'+n]=self.run/n;rows['STARTUP0_'+n].touch()
        for n in g.STARTUP:
            if n in ('HEALTH.json','SERVER.log'):continue
            rows[n]=self.run/('R1_'+n)
            h.write(rows[n],{'RUN_STATUS.json':dict(**err,status='PARTIAL_OR_BLOCKED',new_retry_count=0,cache_count=0,logical_planned=1592,resource_release=rel),
                             'INFERENCE_FAILURE.json':err,'RESOURCE_RELEASE.json':rel,'SERVER_LAUNCH.json':dict(task_owned=True,pid=229696)}.get(n,{}))
        original['model_identity_sha256']=g.digest(rows['MODEL_IDENTITY.json'])
        (self.run/'R1_SERVER.log').write_text('fixture')
        with zipfile.ZipFile(path,'x') as z:
            for n,p in rows.items():z.write(p,n)
            z.writestr('RESULT_SHA256SUMS',''.join(g.digest(p)+'  '+n+'\n' for n,p in rows.items()))
        Path(str(path)+'.sha256').write_text(g.digest(path)+'  '+path.name)
        with patch.multiple(g,S=self.s,RUN=self.run,R1ZIP=g.digest(path),R1LOG=g.digest(self.run/'R1_SERVER.log'),original=lambda e:dict(original)):
            self.assertEqual(g.both(e)['r1_requests'],0)
            (self.run/'R1_HEALTH.json').touch()
            self.assertRaises(ValueError,g.both,e)
            (self.run/'R1_HEALTH.json').unlink()
            (self.run/'R1_RUN_STATUS.json').write_text('changed')
            self.assertRaises(ValueError,g.both,e)
    def test_preflight_binding(self):
        binding=dict(compiler_sha256='x',prefix='foo')
        v=dict(python='3.12.3',numpy='2.2.6',numba='0.61.2',vllm='0.12.0',uid=64211)
        a=dict(v,isolated=1);b=dict(c_extension=dict(compiled=True,loaded=True,gcc_sha256='x'),
            driver=dict(vlm_requests=0,cold_cache=True,cuda_utils_loaded=True,kernel_copy_16_pass=True,backend='cuda'))
        c=dict(v,isolated=0,gpu_worker_import=True,verified_prepared=1592,files=14,gt_reads=0)
        r=dict(status='R2_PREFLIGHT_PASS',requests=0,probes=[a,b,c],binding=binding,prefix='foo')
        g.check_pre(r,binding)
        for row,key,bad in [(r,'requests',1),(a,'uid',0),(c,'gt_reads',1),(b['driver'],'kernel_copy_16_pass',False),
                            (b['driver'],'cuda_utils_loaded',False),(b['c_extension'],'loaded',False)]:
            with patch.dict(row,{key:bad}):self.assertRaises(ValueError,g.check_pre,r,binding)
        self.assertRaises(ValueError,g.check_pre,r,dict(binding,compiler_sha256='y'))
    def test_header_rejections(self):
        import headers
        prefix=self.s/'cpython'
        binary=prefix/'bin/python3.12'
        binary.parent.mkdir(parents=True);binary.write_bytes(b'fixture')
        self.assertRaises(ValueError,headers.inspect,prefix,Path(sys.executable),(3,12,3))
        self.assertRaises(ValueError,headers.inspect,prefix,binary,(3,12,3))
        inc=prefix/'include/python3.12';(inc/'cpython').mkdir(parents=True)
        for n in ('Python.h','pyconfig.h','cpython/object.h'):(inc/n).touch()
        (inc/'patchlevel.h').write_text('#define PY_MAJOR_VERSION 3\n#define PY_MINOR_VERSION 12\n#define PY_MICRO_VERSION 2\n')
        self.assertRaises(ValueError,headers.inspect,prefix,binary,(3,12,3))
        self.assertEqual(headers.inspect(prefix,binary,(3,12,2)),inc)
    def test_task_cpath(self):
        with patch.dict(os.environ,{'CPATH':'/untrusted'}):
            self.assertEqual(h.env_for(dict(ld_library_path=None))['CPATH'],str(g.INC))
    def test_prefix_and_distinct_runtime(self):
        self.assertIn('R1_compat',str(g.VENV))
        self.assertIn('R2_compat',str(g.INC))
        self.assertNotEqual(g.FIX,g.VENV.parent)
    def test_prior_request(self):
        g.clean(self.run)
        for n in g.ZERO+['R2_RUN_STATUS.json','R2_SERVER.log']:
            p=self.run/n;p.touch()
            self.assertRaises(ValueError,g.clean,self.run)
            p.unlink()
    def test_original_server_log_preserved(self):
        (self.run/'SERVER.log').write_text('fixture log')
        (self.run/'RUN_STATUS.json').write_text('original')
        g.clean(self.run);self.assertTrue((self.run/'SERVER.log').exists())
    def test_once(self):
        h.write(self.s/'R2_ONCE.json',dict(fixture=True))
        self.assertRaises(FileExistsError,h.write,self.s/'R2_ONCE.json',{})
    def test_no_second_launch(self):
        with patch.object(e,'fence',return_value={}),patch.object(t.subprocess,'Popen') as popen:
            (self.run/'R2_RUN_STATUS.json').touch()
            self.assertRaises(ValueError,t.infer,SimpleNamespace(run=self.run,confirm_execute='E5_1592',approval_reference='fixture'))
            popen.assert_not_called()
    def test_compat_layout(self):
        src=self.s/'source';base=self.s/'base';target=self.s/'env'
        for p in (base/'bin',base/compat.SITE/'numpy-2.3.5.dist-info',base/compat.SITE/'numba',base/compat.SITE/'vllm'):p.mkdir(parents=True)
        (base/'bin/python').symlink_to(Path(sys.executable).resolve())
        (base/'bin/vllm').touch()
        (base/'pyvenv.cfg').write_text('home = '+str(Path(sys.executable).resolve().parent)+'\ninclude-system-site-packages = false\n')
        files={'numpy/__init__.py':"__version__='fixture'",'numpy/_multiarray_umath.cpython-312.so':'fake','numpy.libs/x':'fake','numpy-2.2.6.dist-info/METADATA':'Version: 2.2.6\n'}
        for name,data in files.items():
            q=src/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(data)
        record='numpy-2.2.6.dist-info/RECORD'
        with (src/record).open('w') as f:
            w=csv.writer(f)
            for name,data in files.items():w.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(data.encode()).digest()).decode().rstrip('='),len(data)])
            w.writerow([record,'',''])
        try:
            detail=compat.build(base,src,target)
            self.assertEqual(detail['numpy_files'],5)
            self.assertEqual(detail,compat.build(base,src,target))
            if sys.version_info[:2]==(3,12):
                for flags in [[],['-I']]:
                    val=subprocess.check_output([target/'bin/python',*flags,'-B','-c','import numpy;print(numpy.__version__)'],text=True)
                    self.assertEqual(val.strip(),'fixture')
            (src/'numpy/__init__.py').write_text('changed')
            self.assertRaises(ValueError,compat.numpy_files,src)
        finally:
            for p in [target,*target.rglob('*')]:
                if p.is_dir() and not p.is_symlink():p.chmod(0o755)
    def simulate(self,mode):
        f,l,tasks=e.inputs();run=self.run
        calls=[];req={'mock':True}
        prepared=[dict(key=a['key'],rank=a['rank'],mode='NEW',image_shas=['fake1','fake2'],payload_sha=t.digest(req)) for a in tasks]
        t.writel(run/'PREPARED_REQUESTS.jsonl',prepared)
        t.writej(run/'PREFLIGHT.json',{'mock':True})
        (run/'FRAME_AUDIT.jsonl').touch()
        for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json','SERVER.log'):
            (run/n).write_text('original fixture')
            (run/('R1_'+n)).write_text('prior fixture')
        h.write(self.s/'R2_PREFLIGHT.json',{'fixture':True})
        def send(method,path,body=None,timeout=180):
            if method=='GET':return 200,json.dumps({'data':[{'id':t.MODEL}]})
            calls.append(body)
            if mode=='timeout':raise TimeoutError('synthetic')
            raw='{}' if mode=='smoke' or len(calls)==2 else '{"answer":"unsure"}'
            return 200,json.dumps({'model':t.MODEL,'choices':[{'message':{'content':raw},'finish_reason':'stop'}]})
        args=SimpleNamespace(run=run,confirm_execute='E5_1592',approval_reference='fixture',model_dir=run,gpu_index=0)
        with contextlib.ExitStack() as stack:
            for obj,k,v in [(h,'RUN',run),(h,'S',self.s),(e,'prepared_for_run',lambda r:(tasks,tasks,{},t.ix(prepared))),(t,'launch_cmd',lambda m:['mock']),(t,'load_request',lambda *a:req),(e,'fence',lambda:{}),(t,'fence',lambda:{}),(t,'verify_model',lambda m:{}),(t,'gpu_check',lambda i:{}),(t,'free_port',lambda:None),(t,'http',send),(t,'own_listener',lambda p:None),(t,'stop_owned',lambda p:{'stopped':True}),(t,'cmdout',lambda a:''),(t.importlib.metadata,'version',lambda n:'0.12.0'),(t.subprocess,'Popen',lambda *a,**kw:SimpleNamespace(pid=42,poll=lambda:None)),(os,'fsync',lambda f:None)]:
                stack.enter_context(patch.object(obj,k,v))
            stack.enter_context(patch.dict(os.environ,{},clear=True))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            h.write(self.s/'R2_ONCE.json',{'fixture':True})
            if mode!='ok':
                self.assertRaises(ValueError,t.infer,args)
                self.assertEqual(len(calls),1);self.assertFalse((run/'PREDICTION_LOCK.json').exists())
                h.write(self.s/'R2_infer_HOST.json',dict(status='BLOCKED'))
                self.assertTrue(h.collect(False).is_file())
            else:
                t.infer(args);t.finalize(run)
                self.assertEqual(len(calls),1592)
                self.assertEqual(len(t.readl(run/'ACTIONS_9600.jsonl')),9600)
                self.assertEqual(t.readj(run/'PREDICTION_LOCK.json')['answer_counts']['invalid'],1)
                h.write(self.s/'R2_infer_HOST.json',dict(status=h.OK,package_sha256=g.MAN,inference_authorized=True,fixture=True))
                p=h.collect(True);h.verify_result(p,e)
                Path(str(p)+'.sha256').write_text('corrupt')
                self.assertRaises(ValueError,h.verify_result,p,e)
            for n in ('RUN_STATUS.json','INFERENCE_FAILURE.json','RESOURCE_RELEASE.json','SERVER.log'):
                self.assertEqual((run/n).read_text(),'original fixture')
    def test_transport_failure(self):self.simulate('timeout')
    def test_bad_smoke(self):self.simulate('smoke')
    def test_complete_synthetic(self):self.simulate('ok')
if __name__=='__main__':unittest.main()
