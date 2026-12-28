import json,tempfile,unittest,threading,io,sys,importlib.util,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler,HTTPServer
from PIL import Image
import e5,transport as t,host
from e2_core import prompt,schema
class Tests(unittest.TestCase):
    def test_locked_roster(self):
        f,l,q=e5.inputs();self.assertEqual((len(f),len(l['D1']),len(q)),(400,9600,1592));self.assertEqual(len(set(a['image_id'] for a in q)),346)
    def test_arm_counts(self):
        f,l,q=e5.inputs();self.assertEqual(sum(x['original_selected'] for x in q),890);self.assertEqual(sum(x['risk_selected'] for x in q),890);self.assertEqual(sum(x['risk_selected'] and x['original_selected'] for x in q),188)
    def test_contract(self):
        c=t.readj(t.ROOT/'frozen/FROZEN_S_CONTRACT.json');p=c['prompt_schema']['S-V']
        self.assertEqual((c['model'],c['revision'],c['max_tokens'],p['prompt'],p['schema']),(t.MODEL,t.REV,1024,prompt('S-V'),schema('S-V')))
        self.assertEqual(t.CAP,1592);self.assertEqual(t.CACHE,0)
    def test_launch(self):
        c=t.readj(t.ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')['actual_launch_command'];old=t.readj(t.ROOT/'frozen/QWEN_SUCCESSFUL_RUN_IDENTITY.json')
        with patch.object(Path,'is_file',return_value=True):self.assertEqual(t.launch_cmd(Path('/fixture'))[4:],c[4:])
        self.assertEqual(c.count(t.REV),3)
        self.assertNotIn('--generation-config',c);self.assertEqual(c[c.index('--max-model-len')+1],'8192');self.assertEqual(c[c.index('--limit-mm-per-prompt')+1],'{"image":2,"video":0}')
        meta=t.readj(t.ROOT/'frozen/OFFICIAL_MODEL_METADATA.json')
        self.assertEqual(set(old['files']),set(meta['files']))
        for n,r in old['files'].items():
            a=meta['files'][n];self.assertEqual(r['size_bytes'],a['size_bytes'])
            if a['official_lfs_sha256']:self.assertEqual(a['official_lfs_sha256'],r['sha256'])
    def test_no_gpu_default(self):
        for mode,key,reference in [('prepare','E5_1592','approval'),('infer','','approval'),('infer','E5_1592','')]:
            self.assertFalse(host.approved(SimpleNamespace(mode=mode,confirm_execute=key,approval_reference=reference)))
    def test_bad_switch_never_launch(self):
        with self.assertRaises(ValueError):t.infer(SimpleNamespace(confirm_execute='RRG09_1858'))
    def test_geometry_and_payload(self):
        im=Image.new('RGB',(1920,1080),(60,70,80))
        for j in range(4):
            for i in range(6):
                b=t.raw_views(im,((i+.5)*320,(j+.5)*270,86.4))
                self.assertEqual(len(b),2);self.assertEqual(Image.open(io.BytesIO(b[0])).size,(1280,720));self.assertEqual(max(Image.open(io.BytesIO(b[1])).size),640)
                req=t.request_from_views(b);self.assertEqual([x['type'] for x in req['messages'][0]['content']],['image_url','image_url','text'])
                self.assertEqual(req['messages'][0]['content'][-1]['text'],prompt('S-V'))
                self.assertNotIn('risk_selected',t.canonical(req));self.assertNotIn('original_selected',t.canonical(req))
    @unittest.skipUnless(importlib.util.find_spec('cv2') is not None,'cv2 unavailable here; run the full historical path on server')
    def test_full_server_renderer(self):
        im=Image.new('RGB',(1920,1080),(30,40,50))
        with tempfile.TemporaryDirectory() as d:
            views=Path(d)/'views';views.mkdir()
            for q in [(160,135,86.4),(1760,945,86.4),(800,405,86.4)]:
                req,hs=t.historical_exact(im,q,views);self.assertEqual(len(hs),2);self.assertEqual(t.load_request(Path(d),{'image_shas':hs,'payload_sha':t.digest(req)}),req)
    def test_cropped_invalid(self):
        with self.assertRaises(ValueError):t.raw_views(Image.new('RGB',(20,20)),(0,0,3))
    def test_view_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);(run/'views').mkdir();hs=[t.sha(x) for x in [b'one',b'two']]
            for h in hs:(run/'views'/(h+'.jpg')).write_bytes(b'bad')
            with self.assertRaises(ValueError):t.load_request(run,{'image_shas':hs,'payload_sha':'x'})
    def test_duplicate_keys(self):
        r={'key':'fixture','rank':1,'mode':'NEW','image_shas':['x','y']}
        with self.assertRaises(ValueError):e5.check_prepared([r,r],[r,r])
    def test_smoke_parser(self):
        for v in ('yes','no','unsure'):self.assertTrue(t.parse('S-V',json.dumps({'answer':v}),'stop')['valid'])
        for raw in ('{"answer":"yes","answer":"no"}','{"answer":"yes","extra":1}','{}','not-json'):self.assertFalse(t.parse('S-V',raw,'stop')['valid'])
        self.assertFalse(t.parse('S-V','{"answer":"no"}','length')['valid'])
    def test_raw_envelope(self):
        a={'key':'fixture'};b=json.dumps({'model':t.MODEL,'choices':[{'message':{'content':'{"answer":"no"}'},'finish_reason':'stop'}]})
        r=t.make_result(a,200,b,0.5);self.assertTrue(t.validate_result(a,r)['valid']);r['response_text']='{}'
        with self.assertRaises((KeyError,ValueError)):t.validate_result(a,r)
    def test_later_invalid_is_confirm(self):
        l={'D1':{'a':'PASS','b':'CONFIRM','c':'NONPASS','d':'PASS'},'M1':{'a':'PASS','b':'CONFIRM','c':'NONPASS','d':'PASS'},'image_id':{k:'frame' for k in 'abcd'},'union':['a','d'],'old':['a'],'new':['a','d']}
        x=e5.compose(l,{'a':'invalid','d':'yes'})
        self.assertEqual([r['M1_RISK_SV'] for r in x],['CONFIRM','CONFIRM','NONPASS','NONPASS']);self.assertEqual(x[-1]['ORIGINAL_M1_SV'],'PASS')
        with self.assertRaises(ValueError):e5.compose(l,{'a':'yes'})
    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):t.verify_model(Path(d))
    def test_mock_http_single_call(self):
        with patch.object(t.http_client,'HTTPConnection') as http:
            c=http.return_value;c.getresponse.return_value.status=200;c.getresponse.return_value.read.return_value=b'{}'
            self.assertEqual(t.http('POST','/v1/chat/completions',{'synthetic':1}),(200,'{}'));http.assert_called_once_with('127.0.0.1',8000,timeout=180);c.request.assert_called_once();c.close.assert_called_once()
    def test_result_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r=p/'run';r.mkdir()
            for n in ['PREFLIGHT.json','PREPARED_REQUESTS.jsonl','FRAME_AUDIT.jsonl','secret.jpg','SERVER.log']:(r/n).write_bytes(b'fixture')
            host.collect(r,p,'prepare',True)
            with zipfile.ZipFile(next(p.glob('*.zip'))) as z:self.assertEqual(set(z.namelist()),{'PREFLIGHT.json','PREPARED_REQUESTS.jsonl','FRAME_AUDIT.jsonl','RESULT_SHA256SUMS'})
    def test_gpu_safeguard(self):
        info='0, id, GPU, 32000, 31000, 0'
        with patch.object(t,'cmdout',side_effect=[info,'id, 42, 128']):
            with self.assertRaises(ValueError):t.gpu_check(0)
    def test_no_prior_launch_replay(self):
        with tempfile.TemporaryDirectory() as d,patch.object(e5,'fence',return_value={}),patch.object(t,'http') as http:
            run=Path(d);(run/'ATTEMPTS.jsonl').write_bytes(b'previous')
            with self.assertRaises(ValueError):t.infer(SimpleNamespace(run=run,confirm_execute='E5_1592',approval_reference='synthetic unit test'))
            http.assert_not_called()
    def mock_session(self,mode):
        from contextlib import ExitStack
        req={'fixture':True};tasks=[{'key':'T'+str(i),'rank':i} for i in (1,2)]
        pp={k['key']:{'payload_sha':t.digest(req),'image_shas':['a','b']} for k in tasks}
        def send(method,path,body=None,timeout=180):
            if method=='GET':return 200,json.dumps({'data':[{'id':t.MODEL}]})
            calls.append(body)
            if mode=='timeout':raise TimeoutError('fixture')
            if mode=='http':return 503,'busy'
            if mode=='envelope':return 200,'{}'
            raw='{}' if mode=='invalid_first' or len(calls)==2 else '{"answer":"yes"}'
            return 200,json.dumps({'model':t.MODEL,'choices':[{'message':{'content':raw},'finish_reason':'stop'}]})
        calls=[]
        with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
            run=Path(d);args=SimpleNamespace(confirm_execute='E5_1592',approval_reference='synthetic local test',run=run,model_dir=run,gpu_index=0)
            (run/'PREFLIGHT.json').write_text('{}')
            for obj,n,val in [(t,'CAP',2),(t,'LOGICAL',2),(t,'fsha',lambda p:'a'*64),(t,'verify_model',lambda p:{}),(t,'gpu_check',lambda i:{}),(t,'free_port',lambda:None),(t,'launch_cmd',lambda p:['fixture']),(t,'http',send),(t,'load_request',lambda run,row:req),(t,'own_listener',lambda p:None),(t,'stop_owned',lambda p:{'stopped':True}),(t,'cmdout',lambda cmd:''),(e5,'fence',lambda:None),(e5,'prepared_for_run',lambda p:(tasks,tasks,{},pp)),(t.importlib.metadata,'version',lambda name:'0.12.0'),(t.subprocess,'Popen',lambda *a,**kw:SimpleNamespace(pid=5,poll=lambda:None))]:
                stack.enter_context(patch.object(obj,n,val))
            stack.enter_context(patch.dict(t.os.environ,{},clear=True))
            if mode=='ok':t.infer(args)
            else:
                with self.assertRaises(ValueError):t.infer(args)
            st=t.readj(run/'RUN_STATUS.json')
            self.assertEqual(st['actual_attempts'],len(calls));self.assertEqual(st['new_retry_count'],0)
            self.assertEqual(len(calls),2 if mode=='ok' else 1)
            self.assertEqual(st['status'],'COMPLETE' if mode=='ok' else 'PARTIAL_OR_BLOCKED')
            if mode=='ok':self.assertEqual(st['schema_valid'],1)
    def test_synthetic_smoke_is_reused(self):self.mock_session('ok')
    def test_transport_timeout_stops(self):self.mock_session('timeout')
    def test_http_failure_stops(self):self.mock_session('http')
    def test_invalid_envelope_stops(self):self.mock_session('envelope')
    def test_bad_smoke_stops(self):self.mock_session('invalid_first')
if __name__=='__main__':unittest.main()
