"""All HTTP calls are replaced by local functions. Outputs exist only in temporary directories."""
from execute import *
from types import SimpleNamespace
from unittest.mock import patch
import unittest,tempfile
def envelope(raw='{"answer":"no"}',model=MODEL):
    return 200,canonical(dict(model=model,choices=[{'message':{'content':raw},'finish_reason':'stop'}],id='SYNTHETIC_TEST'))
class T(unittest.TestCase):
    def test_roster(self):
        _,q,l,s,rows=roster()
        self.assertEqual(len(q),10080);self.assertEqual(len(rows),2138)
        self.assertEqual([len(s['Original']&s['Risk']),len(s['Score']&s['Risk']),len(s['Original']&s['Score']),len(set.intersection(*s.values()))],[200,180,526,65])
    def test_no_approval(self):
        self.assertRaises(ValueError,auth,SimpleNamespace(mode='run',approval=None))
    def test_old_approval(self):
        self.assertRaises(ValueError,auth,SimpleNamespace(mode='run',approval='E5_1592'))
    def test_prior(self):
        with patch('execute.ONCE',Path(__file__)):self.assertRaises(ValueError,auth,SimpleNamespace(mode='run',approval=TOKEN))
    def test_qwen_contract(self):
        v=request_from_views([b'1',b'2']);self.assertEqual(v['temperature'],0.0);self.assertEqual(v['max_tokens'],1024)
        self.assertEqual(v['messages'][0]['content'][2]['text'],readj(ROOT/'frozen/FROZEN_S_CONTRACT.json')['prompt_schema']['S-V']['prompt'])
    def test_wrong_model(self):
        self.assertRaises(ValueError,make_result,{'key':'X'},*envelope(model='wrong'),0.)
    def test_fail_closed(self):
        self.assertEqual(visual_action('unsure'),'CONFIRM');self.assertEqual(visual_action('invalid'),'CONFIRM')
        self.assertFalse(parse('S-V','{"answer":"no","answer":"yes"}','stop')['valid'])
    def test_image_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'views').mkdir();(p/'views'/(sha(b'a')+'.jpg')).write_bytes(b'b')
            self.assertRaises(ValueError,load_request,p,dict(image_shas=[sha(b'a')]*2))
    def send(self,d,fn,n,ex=None):
        rows=[dict(key=str(j),rank=j,image_shas=[],payload_sha=digest({})) for j in range(1,n+1)]
        with patch('execute.http',side_effect=fn) as call,patch('execute.load_request',return_value={}):
            args=(d,d,rows,'synthetic',SimpleNamespace(poll=lambda:None))
            if ex:self.assertRaises(ex,collect_payloads,*args)
            else:collect_payloads(*args)
            return call.call_count
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.send(Path(t),lambda *a:envelope('bad'),3,ValueError),1)
    def test_timeout(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.send(Path(t),TimeoutError('synthetic'),2,TimeoutError),1)
            self.assertEqual(len(readl(Path(t)/'ATTEMPTS.jsonl')),1)
            self.assertFalse((Path(t)/'RESULTS.jsonl').exists())
    def test_500(self):
        with tempfile.TemporaryDirectory() as t:self.assertEqual(self.send(Path(t),lambda *a:(500,'error'),3,ValueError),1)
    def test_invalid_second(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.send(Path(t),[envelope(),envelope('bad')],2),2)
            self.assertEqual(readl(Path(t)/'RESULTS.jsonl')[1]['parsed']['answers']['answer'],'invalid')
    def test_full_synthetic_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);con=dict(inputs=BIND,revision=REV,model=MODEL,cap=CAP,retries=0,K=993,synthetic=True)
            writej(d/'CONTRACT.json',con);h=digest(con);aa=[];rr=[]
            for x in roster()[-1]:
                a=dict(x,contract_sha=h);aa.append(a);rr.append(make_result(a,*envelope('{"answer":"yes"}'),0.))
            writel(d/'ATTEMPTS.jsonl',aa);writel(d/'RESULTS.jsonl',rr)
            st=finalize(d);self.assertEqual(st,finalize(d,True))
            self.assertEqual(st['answers'],{'yes':2138})
            for k in ['Risk','Score','Original']:self.assertEqual(st['actions'][k]['PASS'],6435-993)
            append(d/'RESULTS.jsonl',rr[0]);self.assertRaises(ValueError,replay,d)
    def test_archive(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)/'synthetic';d.mkdir();writej(d/'STATUS.json',{'synthetic':True});(d/'views').mkdir()
            (d/'views/x.jpg').write_bytes(b'ignored');pack(d)
            with zipfile.ZipFile(str(d)+'.zip') as z:self.assertEqual(set(z.namelist()),{'STATUS.json','RESULT_SHA256SUMS'})
if __name__=='__main__':unittest.main(verbosity=2)
