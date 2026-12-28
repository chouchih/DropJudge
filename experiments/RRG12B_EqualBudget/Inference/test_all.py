"""Tests use in-memory callables and temporary ledgers. No service or network."""
import sys,unittest,tempfile,copy,io,contextlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ledger as l
import run
from test_cpu import Checks
def fixture(n):
    j=[];data={}
    for i in range(1,n+1):
        req={'synthetic':i};data[i]=req
        j.append(dict(seq=i,id='TEST-'+str(i),dataset='UAVDT' if i<520 else 'EVD4UAV',payload=l.sha(l.canonical(req).encode())))
    return j,lambda a:data[a['seq']]
def response(i=1,answer='unsure'):
    content=l.canonical(dict(answer=answer))
    return dict(id='TEST-'+str(i),object='chat.completion',model=l.CFG['model'],choices=[dict(index=0,finish_reason='stop',message=dict(role='assistant',content=content))])
def fake(req):return 200,l.canonical(response(req['synthetic']))
class Tests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup);self.out=Path(td.name)
    def data(self,k):return l.rows((self.out/k).read_bytes())
    def test_frozen(self):
        self.assertEqual(len(l.frozen()),842)
        self.assertEqual(l.load(l.ROOT/'lock.json')['previous'],2347)
    def test_modified_rank(self):
        j=l.frozen();j[0]['rank']+=1
        with self.assertRaises(ValueError):l.validate(j,l.load(l.ROOT/'lock.json'))
    def test_reordering(self):
        j=l.frozen();j[:2]=j[1::-1]
        with self.assertRaises(ValueError):l.validate(j,l.load(l.ROOT/'lock.json'))
    def test_gate(self):
        for txt,flag in [(None,None),('批准 RRG-11E5 Qwen 1592','RRG12B_842_ONCE'),('不批准 RRG-12B Qwen 842 零重试','RRG12B_842_ONCE')]:
            with self.assertRaises(ValueError):run.approval(txt,flag)
    def test_once(self):
        f=self.out/'once';l.once(f,{'x':1})
        with self.assertRaises(FileExistsError):l.once(f,{'x':2})
        self.assertEqual(l.load(f),{'x':1})
    def test_same_payload(self):
        j,get=fixture(2);j[1]['payload']=j[0]['payload']
        with self.assertRaises(ValueError):l.run_list(j,self.out,get,fake)
        self.assertFalse(list(self.out.iterdir()))
    def test_too_many(self):
        j,get=fixture(843)
        with self.assertRaises(ValueError):l.run_list(j,self.out,get,fake)
        self.assertFalse(list(self.out.iterdir()))
    def test_wrong_body(self):
        j,_=fixture(1)
        with self.assertRaises(ValueError):l.run_list(j,self.out,lambda x:{},fake)
        self.assertEqual((self.out/'ATTEMPTS.jsonl').stat().st_size,0)
    def test_unsure(self):
        self.assertEqual(l.parsed(200,l.canonical(response()))[0],'unsure')
    def test_bad_http(self):
        j,get=fixture(2)
        with self.assertRaises(ValueError):l.run_list(j,self.out,get,lambda _: (503,'diagnostic'))
        self.assertEqual(len(self.data('ATTEMPTS.jsonl')),1)
        self.assertFalse(self.data('RESPONSES.jsonl')[0]['valid'])
        self.assertNotIn('diagnostic',(self.out/'RESPONSES.jsonl').read_text())
    def test_bad_message(self):
        for value in ('{"answer":"yes","answer":"no"}','{"answer":"YES"}','{}','no','{"answer":"yes","extra":1}'):
            r=response();r['choices'][0]['message']['content']=value
            with self.assertRaises(ValueError):l.parsed(200,l.canonical(r))
    def test_nonstop(self):
        r=response();r['choices'][0]['finish_reason']='length'
        with self.assertRaises(ValueError):l.parsed(200,l.canonical(r))
    def test_model(self):
        r=response();r['model']='other'
        with self.assertRaises(ValueError):l.parsed(200,l.canonical(r))
    def test_failed_smoke(self):
        j,get=fixture(3);calls=[]
        def fail(req):
            self.assertEqual(len(self.data('ATTEMPTS.jsonl')),1)
            calls.append(req);raise TimeoutError
        with self.assertRaises(TimeoutError):l.run_list(j,self.out,get,fail)
        with self.assertRaises(FileExistsError):l.run_list(j,self.out,get,fail)
        self.assertEqual(len(calls),1)
        self.assertFalse((self.out/'PREDICTION_LOCK.json').exists())
    def test_duplicate_response(self):
        j,get=fixture(3)
        with self.assertRaises(ValueError):l.run_list(j,self.out,get,lambda req:fake({'synthetic':1}))
        self.assertEqual(len(self.data('ATTEMPTS.jsonl')),2)
    def test_tamper(self):
        j,get=fixture(2);l.run_list(j,self.out,get,fake)
        a=self.data('ATTEMPTS.jsonl');r=self.data('RESPONSES.jsonl')
        with self.assertRaises(ValueError):l.replay(j,a,r[:-1])
        with self.assertRaises(ValueError):l.replay(j,a,r[::-1])
        r[0]['response_text']+=' '
        with self.assertRaises(ValueError):l.replay(j,a,r)
    def test_incomplete(self):
        j,get=fixture(2);l.run_list(j,self.out,get,fake)
        with self.assertRaises(ValueError):l.final_data(j,lambda n:(self.out/n).read_bytes())
    def test_only_synthetic_end_to_end(self):
        j,get=fixture(842)
        with contextlib.redirect_stdout(io.StringIO()):l.run_list(j,self.out,get,fake)
        data,meta=l.final_data(j,lambda n:(self.out/n).read_bytes())
        self.assertEqual(len(l.rows(data)),842)
        self.assertEqual(meta['attempts'],842)
        self.assertEqual(meta['answers_by_dataset'],dict(UAVDT={'unsure':519},EVD4UAV={'unsure':323}))
        self.assertEqual([i['seq'] for i in self.data('ATTEMPTS.jsonl')],list(range(1,843)))
if __name__=='__main__':unittest.main(verbosity=2)
