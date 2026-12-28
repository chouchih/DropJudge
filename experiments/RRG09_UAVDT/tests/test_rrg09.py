import unittest, sys, io, json, tempfile, importlib.util
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rrg09 as c
from PIL import Image
from run_e2_train_reference import make_request
class TestContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames,cls.sel,cls.new,cls.cache,cls.refs=c.load_inputs()
    def test_exact_roster_partition(self):
        self.assertEqual((len(self.frames),len(self.sel),len(self.new),len(self.cache),len(self.refs)),(1000,2299,1858,441,853))
        self.assertEqual(len({x['id'] for x in self.sel}),2299)
    def test_no_gt_in_worklist(self):
        self.assertTrue(all(set(x)=={'id','image_id','image_name','image_sha256','image_rgb_sha256','image_width','image_height','cx','cy','radius','rank','key','mode'} for x in self.sel))
    def test_cached_valid(self):
        self.assertEqual(sum(c.validate_result(v['attempt'],v['result'])['valid'] for v in self.cache.values()),441)
    def test_raw_render_and_request_schema(self):
        im=Image.new('RGB',(1024,540),(127,133,115))
        a=c.raw_views(im,[85.33333333333333,67.5,43.2]);b=c.raw_views(im,[85.33333333333333,67.5,43.2])
        self.assertEqual(a,b);self.assertEqual(len(a),2)
        req=c.request_from_views(a)
        old={**req,'response_format':{},'messages':[{'role':'user','content':req['messages'][0]['content'][:2]+[{'type':'text','text':'original R00'}]}]}
        self.assertEqual(req,make_request(old,'S-V'))
        self.assertEqual(req['temperature'],0.0);self.assertEqual(req['max_tokens'],1024)
        self.assertEqual(Image.open(io.BytesIO(a[0])).size,(1024,540))
    @unittest.skipUnless(importlib.util.find_spec('cv2'),'local cv2 absent; real original renderer checked on server preflight')
    def test_original_renderer_equivalence(self):
        im=Image.new('RGB',(1024,540),(127,133,115))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'views';p.mkdir()
            req,shas=c.historical_exact(im,[85.33333333333333,67.5,43.2],p)
            self.assertEqual(req,c.request_from_views(c.raw_views(im,[85.33333333333333,67.5,43.2])))
            self.assertEqual(len(shas),2)
    def test_query_clipping_rejection(self):
        with self.assertRaises(ValueError):c.raw_views(Image.new('RGB',(20,20)),[3,3,9])
    def test_image_identity(self):
        im=Image.new('RGB',(20,20));b=io.BytesIO();im.save(b,format='PNG');data=b.getvalue()
        row={'image_id':'synthetic','file_sha256':c.sha(data),'rgb_sha256':c.sha(im.tobytes()),'width':20,'height':20}
        self.assertEqual(c.verify_image(data,row).size,(20,20))
        with self.assertRaises(ValueError):c.verify_image(data,{**row,'rgb_sha256':'wrong'})
    def test_actions(self):
        for a in ('NONPASS','CONFIRM'):self.assertEqual(c.action_for(a,'no',True),a)
        self.assertEqual(c.action_for('PASS','NOT_QUERIED',False),'PASS')
        for a,exp in [('yes','NONPASS'),('no','PASS'),('unsure','CONFIRM'),('invalid','CONFIRM')]:
            self.assertEqual(c.action_for('PASS',a,True),exp)
        with self.assertRaises(ValueError):c.action_for('PASS','NOT_QUERIED',True)
    def test_response_parser(self):
        a={'key':'synthetic|S-V'}
        for raw,ans in [('{"answer":"yes"}','yes'),('{"answer":"no"}','no'),('{"answer":"unsure"}','unsure'),('{"answer":"yes","answer":"no"}','invalid'),('{"answer":"maybe"}','invalid')]:
            b={'id':'synthetic_response','model':c.MODEL,'choices':[{'message':{'content':raw},'finish_reason':'stop'}],'usage':None}
            r=c.make_result(a,200,json.dumps(b),0)
            self.assertEqual(r['parsed']['answers']['answer'],ans)
        b['model']='wrong'
        with self.assertRaises(ValueError):c.make_result(a,200,json.dumps(b),0)
        self.assertNotIn('parsed',c.make_result(a,503,'unavailable',0))
    def test_cache_tamper(self):
        a=next(iter(self.cache.values()));r={**a['result'],'attempt_sha':'bad'}
        with self.assertRaises(ValueError):c.validate_result(a['attempt'],r)
    def test_duplicate_record(self):
        with self.assertRaises(ValueError):c.ix([{'key':'a'},{'key':'a'}])
    def test_missing_reply_block(self):
        with self.assertRaises(ValueError):c.freeze_actions(self.sel,self.new,self.cache,{},{},{},{})
    def test_all_new_synthetic_no_yes_bounds(self):
        # Mock response actions in memory ONLY. These are NOT real inference results.
        base=c.readc(ROOT/'evaluation_only/baseline_actions.csv')
        labels=c.ix(c.readc(ROOT/'evaluation_only/labels.csv'),'id')
        chosen={x['id'] for x in self.sel}
        for answer,target in [('no',(29,100,135)),('yes',(88,1292,742))]:
            ans={x['key']:answer for x in self.new}
            ans.update({k:r['result']['parsed']['answers']['answer'] for k,r in self.cache.items()})
            rows=[]
            for r in base:
                a=c.action_for(r['M1'],ans.get(r['id']+'|S-V','NOT_QUERIED'),r['id'] in chosen)
                rows.append({**r,'label':labels[r['id']]['label'],'M1_RISK_SV':a})
            met,_,_,_=c.group_metrics(rows,('D1','M1','ORIGINAL','U','S','U-wide','M1_RISK_SV'))
            old=met[2];self.assertEqual((old['positive_pass'],old['negative_pass']),(87,10742));self.assertEqual(old['positive_ci_high'],0.0)
            self.assertAlmostEqual(old['negative_ci_low'],-1.608,places=3)
            m=met[-1];self.assertEqual((m['positive_withdrawn_vs_D1'],m['negative_lost_vs_D1'],m['unresolved_withdrawn_vs_D1']),target)
    def test_full_synthetic_ledger_and_tamper(self):
        # No network, no writes. All new records are synthetic test objects.
        cc={'fixture':True};aa={};rr={};pp={}
        for x in self.new:
            k=x['key'];q={'key':k,'rank':x['rank'],'payload_sha':'fixture','image_shas':['fixture','fixture'],'contract_sha':c.digest(cc)}
            aa[k]=q;pp[k]=q
            rr[k]=c.make_result(q,200,json.dumps({'id':k,'model':c.MODEL,'choices':[{'message':{'content':'{"answer":"no"}'},'finish_reason':'stop'}],'usage':None}),0)
        for k,v in self.cache.items():pp[k]=v['attempt']
        ans=c.freeze_actions(self.sel,self.new,self.cache,aa,rr,pp,cc);self.assertEqual(len(ans),2299)
        k=next(iter(aa));broken={**aa,k:{**aa[k],'payload_sha':'tampered'}}
        with self.assertRaises(ValueError):c.freeze_actions(self.sel,self.new,self.cache,broken,rr,pp,cc)
    def test_frozen_model_metadata(self):
        m=c.readj(ROOT/'frozen/OFFICIAL_MODEL_METADATA.json');self.assertEqual(m['resolved_revision'],c.REV)
        shards=[x for x in m['files'].values() if x['official_lfs_sha256']]
        self.assertEqual((len(shards),sum(x['size_bytes'] for x in shards)),(4,17534339512))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):c.verify_model(Path(d))
if __name__=='__main__':unittest.main()
