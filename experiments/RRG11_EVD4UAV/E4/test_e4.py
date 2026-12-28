"""Only synthetic CPU fixtures plus previously locked no-label cache audit."""
import copy,hashlib,io,json,tempfile,unittest
from pathlib import Path
from PIL import Image
import numpy as np
from route_eval import model_contract,router_contract,lock_routes,TH
from freeze_e4 import feature_rows,route_detail,task_rows
from audit_d1 import ROOT,sha,roster,D1_SHA
from run_transfer import globalstats,verified_image
from feature_contract import detector,shape_boxes,G,D
class T(unittest.TestCase):
    def fixture(self,n=10):
        m=model_contract()[0];f=dict(zip(m['features'],m['scaler_mean']))
        f.update(score_d1=.01,global_score=.01,local_score=0.,crop_padding_ratio=.1)
        rf={"margin":abs(.01-TH),"presence_disagreement":True,"class_disagreement":False,"low_conf_evidence":True,"min_box_area_ratio_4r_sq":.001,"boundary_gap_norm":0.,"crop_padding_ratio":.1,"quality":{"quality_flags":["crop_padding"]}}
        return [{"id":f"x{i:02d}","image_id":"synthetic","d1_action":"PASS","d1_valid":True,"score_d1":.01,"m1_features":dict(f),"router_features":dict(rf)} for i in range(n)]
    def test_exact_source_code(self):
        s=json.loads((ROOT/'provenance/RRG05_SOURCE.json').read_text())
        for n in ('feature_contract.py','run_transfer.py'):self.assertEqual(sha(ROOT/n),s['members'][n])
        self.assertEqual(sha(ROOT/'frozen/source_models.json'),s['members']['data/source_models.json'])
        self.assertEqual(len(model_contract()),5);self.assertEqual(router_contract()['params']['first_round_review_budget'],.1)
    def test_true_routes_equal_budget(self):
        rows=self.fixture();rows[9]['m1_features']['nearest_distance_capped_r']=0.
        lock,details=route_detail(rows,10)
        self.assertEqual(lock['K'],1);self.assertEqual(lock['old'],['x00']);self.assertEqual(lock['new'],['x09']);self.assertEqual(lock['union'],['x00','x09'])
        self.assertEqual(len(details),10)
    def test_tie_deterministic(self):
        rows=self.fixture();a,_=route_detail(rows,10);b,_=route_detail(list(reversed(rows)),10)
        for k in ('S0','old','new','union'):self.assertEqual(a[k],b[k])
        self.assertEqual(a['new'],['x00'])
    def test_confirm_preserved(self):
        rows=self.fixture();rows[9].update(d1_action='CONFIRM',d1_valid=False,score_d1=None,m1_features=None,router_features=None)
        rows[8].update(d1_action='NONPASS',d1_valid=True,score_d1=.9,m1_features=None,router_features=None)
        lock,d=route_detail(rows,10);self.assertEqual(lock['M1']['x09'],'CONFIRM');self.assertEqual(lock['M1']['x08'],'NONPASS');self.assertFalse({'x08','x09'}&set(lock['union']))
    def test_zero_no_refill(self):
        rows=self.fixture()
        for r in rows:r.update(d1_action='CONFIRM',d1_valid=False,score_d1=None,m1_features=None,router_features=None)
        with self.assertRaises(ValueError):lock_routes(rows,10)
    def test_no_outcome_field(self):
        r=self.fixture();r[0]['label']='positive'
        with self.assertRaises(ValueError):lock_routes(r,10)
    def test_missing_feature_rejected(self):
        r=self.fixture();del r[0]['m1_features']['brightness_mean_luma_u8']
        with self.assertRaises(ValueError):lock_routes(r,10)
    def test_frozen_image_fixture(self):
        with tempfile.TemporaryDirectory() as t:
            a=np.arange(30*40*3,dtype=np.uint16).reshape(30,40,3).astype('uint8');im=Image.fromarray(a)
            p=Path(t)/'fixture.jpg';im.save(p,quality=90)
            with Image.open(p) as x:rgb=x.convert('RGB')
            m={'image_sha256':sha(p),'image_rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'image_width':40,'image_height':30}
            q=verified_image(p,m);g,_=globalstats(q)
            self.assertEqual(set(g),set(G));self.assertTrue(all(np.isfinite(list(g.values()))))
            m['image_rgb_sha256']='0'*64
            with self.assertRaises(ValueError):verified_image(p,m)
    def test_detector_contract(self):
        g,n=shape_boxes([[1,1,2,2,.12,4],[0,0,0,2,.4,4]]);self.assertEqual(n,1)
        l,n=shape_boxes([]);o=detector(g,l,2,2,1.,.1)
        self.assertEqual(set(o),set(D));self.assertEqual(o['score_d1'],.12);self.assertEqual(o['near_count_1p5r'],1)
    def test_cache_hash_and_counts(self):
        a=json.loads((ROOT/'cache/CACHE_AUDIT.json').read_text());self.assertEqual(a['source_archive_sha256'],D1_SHA)
        self.assertEqual(a['cache_sha256'],sha(ROOT/'cache/D1_BLIND_CACHE.jsonl'))
        self.assertEqual(a['s0_sha256'],sha(ROOT/'cache/S0_960.txt'));self.assertEqual(a['max_valid_score_padding_recompute_abs_error'],0.)
        self.assertEqual((a['D1_actions']['PASS'],a['D1_actions']['CONFIRM'],a['s0_count']),(7007,336,960))
    def test_roster(self):
        f,q=roster();self.assertEqual((len(f),len(q)),(400,9600))
    def test_task_union_dedup(self):
        f,q=roster();k=list(q)[0];lock={'union':[k],'old':[k],'new':[k]}
        t=task_rows(lock,q,f);self.assertEqual(len(t),1);self.assertTrue(t[0]['original_selected'] and t[0]['risk_selected']);self.assertEqual(t[0]['key'],k+'|S-V')
    def test_feature_projection(self):
        row=self.fixture()[0];m=row['m1_features'];c={k:row[k] for k in ('id','image_id','d1_action','d1_valid','score_d1','router_features')}
        c['detector_features']={k:m[k] for k in D}
        self.assertEqual(feature_rows([c],{'synthetic':{k:m[k] for k in G}})[0],row)
if __name__=='__main__':unittest.main()
