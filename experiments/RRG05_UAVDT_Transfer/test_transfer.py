import io,json,math,tempfile,unittest
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from run_transfer import *
class TransferTest(unittest.TestCase):
    def setUp(self):
        self.data=Path(__file__).parent/'data'
        self.models=model_roster(json.loads((self.data/'source_models.json').read_text()))
    def test_frozen_data_identity(self):
        ds=verify_data(self.data);self.assertEqual(ds['source_models.json'],'6868c610c049556d25d0fba0e5a5bda872e530810eda10a8515282ea38153fe0')
        self.assertEqual(len(self.models['M1']),5)
    def test_feature_order(self):
        self.assertEqual(len(COLUMNS['M1']),12);self.assertEqual(len(COLUMNS['M3']),20)
    def test_raw_threshold_and_tie(self):
        mm={'B':[{'fold':i,'features':['x'],'threshold':i} for i in range(1,6)]}
        out=decide('PASS',mm,{'x':3})
        self.assertEqual(out['B_votes'],3);self.assertEqual(out['B_majority'],'CONFIRM');self.assertEqual(out['B_fold3'],'CONFIRM')
        self.assertEqual(decide('PASS',mm,{'x':2.99})['B_majority'],'PASS')
    def test_disabled_threshold(self):
        mm={'B':[{'fold':i,'features':['x'],'threshold':None} for i in range(1,6)]}
        self.assertEqual(decide('PASS',mm,{'x':1})['B_majority'],'PASS')
    def test_keep_nonpass(self):
        for action in ['NONPASS','CONFIRM']:
            out=decide(action,self.models)
            self.assertTrue(all(out[n]==action for n in POLICY_NAMES))
            self.assertTrue(all(out[k] is None for k in out if '_risk' in k))
    def test_logistic_scaling(self):
        r={'features':['x'],'scaler_mean':[10],'scaler_scale':[2],'coef':[4],'intercept':-4}
        self.assertAlmostEqual(risk(r,{'x':12}),.5)
        self.assertEqual(risk(r,{'x':-1000}),0.)
    def test_constant_image_stats(self):
        rgb=Image.new('RGB',(80,80),(100,100,100));g,gray=globalstats(rgb)
        self.assertEqual([g[k] for k in G],[0.,100.,0.,0.,0.])
        r,_=localstats(gray,40,40,10)
        self.assertEqual([r[k] for k in R],[100.,0.,0.,0.,100.,0.,0.,0.])
    def test_image_identity_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.png';rgb=Image.new('RGB',(8,8),(2,3,4));rgb.save(p)
            m={'image_sha256':file_sha(p),'image_width':8,'image_height':8,'image_rgb_sha256':sha(rgb.tobytes())}
            self.assertEqual(verified_image(p,m).size,(8,8))
            with self.assertRaises(ValueError):verified_image(p,{**m,'image_rgb_sha256':'0'*64})
            with self.assertRaises(ValueError):verified_image(p,{**m,'image_sha256':'0'*64})
            with self.assertRaises(ValueError):verified_image(p.parent/'absent.png',m)
    def test_manifest_pass_inventory(self):
        m=unique(readcsv(self.data/'manifest.csv'));d=unique(readcsv(self.data/'detector_features_pass_only.csv'))
        self.assertEqual(Counter(x['d1_action'] for x in m.values()),{'PASS':13391,'NONPASS':9673,'CONFIRM':936})
        self.assertEqual(set(d),{k for k in m if m[k]['d1_action']=='PASS'})
    def test_evaluator_synthetic_counts(self):
        # Synthetic constructed totals, never evaluating or scoring actual target labels.
        p={};l={}
        for lab,num,passed,withdraw in [('positive',3273,122,31),('negative',14101,10915,420),('unresolved',6626,2354,12)]:
            for i in range(num):
                k=f'{lab}_{i}';g=str(i%20);a='PASS' if i<passed else 'NONPASS'
                p[k]={'id':k,'d1_action':a,'source_group_id':g}|{n:'CONFIRM' if i<withdraw else a for n in POLICY_NAMES}
                l[k]={'id':k,'group':g,'label':lab,**{n:a for n in ('historical_U','historical_S','historical_U_wide')}}
        metrics,groups,loo,paired,b=evaluate(p,l);x=metrics[0]
        self.assertEqual((x['positive_pass'],x['negative_pass'],x['unresolved_pass'],x['extra_confirm']),(91,10495,2342,463))
        self.assertTrue(x['count_gate']);self.assertEqual(len(groups),480);self.assertEqual(len(loo),480)
        self.assertLessEqual(x['positive_ci_high_pp'],0);self.assertEqual(len(paired),24000)
        p['positive_200']['M1_majority']='PASS'
        with self.assertRaises(ValueError):evaluate(p,l)
if __name__=='__main__':unittest.main(verbosity=2)
