from routes import *
from route_eval import model_contract,TH
from reference import label,S,relation
from sample import spread
from paired import stats,replay
import unittest
def fixture():
    m=model_contract()[0];f=dict(zip(m['features'],m['scaler_mean']))
    f.update(score_d1=.01,global_score=.01,local_score=0.,crop_padding_ratio=.1)
    rf={"margin":abs(.01-TH),"presence_disagreement":True,"class_disagreement":False,"low_conf_evidence":True,"min_box_area_ratio_4r_sq":.001,"boundary_gap_norm":0.,"crop_padding_ratio":.1,"quality":{"quality_flags":["crop_padding"]}}
    return [dict(id=f"x{i:02d}",image_id="synthetic",d1_action="PASS",d1_valid=True,score_d1=.01,m1_features=dict(f),router_features=dict(rf)) for i in range(10)]
class Test(unittest.TestCase):
    def test_spread(self): self.assertEqual(spread([1,2,11,12],2),(1,11))
    def test_spacing(self):self.assertRaises(ValueError,spread,[0,9],2)
    def test_tie(self):self.assertEqual(spread([0,10],1),(0,))
    def test_grid(self):self.assertEqual(len(list(grid(['image']))),24)
    def test_tangent(self):self.assertEqual(relation((6,0,1,2),0,0,5),(False,True))
    def test_center(self):self.assertEqual(relation((3,4,1,2),0,0,5),(True,True))
    def test_empty(self):self.assertEqual(label({},[],0,1,1)['proxy'],'UNRESOLVED')
    def test_cover(self):self.assertEqual(label({},['TEMPORAL_GAP'],1,1,1)['proxy'],'UNRESOLVED')
    def test_alternatives(self):self.assertEqual(label({'x':[(320*S,90*S,3*S,3*S),(400*S,90*S,3*S,3*S)]},[],1,1,0)['reason'],'CENTER_DISAGREEMENT')
    def test_tiny(self):self.assertEqual(label({'x':[(320*S,90*S,S,3*S)]},[],1,1,0)['reason'],'TINY_ONLY')
    def test_any(self):self.assertEqual(label({'x':[(320*S,90*S,3*S,3*S)]},['TEMPORAL_GAP'],1,1,0)['proxy'],'POSITIVE_CANDIDATE')
    def test_route(self):
        rows=fixture();rows[9]['m1_features']['nearest_distance_capped_r']=0
        lock,sets=three(rows,10);self.assertEqual(lock['K'],1);self.assertEqual(sets,dict(Score={'x00'},Original={'x00'},Risk={'x09'}))
        self.assertEqual(three(rows[::-1],10)[1],sets)
    def test_leak(self):
        rows=fixture();rows[0]['gt']='car';self.assertRaises(ValueError,three,rows,10)
    def test_missing(self):self.assertRaises(ValueError,replay,three(fixture(),10)[0],{})
    def test_invalid(self):self.assertEqual(sv_action('PASS','invalid',True),'CONFIRM')
    def test_paired(self):
        rr=fixture();rr[9]['m1_features']['nearest_distance_capped_r']=0
        a,sets=replay(three(rr,10)[0],{'x00':'no','x09':'yes'})
        ref=[dict(id=r['id'],image_id='fixture',group_hint='A',proxy='POSITIVE_CANDIDATE') for r in rr]
        _,s,l=stats(ref,a,sets);self.assertEqual(s[0]['delta_pp'],-10);self.assertEqual(s[1]['lo'],'NA');self.assertEqual(l[0]['delta_pp'],'NA')
if __name__=='__main__':unittest.main(verbosity=2)
