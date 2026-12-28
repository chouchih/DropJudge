import unittest,tempfile,json,collections,csv
from pathlib import Path
from freeze_reference import *
from evaluate_reference import counts,boot,load_predictions,evaluate,ARMS
ROOT=Path(__file__).resolve().parents[1]
class PolicyTest(unittest.TestCase):
    def q(self,cat='NO_ANNOTATION_CONTACT',diff=0,group='EVD_COMP_DJI_0365'):
        return dict(candidate=cat,geometry_difference=diff,component=group)
    def f(self,flag=OK_FLAG):return dict(flags=flag)
    def test_dual_empty(self):self.assertEqual(decide(self.q('EMPTY_BOTH'),self.f(),None)[0],U)
    def test_contact_no_negative(self):self.assertEqual(decide(self.q('PARTIAL_OR_UNKNOWN'),self.f(),None)[0],U)
    def test_unmatched_center(self):self.assertEqual(decide(self.q('CENTER_UNSUPPORTED'),self.f(),None)[0],U)
    def test_geometry_diff_even_positive(self):self.assertEqual(decide(self.q('CENTER_SUPPORTED',1),self.f(),None)[0],U)
    def test_night_no_contact(self):self.assertEqual(decide(self.q(group=NIGHT),self.f(),None)[0],U)
    def test_warning_no_contact(self):self.assertEqual(decide(self.q(),self.f('OTHER'),None)[0],U)
    def test_visual_exception(self):self.assertEqual(decide(self.q(),self.f(),dict(observation_code='TEST'))[0],U)
    def test_positive_candidate(self):self.assertEqual(decide(self.q('CENTER_SUPPORTED'),self.f(),None)[0],P)
    def test_negative_assumption(self):
        s,r=decide(self.q(),self.f(),None);self.assertEqual(s,N);self.assertIn('UNVERIFIED',r)
    def test_original_forms(self):
        rows0=[r for f in (ROOT/'reference'/'ORIGINAL_PENDING_FORMS').glob('*.csv') for r in read(f)]
        self.assertEqual(len(rows0),470)
        self.assertTrue(all(r['decision']=='PENDING' and not r['reviewer1'] and not r['reviewer2'] for r in rows0))
    def test_actual_counts(self):
        s=json.loads((ROOT/'cleaned'/'SUMMARY.json').read_text())
        self.assertEqual(s['cleaned_counts'],{P:960,N:6096,U:2544})
        self.assertEqual(s['formal_GT_rows'],0);self.assertEqual(s['confirmed_independent_groups'],0)
        self.assertEqual(s['descriptive_analysis_components'],13);self.assertEqual(s['merged_component_frames'],57)
    def test_rebuild_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            o=Path(d);build(ROOT,o)
            for p in o.iterdir():self.assertEqual(sha(p),sha(ROOT/'cleaned'/p.name))
    def test_paired_counts(self):
        d=[dict(region_id=str(j)) for j in range(4)]
        pred={'0':{'D1':'PASS','M1':'CONFIRM'},'1':{'D1':'NONPASS','M1':'PASS'},'2':{'D1':'PASS','M1':'NONPASS'},'3':{'D1':'PASS','M1':'PASS'}}
        s=counts(d,pred,'D1','M1')
        self.assertEqual((s['baseline_pass'],s['new_pass'],s['pass_withdrawn'],s['pass_introduced'],s['new_confirm']),(3,2,2,1,1))
        self.assertEqual(s['delta_pp'],-25)
    def test_empty_denominator(self):self.assertIsNone(counts([],{},'D1','M1')['delta_pp'])
    def test_bootstrap_missing(self):
        b=boot([dict(n=0,new_pass=0,baseline_pass=0)])
        self.assertEqual(b['valid_draws'],0);self.assertIsNone(b['lower_pp'])
    def test_bootstrap_known(self):
        b=boot([dict(n=20,new_pass=10,baseline_pass=12)])
        self.assertEqual((b['lower_pp'],b['upper_pp']),(-10,-10))
    def test_missing_predictions_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv';write(p,[dict(region_id='r1',**{k:'PASS' for k in ARMS})])
            with self.assertRaises(ValueError):load_predictions(p,{'r1','r2'})
    def test_invalid_action_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv';write(p,[dict(region_id='r1',**{k:'MISSING' for k in ARMS})])
            with self.assertRaises(ValueError):load_predictions(p,{'r1'})
if __name__=='__main__':unittest.main()
