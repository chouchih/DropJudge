import unittest,numpy as np
from run_rrg03 import choose,metric,auc_pair,group_auc,CANDIDATES
class Tests(unittest.TestCase):
    def test_no_positive_disables(self):
        t,b,_=choose(np.array([.9,.8]),np.array(['negative','unresolved']),100);self.assertIsNone(t);self.assertEqual(b,3)
    def test_inclusive_tie_not_split(self):
        t,b,_=choose(np.array([.9,.9,.8]),np.array(['positive','negative','positive']),20);self.assertIsNone(t)
    def test_optimal_and_unresolved_budget(self):
        t,b,tr=choose(np.array([.9,.8,.7,.6]),np.array(['positive','unresolved','negative','positive']),34);self.assertEqual(t,.6);self.assertEqual(b,1);self.assertEqual(tr[-1]['extra_confirm'],4)
    def test_tie_cost_then_threshold(self):
        t,b,_=choose(np.array([.9,.8,.7]),np.array(['positive','unresolved','negative']),100);self.assertEqual(t,.9)
    def test_total_negative_denominator(self):
        t,b,_=choose(np.array([1.,.5]),np.array(['negative','positive']),34);self.assertEqual(b,1);self.assertEqual(t,.5)
    def test_metric(self):
        self.assertEqual(metric(np.array(['positive','negative','unresolved']),np.array([True,False,True])),{'positive_withdrawn':1,'negative_lost':0,'unresolved_withdrawn':1,'extra_confirm':2})
    def test_auc_ties(self):
        self.assertEqual(auc_pair(np.array([.7,.7,.3]),np.array(['positive','negative','negative'])),(1.5,2))
    def test_within_group(self):
        a=group_auc(np.array([.9,.1,.5,.5]),np.array(['positive','negative','positive','negative']),np.array(['a','a','b','b']),np.ones(4,bool));self.assertEqual(a['macro'],.75);self.assertEqual(a['pairs'],2)
    def test_dimension_contract(self):
        self.assertEqual([len(CANDIDATES[m]) for m in ['M0','M1','M2','M3']],[5,12,13,20])
if __name__=='__main__':unittest.main()
