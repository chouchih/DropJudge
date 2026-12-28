"""Offline tests and checks of the published CSV files. No model dependencies."""
import sys,unittest,copy,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as e
from evaluate import v,c,R,S,ROOT,U,E
class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt,cls.new=e.raw_results(e.ZIP)
        cls.locks=c.locked(e.I/'locked')
        cls.summary=ROOT/'results/summary'
        cls.priv=ROOT/'results/private'
    def test_inputs(self):e.verify_inputs()
    def test_outputs(self):c.verify(ROOT/'results')
    def test_job_reorder(self):
        j=v.frozen();j[0],j[1]=j[1],j[0]
        with self.assertRaises(ValueError):v.validate(j,v.load(v.ROOT/'lock.json'))
    def test_new_counts(self):
        self.assertEqual(self.receipt['answers_by_dataset'],{U:dict(no=457,yes=62),E:dict(no=306,yes=17)})
    def test_action(self):
        self.assertEqual([e.action(x) for x in ('yes','no','unsure')],['NONPASS','PASS','CONFIRM'])
        with self.assertRaises(ValueError):e.action('MISSING')
    def test_wrong_status(self):
        with self.assertRaises(ValueError):v.parsed(503,'{}')
    def test_duplicate_key(self):
        with self.assertRaises(ValueError):v.strict('{"answer":"yes","answer":"no"}')
    def test_corrupt_response(self):
        with zipfile.ZipFile(e.ZIP) as z:
            a=v.rows(z.read('ATTEMPTS.jsonl'));b=v.rows(z.read('RESPONSES.jsonl'))
        b[5]['response_text']+=' '
        with self.assertRaises(ValueError):v.replay(v.frozen(),a,b)
    def test_id_validation(self):
        with self.assertRaises(ValueError):c.unique([{'id':'a'},{'id':'a'}])
    def test_incomplete(self):
        with self.assertRaises(ValueError):e.partition(['a','b'],{'a'},set())
    def test_overlap(self):
        with self.assertRaises(ValueError):e.partition(['a','b'],{'a'},{'a','b'})
    def test_outside(self):
        with self.assertRaises(ValueError):e.partition(['a','b'],{'a'},{'b','c'})
    def test_cache_binding(self):
        for d,n in ((U,1780),(E,567)):
            _,_,a=e.prepare(d,self.locks[d],self.new[d])
            self.assertEqual(sum(t['origin']=='cache' for t in a.values()),n)
    def test_rank_error(self):
        x=copy.deepcopy(self.new[E]);x[next(iter(x))]['rank']+=1
        with self.assertRaises(ValueError):e.prepare(E,self.locks[E],x)
    def test_quantile(self):self.assertAlmostEqual(e.quantile_sorted([0,4],.975),3.9)
    def test_zero_denominator(self):
        z=e.boot([1,0],[10,0],[[(1,2)],[(0,2)]])
        self.assertEqual(z,dict(lo_pp=10.,hi_pp=10.,valid_draws=1,zero_denom=1))
        self.assertEqual(e.rate(0,0),'NA')
    def test_ratio_of_sums(self):
        self.assertAlmostEqual(e.boot([1,0],[2,98],[[(0,1),(1,1)]])['lo_pp'],1.)
    def test_main_table(self):
        a=[i for i in c.read(self.summary/'paired.csv') if i['scope']=='frozen' and i['comparator']==S]
        self.assertEqual([(i['dataset'],i['state'],int(i['delta_n'])) for i in a],
           [(U,'positive',-30),(U,'negative',-7),(U,'unresolved',-85),(E,'positive',3),(E,'negative',13),(E,'unresolved',6)])
    def test_cluster_intervals(self):
        for t in c.read(self.summary/'paired.csv'):
            self.assertEqual(int(t['valid_draws'])+int(t['zero_denom']),2000)
            self.assertEqual(int(t['delta_n']),int(t['risk_only_pass'])-int(t['comparator_only_pass']))
    def test_loo(self):
        a=[i for i in c.read(self.summary/'leave_one_out.csv') if i['omitted']=='M0701' and i['comparator']==S and i['state']=='positive']
        self.assertEqual([int(t['delta_n']) for t in a],[-10])
    def test_audit_link(self):
        a=c.read(self.priv/'EVD4UAV_positive_discordance_review.csv')
        self.assertEqual(len(a),3);self.assertEqual(len({t['group'] for t in a}),3)
        self.assertTrue(all(t['review_X']==t['review_Y']=='yes/yes/yes' and t['reviewed_state']=='positive' for t in a))
    def test_new_positives(self):
        a=c.read(self.priv/'joined_3189.csv')
        self.assertEqual([sum(t['state']==s and t['origin']=='new' and t['answer']=='yes' for t in a) for s in e.STATES],[4,50,25])
    def test_sensitivity_fixed_actions(self):
        allrows=c.read(self.summary/'metrics.csv')
        for m in e.ARMS:
            self.assertEqual(len({sum(int(t['PASS']) for t in allrows if t['scope']==s and t['policy']==m and t['dataset']==E)
                                  for s in ('frozen','target_only','target_and_supplement')}),1)
if __name__=='__main__':unittest.main(verbosity=2)
