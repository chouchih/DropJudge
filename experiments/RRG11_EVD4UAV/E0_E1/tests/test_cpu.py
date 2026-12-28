import unittest,tempfile,random,sys,io,hashlib,csv,json,collections,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from common import *
from e1_sample import *
from e0_native import text_diagnostic,image_sig,selected_members,verify_file,xml_diagnostic
from e0_replay import pair_screen,selected_plan
from e1_review_gate import reviewed,templates,current_inputs,gate
class TestE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rs,cls.edges=load_blind();cls.pan,cls.gs=plan(cls.rs,cls.edges)
    def test_reference(self):verify_reference()
    def test_roster(self):self.assertEqual(len(self.rs),10049)
    def test_blind_fields(self):self.assertEqual(set(self.rs[0]),set(IMAGE_FIELDS))
    def test_components(self):
        by,g=components(self.rs,self.edges);self.assertEqual((len(by),len(g)),(33,14))
    def test_panel_count(self):self.assertEqual(len(self.pan),400)
    def test_all_groups(self):self.assertEqual(len({x['candidate_group'] for x in self.pan}),14)
    def test_group_quotas(self):self.assertEqual(set(collections.Counter(x['candidate_group'] for x in self.pan).values()),{28,29})
    def test_clip_coverage(self):self.assertEqual(len({x['prefix'] for x in self.pan}),33)
    def test_unique(self):self.assertEqual(len({x['file_sha256'] for x in self.pan}),400)
    def test_repeat(self):
        x=self.rs.copy();random.Random(4).shuffle(x)
        self.assertEqual(plan(x,self.edges[::-1])[0],self.pan)
    def test_gap(self):
        b=collections.defaultdict(list)
        for r in self.pan:b[r['prefix']].append(r['frame_index'])
        self.assertTrue(all(y-x>=2 for v in b.values() for x,y in zip(sorted(v),sorted(v)[1:])))
    def test_count_insufficient(self):
        with self.assertRaises(ValueError):allocate(5,['a','b'],{'a':2,'b':2})
    def test_unknown_edge(self):
        with self.assertRaises(ValueError):components(self.rs,self.edges+[dict(prefix_a='DJI_0365',prefix_b='DJI_0000',review_status='STRONG_VISUAL_MERGE_CANDIDATE')])
    def test_geometry(self):
        q=circles('x',1920,1080,'g');self.assertEqual(len(q),24);self.assertEqual((q[0]['cx'],q[0]['cy'],q[0]['radius']),(160,135,86.4));self.assertEqual((q[-1]['cx'],q[-1]['cy']),(1760,945))
    def test_reference_geometry(self):self.assertEqual(geometry_check(),2299)
    def test_real_plan_byte_repro(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'out';write_plan(p)
            for n in ['PROVISIONAL_PANEL.csv','PROVISIONAL_REGIONS.csv','PLAN_STATUS.json']:self.assertEqual(sha(p/n),sha(ROOT/'results/provisional_plan'/n))
    def test_hbb(self):self.assertEqual(text_diagnostic('0 10 20 30 40'),(1,{'0':1},0))
    def test_bad_hbb(self):self.assertEqual(text_diagnostic('0 10 20 10 40')[2],1)
    def test_bad_class(self):self.assertEqual(text_diagnostic('9 10 20 30 40')[2],1)
    def test_rbb(self):self.assertEqual(text_diagnostic('2 100 200 11 12 90',True),(1,{'2':1},0))
    def test_nan(self):self.assertEqual(text_diagnostic('1 10 nan 30 40')[2],1)
    def test_empty_not_negative(self):self.assertEqual(text_diagnostic(''),(0,{},0))
    def test_confined(self):
        with self.assertRaises(ValueError):confined(ROOT,'../x')
    def test_member_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'x').write_text('a')
            with self.assertRaises(ValueError):verify_file(p,'x',dict(size=1,sha256='0'*64))
    def test_selected_members(self):
        m=selected_members();self.assertEqual(sum(n.endswith('.jpg') for n in m),400);self.assertIn('EVD4UAV/mask_attribute.xml',m)
    def test_image_native(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.jpg';Image.new('RGB',(1920,1080),(100,100,100)).save(p)
            r,h=image_sig(p);self.assertTrue(HEX.fullmatch(r));self.assertEqual(h,'0'*16)
            Image.new('RGB',(10,10)).save(p)
            with self.assertRaises(ValueError):image_sig(p)
    def test_history_flags(self):
        _,pairs=current_inputs();self.assertEqual(collections.Counter(r['scope'] for r in pairs),{'KNOWN_HISTORY':8,'CROSS_CANDIDATE_COMPONENT':40})
    def test_review_pending(self):
        with self.assertRaises(ValueError):reviewed({'decision':'PENDING'},{'COVERAGE_ADJUDICATED'},ROOT)
    def test_review_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'e').write_text('synthetic fixture')
            r=dict(decision='OK',reviewer1='t1',reviewer2='t2',notes='test',evidence_sha256=sha(p/'e'),evidence_path='e')
            reviewed(r,{'OK'},p)
            r['reviewer2']='t1'
            with self.assertRaises(ValueError):reviewed(r,{'OK'},p)
    def test_gate_no_native(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);templates(p/'review')
            with self.assertRaises(FileNotFoundError):gate(p/'review',p/'missing',p,p/'lock')
            self.assertFalse((p/'lock').exists())
    def test_templates_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'f';templates(p)
            self.assertEqual(len(readcsv(p/'FRAME_REVIEW.csv')),400);self.assertEqual(len(readcsv(p/'PAIR_REVIEW.csv')),48)
    def test_provisional_status(self):
        s=load(ROOT/'results/provisional_plan/PLAN_STATUS.json');self.assertFalse(s['inference_authorized']);self.assertEqual(s['verified_independent_groups'],0)
if __name__=='__main__':unittest.main()
