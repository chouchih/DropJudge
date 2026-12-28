"""No neural model. Synthetic tables and images only."""
import unittest,tempfile
from types import SimpleNamespace
from run import *
from routes import three
from route_eval import sv_action,TH
from dropjudge_code2.views import crop_view
sys.path.insert(0,str(ROOT/'historical/scripts'))
from invalid_box_policy import classify_xyxy
from score_and_route import run as score
def fixture(n):
    m=model_contract()[0];f=dict(zip(m['features'],m['scaler_mean']))
    f.update(score_d1=.01,global_score=.01,local_score=0.,crop_padding_ratio=.1)
    rf={"margin":abs(.01-TH),"presence_disagreement":True,"class_disagreement":False,"low_conf_evidence":True,"min_box_area_ratio_4r_sq":.001,"boundary_gap_norm":0.,"crop_padding_ratio":.1,"quality":{"quality_flags":["crop_padding"]}}
    return [dict(id=f'x{i:05d}',image_id=f'sim{i//24}',d1_action='PASS',d1_valid=True,score_d1=.01,m1_features=dict(f),router_features=dict(rf)) for i in range(n)]
class Tests(unittest.TestCase):
    def test_geometry(self):
        q=list(grid(['sim']));self.assertEqual(len(q),24)
        for t in q:self.assertTrue(crop_geometry((1280,720),(t['cx'],t['cy'],t['radius']))['circle_fully_visible'])
    def test_batches(self):
        rows=list(grid([f'sim{i}' for i in range(420)]))
        self.assertEqual(list(map(len,batch_plan(rows))),[16,8]*420)
    def test_hash(self):self.assertEqual(digest(ROOT/'dropjudge_code2/views.py'),next(v for k,v in ID['dependencies'].items() if k.endswith('/views.py')))
    def test_models(self):self.assertEqual(len(model_contract()),5);self.assertEqual(router_contract()['params']['first_round_review_budget'],.1)
    def test_zero(self):self.assertEqual(classify_xyxy([0,0,0,2])[0],'zero_area')
    def test_prepare(self):check_authority(SimpleNamespace(mode='prepare',approval=None))
    def test_no_approval(self):self.assertRaises(ValueError,check_authority,SimpleNamespace(mode='run',approval=None))
    def test_wrong_budget(self):self.assertRaises(ValueError,check_authority,SimpleNamespace(mode='run',approval='400'))
    def test_label_rejection(self):
        f=fixture(10);f[0]['label']='positive';self.assertRaises(ValueError,three,f,10)
    def test_k_zero(self):
        f=fixture(10)
        for a in f:a.update(d1_action='CONFIRM',d1_valid=False,score_d1=None,m1_features=None,router_features=None)
        self.assertRaises(ValueError,three,f,10)
    def test_three_full(self):
        f=fixture(10080);f[-1]['m1_features']['nearest_distance_capped_r']=0.
        lock,s=three(f,10080);self.assertEqual(lock['K'],1008);self.assertEqual(len(lock['union']),1009)
        self.assertEqual(s['Original'],s['Score']);self.assertIn(f[-1]['id'],s['Risk'])
    def test_score_order(self):
        f=fixture(10);f[4]['score_d1']=f[4]['m1_features']['score_d1']=.02;f[4]['router_features']['margin']=TH-.02
        self.assertEqual(three(f,10)[1]['Score'],{'x00004'})
    def test_ledger_reject(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'run').mkdir();lines(p/'run/GLOBAL_ATTEMPTS.jsonl',['duplicate']*420)
            self.assertRaises(ValueError,check_ledgers,p,p,[dict(image_name='sim.jpg')])
    def test_deps(self):
        from stage_deps import stage
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);ident={'dependencies':{}}
            for n in ['judge.py','visdrone_io.py','dets.py']:
                (p/n).write_text(n);ident['dependencies'][str(p/n)]=digest(p/n)
            stage(p/'new',ident,os.geteuid());self.assertEqual(len(list((p/'new').iterdir())),3)
            (p/'new').chmod(0o700);(p/'judge.py').write_text('mismatch')
            self.assertRaises(ValueError,stage,p/'mismatch',ident,os.geteuid())
            self.assertFalse((p/'mismatch').exists())
    def test_real_route_interface_synthetic_only(self):
        import routes
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'inputs').mkdir()
            f=fixture(10080);lines(root/'features.jsonl',f)
            dump(root/'QUERIES.csv',({k:a[k] for k in ['id','image_id']} for a in f))
            save(root/'FRAMES.csv',{})
            save(root/'inputs/PANEL_LOCK.json',dict(queries=digest(root/'QUERIES.csv'),frames=digest(root/'FRAMES.csv')))
            with patch.object(routes,'ROOT',root):
                routes.main(root/'features.jsonl',root,root/'result')
            verify_tree(root/'result')
            self.assertEqual(len(read(root/'result/tasks.csv')),1008)
    def test_zip(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'test';p.mkdir();save(p/'STATUS.json',{'synthetic':True});(p/'x.jpg').write_bytes(b'x');archive(p)
            with zipfile.ZipFile(str(p)+'.zip') as z:self.assertEqual(set(z.namelist()),{'RESULT_SHA256SUMS','STATUS.json'})
    def test_synthetic_scorer(self):
        # The score adapter enforces 10,080 unique IDs. Reuse one synthetic image and 24 geometries.
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);shutil.copytree(ROOT/'historical/vendor',p/'vendor')
            (p/'images').mkdir();im=Image.new('RGB',(1280,720),'gray')
            im.save(p/'images/sim.jpg');b=(p/'images/sim.jpg').read_bytes()
            frame=dict(image_id='sim',image_name='sim.jpg',width=1280,height=720,file_sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=rgb(b),prefix='sim',group_hint='sim',frame_number=2)
            q=list(grid(['sim']));a,_=projection_rows(p,[frame],q,{'sim':frame})
            metas=[crop_view(im,(r['cx'],r['cy'],r['radius']),fill_rgb=(127.5,)*3)['metadata'] for r in a]
            rows=[dict(a[j%24],id=f'sim{j:05d}') for j in range(10080)]
            def box(j):
                return dict(query_id=rows[j]['id'],source_image_id=a[0]['source_image_id'],image_id='sim',valid=True,image_sha256=frame['file_sha256'],crop_metadata=metas[j%24],boxes=[dict(xyxy=[250,250,250 if j==0 else 265,265],confidence=.9 if j==1 else .01,class_id=4)])
            lines(p/'q',rows);lines(p/'l',(box(j) for j in range(10080)));save(p/'g',dict(images={'sim.jpg':[]}));lines(p/'an',[])
            status=score(PANEL,p/'q',p/'g',p/'l',ROOT/'history/frozen/router.json',p/'an',ROOT,p)
            self.assertEqual(status['review_cap'],1008);self.assertEqual(status['selected_ids'],1008)
            predictions=readl(p/'results'/PANEL/'C0_D1_PREDICTIONS.jsonl')
            self.assertEqual(Counter(r['action'] for r in predictions),{'PASS':10078,'CONFIRM':1,'NONPASS':1})
if __name__=='__main__':unittest.main(verbosity=2)
