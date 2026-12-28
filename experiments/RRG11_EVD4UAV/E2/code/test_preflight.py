"""Synthetic tests only, no detector, VLM, target predictions or reference labels."""
import ast,collections,importlib.machinery,importlib.util,io,json,sys,tempfile,unittest
from pathlib import Path
from PIL import Image
from preflight import *
from route_eval import model_contract,router_contract,lock_routes,freeze_actions,sv_action,TH
from frozen.d1_views import crop_view,crop_geometry
from render_preflight import load_raw_view,synthetic_image
class Tests(unittest.TestCase):
 def test_roster_400x24(self):
  s,f,q,b=roster();self.assertEqual((len(f),len(q)),(400,9600));self.assertEqual(set(collections.Counter(x['image_id'] for x in q).values()),{24})
 def test_no_label_columns(self):
  _,f,q,_=roster()
  self.assertEqual(set(f[0]),set(FRAME_FIELDS));self.assertEqual(set(q[0]),set(QUERY_FIELDS))
 def test_frozen_contracts(self):
  m=model_contract();r=router_contract();self.assertEqual(len(m),5);self.assertEqual(r['params']['first_round_review_budget'],.1)
  self.assertEqual([x['threshold'] for x in m],load(ROOT/'contracts/RRG10_UNCHANGED.json')['M1']['thresholds'])
 def test_caps_unapproved(self):
  s=load(ROOT/'contracts/PREFLIGHT_SPEC.json');self.assertEqual(s['planned_caps']['D1_local_batches_at_16'],600);self.assertEqual(s['planned_caps']['unique_SV_requests_max'],1920)
  self.assertTrue(all(n==0 for n in s['actual_authorized'].values()));self.assertFalse(s['formal_task_lock'])
 def test_selected_code_hashes(self):
  for r in load(ROOT/'contracts/SOURCE_IDENTITY.json')['selected_files']:self.assertEqual(fsha(ROOT/r['file']),r['sha256'])
 def test_adaptation_only_frozen_literals(self):
  for r in load(ROOT/'contracts/D1_ADAPTER_MANIFEST.json'):
   n=r['file'];p=ROOT/'archived/d1'/(n+'.source');a=ROOT/'adapted_reference/d1'/(n+'.source')
   self.assertEqual(fsha(p),r['actual_sha256']);self.assertEqual(fsha(a),r['candidate_sha256'])
   s=p.read_text()
   if n in ('scripts/score_and_route.py','scripts/invalid_box_policy.py','vendor/external_detection_audit.py'):
    s=s.replace('UAVDT_REPLICATION','EVD4UAV_SUPPLEMENTARY')
   if n=='scripts/score_and_route.py':s=s.replace('!= 24000','!= 9600').replace('24,000','9,600').replace('len(selected) > 2400','len(selected) > 960')
   self.assertEqual(s,a.read_text());ast.parse(s)
 def test_weight_manifest_coherence(self):
  q=load(ROOT/'contracts/OFFICIAL_MODEL_METADATA.json');s=load(ROOT/'contracts/QWEN_SUCCESSFUL_RUN_IDENTITY.json');self.assertEqual(set(q['files']),set(s['files']))
  self.assertEqual(q['resolved_revision'],s['revision'])
  shards=[k for k in q['files'] if k.endswith('.safetensors')];self.assertEqual(len(shards),4)
  for k in shards:self.assertEqual(q['files'][k]['official_lfs_sha256'],s['files'][k]['sha256'])
 def test_no_hidden_roster_fields(self):
  _,f,q,b=roster()
  with tempfile.TemporaryDirectory() as d:
   docs,ctx=projection_rows(Path(d),f,q,b)
   self.assertEqual(len(docs),9600);self.assertEqual(len(ctx['images']),400)
   self.assertTrue(all(set(r)=={'id','panel','split','image_id','source_image_id','image_name','image_path','image_width','image_height','image_sha256','image_rgb_sha256','source_group_id','source_sequence_id','frame_id','row','col','cx','cy','radius','timestamp_seconds'} for r in docs))
 def test_wrong_archive_blocked(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'unrelated.zip';p.write_bytes(b'not allowed')
   with self.assertRaises(ValueError):project(p,Path(d)/'projection')
   self.assertFalse((Path(d)/'projection').exists())
 def test_raw_native_synthetic(self):
  im=synthetic_image();raw=load_raw_view()
  for q in ((160,135,86.4),(1760,945,86.4)):
   b=raw(im,q);self.assertEqual(len(b),2)
   with Image.open(io.BytesIO(b[0])) as x:self.assertEqual(x.size,(1280,720))
 def test_original_d1_crop_edge_and_center(self):
  im=synthetic_image()
  for q in ((160,135,86.4),(800,405,86.4)):
   r=crop_view(im,q,fill_rgb=(127.5,)*3);self.assertEqual(r['pixels'].shape,(512,512,3));self.assertTrue(r['metadata']['circle_fully_visible'])
   self.assertGreater(r['metadata']['observed_pixel_fraction'],0)
  self.assertLess(crop_view(im,(160,135,86.4),fill_rgb=(127.5,)*3)['metadata']['observed_pixel_fraction'],1)
 def synthetic_rows(self):
  m=model_contract()[0]
  rows=[]
  for j in range(9600):
   s=(.005,.02,.08)[j%3];f=dict(zip(m['features'],m['scaler_mean']));f.update(score_d1=s,global_score=s,local_score=s)
   r=dict(margin=abs(s-TH),presence_disagreement=False,class_disagreement=False,low_conf_evidence=True,min_box_area_ratio_4r_sq=.002,boundary_gap_norm=.02,crop_padding_ratio=f['crop_padding_ratio'],quality={'quality_flags':[]})
   rows.append(dict(id=f'SYN_{j:05d}',image_id=f'SYN_FRAME_{j//24:03d}',d1_action='PASS',d1_valid=True,score_d1=s,m1_features=f,router_features=r))
  rows[0].update(d1_action='CONFIRM',d1_valid=False,score_d1=None,m1_features=None,router_features=None)
  rows[1].update(d1_action='NONPASS',score_d1=.5,m1_features=None,router_features=None)
  return rows
 def test_synthetic_budget_and_actions(self):
  r=self.synthetic_rows();l=lock_routes(r,expected_n=9600)
  self.assertEqual(len(l['S0']),960);self.assertEqual(l['K'],960)
  self.assertEqual(len(l['old']),len(l['new']));self.assertLessEqual(len(l['union']),1920)
  self.assertNotIn('SYN_00000',l['union']);self.assertNotIn('SYN_00001',l['union'])
  acts={x['id']:x for x in freeze_actions(l,{i:'unsure' for i in l['union']})}
  self.assertEqual(acts['SYN_00000']['M1_RISK_SV'],'CONFIRM');self.assertEqual(acts['SYN_00001']['M1_RISK_SV'],'NONPASS')
 def test_synthetic_label_rejected(self):
  r=self.synthetic_rows();r[0]['label']='negative'
  with self.assertRaises(ValueError):lock_routes(r,expected_n=9600)
 def test_fail_closed_response(self):
  for s in ('unsure','invalid'):self.assertEqual(sv_action('PASS',s,True),'CONFIRM')
  self.assertEqual(sv_action('PASS','yes',True),'NONPASS');self.assertEqual(sv_action('PASS','no',True),'PASS')
 def test_adapted_policy_zero_and_negative(self):
  p=ROOT/'adapted_reference/d1/scripts/invalid_box_policy.py.source';loader=importlib.machinery.SourceFileLoader('test_evd_policy',str(p))
  spec=importlib.util.spec_from_loader(loader.name,loader);m=importlib.util.module_from_spec(spec);loader.exec_module(m)
  self.assertEqual(m.POLICY_ID,'EVD4UAV_SUPPLEMENTARY_ZERO_AREA_BOX_POLICY_V1')
  self.assertEqual(m.classify_xywh([1,2,0,10])[0],'zero_area')
  self.assertEqual(m.classify_xywh([1,2,10,10])[0],'valid')
  with self.assertRaises(Exception):m.classify_xywh([1,2,-1,10])
if __name__=='__main__':unittest.main()
