import ast, collections, copy, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import run_d1 as r
from pack_results import package

class TestD1(unittest.TestCase):
    def test_frozen_provenance(self):
        r.verify_provenance()
    def test_frozen_roster_and_batch_schedule(self):
        _,fr,q,_=r.pf.roster(r.REF)
        p=r.batch_plan(q)
        self.assertEqual((len(fr),len(q),len(p)),(400,9600,800))
        self.assertEqual(collections.Counter(map(len,p)),{16:400,8:400})
        self.assertEqual([i for b in p for i in b],[x["id"] for x in q])
    def test_reject_unfilled_auth(self):
        with self.assertRaises(ValueError):r.custody_check(r.load(r.ROOT/"CUSTODY_AUTHORIZATION_TEMPLATE.json"))
    def auth(self):
        a=r.load(r.ROOT/"CUSTODY_AUTHORIZATION_TEMPLATE.json")
        a.update(research_owner_name="SYN_OWNER",custodian_name="SYN_CUSTODIAN",approved_at_utc="2026-12-24T10:00:00+00:00",data_use_basis="SYN_TEST_ONLY")
        for k,v in a.items():
            if type(v) is bool and k not in ("allow_vlm","allow_training"):
                a[k]=True
        return a
    def test_valid_auth_fixture(self):
        a=self.auth()
        self.assertEqual(r.custody_check(a),a)
        a["authorize_400_global_9600_local_800_batch_calls"]=False
        with self.assertRaises(ValueError):r.custody_check(a)
    def test_vlm_refused(self):
        a=self.auth();a["allow_vlm"]=True
        with self.assertRaises(ValueError):r.custody_check(a)
    def test_access_denied_pass(self):
        with patch.object(r.os,"access",return_value=False),patch.object(r.os.path,"exists",return_value=False):
            self.assertFalse(r.fence_check(self.auth())["formal_blind_certification"])
    def test_readable_protected_stop(self):
        with patch.object(r.os,"access",return_value=True):
            with self.assertRaisesRegex(ValueError,"protected data still readable"):r.fence_check(self.auth())
    def test_historical_source_parse(self):
        for p in (r.ROOT/"historical").rglob("*.py"):
            ast.parse(p.read_text())
    def test_pack_locked_outputs_and_exclude_images(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);o=d/"out";o.mkdir()
            (o/"RUN_STATUS.json").write_text('{"status":"BLOCKED"}')
            (o/"secret.png").write_bytes(b"synthetic excluded")
            r.lock_results(o);package(o,d/"result.zip")
            import zipfile
            with zipfile.ZipFile(d/"result.zip") as z:
                self.assertEqual(set(z.namelist()),{"RUN_STATUS.json","RESULT_SHA256SUMS"})
    def test_scoring_and_zero_area_synthetic(self):
        # All input is synthetic; never load EVD4UAV pixels or labels.
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);(d/"vendor").mkdir()
            import shutil
            for p in (r.ROOT/"historical/vendor").glob("*.py"):
                shutil.copy(p,d/"vendor"/p.name)
            sys.path.insert(0,str(r.ROOT/"historical/scripts"))
            import score_and_route as scorer
            im=d/"fake.jpg";Image.new("RGB",(1920,1080),(100,110,120)).save(im)
            rows=[];local=[];images={};queries_by_image={}
            for i in range(400):
                name=f"SYN_{i}.jpg";images[name]=[];ids=[]
                for j in range(24):
                    qid=f"SYN_{i}_{j}";ids.append(qid)
                    q={"id":qid,"panel":r.PANEL,"image_id":f"SYN_{i}","image_name":name,"image_path":str(im),
                       "image_sha256":"a"*64,"image_rgb_sha256":"b"*64,"source_image_id":"rgb-"+"b"*64,
                       "source_group_id":"SYN_G","source_sequence_id":"SYN_S","split":"synthetic",
                       "cx":160.0,"cy":135.0,"radius":86.4,"frame_id":i,"row":j//6,"col":j%6}
                    m={"query":[160.0,135.0,86.4],"source_window_xyxy":[-12.8,-37.8,332.8,307.8],"output_size":[512,512],"observed_pixel_fraction":.75}
                    boxes=[{"xyxy":[100.,100.,100.,120.],"class_id":1,"confidence":.9}] if (i,j)==(1,0) else []
                    rows.append(q);local.append({"query_id":qid,"valid":True,"image_id":q["image_id"],"source_image_id":q["source_image_id"],"image_sha256":q["image_sha256"],"crop_metadata":m,"boxes":boxes})
                queries_by_image[i]=ids
            images["SYN_2.jpg"]=[[150.,125.,20.,20.,.9,4]]
            for fname,data in (("queries.jsonl",rows),("local.jsonl",local),("anomaly.jsonl",[{"panel":r.PANEL,"image_id":"SYN_0","query_circle_ids":queries_by_image[0],"zero_area_box_count":1}])):
                (d/fname).write_text("".join(json.dumps(x)+"\n" for x in data))
            (d/"global.json").write_text(json.dumps({"images":images}))
            freeze=scorer.run(r.PANEL,d/"queries.jsonl",d/"global.json",d/"local.jsonl",r.REF/"code/frozen/router.json",d/"anomaly.jsonl",d,d)
            score=r.readl(d/"results"/r.PANEL/"C0_D1_PREDICTIONS.jsonl")
            c=collections.Counter(x["action"] for x in score)
            self.assertEqual(c,{"PASS":9551,"NONPASS":24,"CONFIRM":25})
            self.assertEqual(freeze["queries"],9600)
            self.assertLessEqual(freeze["selected_ids"],960)
if __name__=="__main__":unittest.main()
