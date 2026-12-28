import csv, hashlib, io, json, shutil, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from PIL import Image
from review import *
from intake import assess
from unittest.mock import patch
import review
class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.inputs=load_inputs()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.p=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def test_frozen_panel(self):
        p,r,q,n,m,h=self.inputs
        self.assertEqual((len(p),sum(map(len,r.values())),len(q),len(m),len(h)),(400,9600,48,1139,7))
    def test_native_flag_counts(self):
        native=self.inputs[3]
        self.assertEqual(sum(r["flags"]!="STRUCTURE_ONLY_COVERAGE_UNPROVEN" for r in native.values()),52)
    def test_pairs_scope(self):
        ps=self.inputs[2];self.assertEqual(collections.Counter(r["scope"] for r in ps),{"KNOWN_HISTORY":8,"CROSS_CANDIDATE_COMPONENT":40})
    def test_safe_path(self):
        for n in ("../secret","/secret","x/../../y","a\\b","x:y"):
            with self.assertRaises(ValueError):confined(self.p,n)
    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as t:
            (self.p/"elsewhere").symlink_to(Path(t),target_is_directory=True)
            with self.assertRaises(ValueError):confined(self.p,"elsewhere/file")
    def test_txt_hbb_geometry(self):
        a=parse_txt("0 10 10 30 40\n1 5 5 3 8\n2 0 0 nan 2\n7 1 2 3 4")
        self.assertEqual([x["valid"] for x in a],[True,False,False,False])
    def test_rbb_literal_only(self):
        a=parse_txt("1 12 20 5 6 180\n1 12 20 5 6 181",True)
        self.assertEqual([x["valid"] for x in a],[True,False]);self.assertNotIn("points",a[0])
    def test_empty_labels(self):self.assertEqual(parse_txt("  \n"),[])
    def test_unknown_xml_preserved(self):
        x=ET.fromstring('<polygon points="0,0;3,0;3,4"><attribute name="type">guitar</attribute></polygon>')
        y=parse_polygon(x);self.assertTrue(y["valid"]);self.assertEqual(y["type"],"guitar")
    def test_invalid_polygon(self):
        self.assertFalse(parse_polygon(ET.fromstring('<polygon points="1,1;2,2;3,3"/>'))["valid"])
    def test_xml_selective_roster(self):
        p=self.p/"xml";p.write_text('<annotations><image name="a.jpg" width="1920" height="1080"><polygon points="0,0;3,0;3,4"/></image><image name="b.jpg" width="1920" height="1080"/></annotations>')
        self.assertEqual(set(parse_xml(p,{"b"},2)),{"b"});self.assertEqual(parse_xml(p,{"b"},2)["b"],[])
        with self.assertRaises(ValueError):parse_xml(p,{"c"},2)
    def test_xml_forbid_dtd(self):
        p=self.p/"xml";p.write_text('<!DOCTYPE foo><annotations/>')
        with self.assertRaises(ValueError):parse_xml(p,set(),0)
    def test_overlay_transparency(self):
        a=text_overlay((40,40),parse_txt("0 3 3 12 12"),"HBB")
        self.assertEqual(a.getpixel((20,20))[3],0);self.assertGreater(a.getpixel((3,3))[3],0)
    def test_query_overlay(self):
        p,r,*_=self.inputs;k=next(iter(p))
        a=circle_overlay((1920,1080),r[k]);self.assertEqual(a.size,(1920,1080));self.assertEqual(len(r[k]),24)
    def test_decode_identity(self):
        b=io.BytesIO();Image.new("RGB",(30,20),"red").save(b,format="JPEG");data=b.getvalue()
        with Image.open(io.BytesIO(data)) as im:rgb,dh=signatures(im)
        r=dict(image_id="test",file_sha256=digest(data),rgb_sha256=rgb,dhash64=dh,width=30,height=20)
        self.assertEqual(decode(data,r).size,(30,20))
        with self.assertRaises(ValueError):decode(data+b"x",r)
        r["rgb_sha256"]="0"*64
        with self.assertRaises(ValueError):decode(data,r)
    def test_member_identity(self):
        p=self.p/"a";p.write_bytes(b"x");m={"a":{"size":"1","sha256":digest(b"x")}}
        self.assertEqual(verify_members(self.p,m)["a"],p)
        p.write_bytes(b"y")
        with self.assertRaises(ValueError):verify_members(self.p,m)
    def test_history_missing(self):
        out,_=history_data(None,self.inputs[5],self.p)
        self.assertEqual(out,{})
        out,s=history_data(self.p/"absent.zip",self.inputs[5],self.p)
        self.assertEqual(s["status"],"HISTORY_ORIGINALS_NOT_PROVIDED")
    def test_history_archive_verified_member_only(self):
        raw=io.BytesIO();Image.new("RGB",(16,12),"blue").save(raw,format="JPEG");b=raw.getvalue()
        with Image.open(io.BytesIO(b)) as im:rgb,dh=signatures(im)
        zpath=self.p/"fixture.zip";name="UAV-benchmark-M/M0001/img000001.jpg"
        with zipfile.ZipFile(zpath,"w") as z:
            z.writestr(name,b);z.writestr("DO_NOT_READ_GT.txt","sentinel")
        (self.p/"UAVDT_ARCHIVE_IDENTITY.json").write_text(json.dumps(dict(bytes=zpath.stat().st_size,sha256=sha(zpath))))
        (self.p/"history").mkdir();hist={"known":dict(image_id="known",image_member=name,file_sha256=digest(b),rgb_sha256=rgb,dhash64=dh,width=16,height=12)}
        original=zipfile.ZipFile.read
        def guarded(z,member,*args,**kw):
            self.assertEqual(member.filename if isinstance(member,zipfile.ZipInfo) else member,name)
            return original(z,member,*args,**kw)
        with patch.object(review,"REF",self.p),patch.object(zipfile.ZipFile,"read",guarded):
            result,receipt=history_data(zpath,hist,self.p)
        self.assertEqual(result["known"].read_bytes(),b);self.assertEqual(receipt["verified_unique"],1)
    def test_history_wrong_archive(self):
        a=self.p/"bad.zip";a.write_bytes(b"bad")
        out,s=history_data(a,self.inputs[5],self.p);self.assertEqual(out,{});self.assertEqual(s["status"],"BLOCKED_HISTORY_ARCHIVE_IDENTITY_MISMATCH")
    def test_pair_missing_not_negative(self):
        q=next(r for r in self.inputs[2] if r["scope"]=="KNOWN_HISTORY")
        p=self.p/"frames"/q["image_a"];p.mkdir(parents=True);(self.p/"pairs").mkdir();Image.new("RGB",(40,25)).save(p/"original.jpg")
        result=pair_sheet(self.p,q,{})
        self.assertEqual(result["visual_status"],"BLOCKED_HISTORY_ORIGINAL_NOT_VERIFIED");self.assertEqual(result["decision"],"PENDING");self.assertTrue((self.p/result["sheet"]).is_file())
    def test_pair_complete_pending(self):
        q=next(r for r in self.inputs[2] if r["scope"]=="CROSS_CANDIDATE_COMPONENT")
        (self.p/"pairs").mkdir()
        for k in (q["image_a"],q["image_b"]):
            p=self.p/"frames"/k;p.mkdir(parents=True);Image.new("RGB",(40,25)).save(p/"original.jpg")
        s=pair_sheet(self.p,q,{})
        self.assertEqual(s["visual_status"],"BOTH_ORIGINALS_VERIFIED_REVIEW_PENDING");self.assertEqual(s["decision"],"PENDING")
    def test_manifest_integrity(self):
        (self.p/"a").write_text("a");self.assertEqual(manifest(self.p),1);self.assertEqual(verify_manifest(self.p),1)
        (self.p/"a").write_text("b")
        with self.assertRaises(ValueError):verify_manifest(self.p)
    def test_manifest_extra(self):
        (self.p/"a").write_text("a");manifest(self.p);(self.p/"b").write_text("b")
        with self.assertRaises(ValueError):verify_manifest(self.p)
    def copy_forms(self):
        f=self.p/"forms";f.mkdir()
        for n in FORMS:shutil.copyfile(REF/n,f/n)
        return f
    def test_intake_pending(self):
        assess(self.copy_forms(),self.p,self.p/"out")
        s=load(self.p/"out/STATUS.json")
        self.assertEqual(s["counts"],{"PENDING_OR_BLOCKED":469});self.assertFalse(s["inference_authorized"]);self.assertFalse(s["gt_locked"])
    def test_intake_dropped_rows(self):
        f=self.copy_forms();p=f/"FRAME_REVIEW.csv";lines=p.read_text().splitlines();p.write_text("\n".join(lines[:-1])+"\n")
        with self.assertRaises(ValueError):assess(f,self.p,self.p/"out")
    def test_intake_reviewers_missing(self):
        f=self.copy_forms();p=f/"FRAME_REVIEW.csv";rr=rows(p);rr[0]["decision"]="COVERAGE_ADJUDICATED";p.unlink();write(p,rr)
        assess(f,self.p,self.p/"out");s=rows(self.p/"out/REVIEW_INTAKE.csv")
        x=next(r for r in s if r["row_id"]==rr[0]["image_id"])
        self.assertIn("TWO_DIFFERENT_REAL_REVIEWERS_REQUIRED",x["reasons"])
    def test_no_admission_from_structure(self):
        f=self.copy_forms();p=f/"FRAME_REVIEW.csv";rr=rows(p);e=self.p/"review.txt";e.write_text("synthetic test evidence")
        rr[0].update(decision="UNRESOLVED_ONLY",reviewer1="fixture-A",reviewer2="fixture-B",notes="synthetic test",evidence_path="review.txt",evidence_sha256=sha(e));p.unlink();write(p,rr)
        assess(f,self.p,self.p/"out");s=load(self.p/"out/STATUS.json");self.assertEqual(s["counts"]["STRUCTURE_ONLY_REQUIRES_RESEARCHER_ADJUDICATION"],1);self.assertEqual(s["formal_admitted_groups"],0)
    def test_intake_wrong_pair_identity(self):
        f=self.copy_forms();p=f/"PAIR_REVIEW.csv";rr=rows(p);rr[0]["image_a"]="changed";p.unlink();write(p,rr)
        with self.assertRaises(ValueError):assess(f,self.p,self.p/"out")
if __name__=="__main__": unittest.main()
