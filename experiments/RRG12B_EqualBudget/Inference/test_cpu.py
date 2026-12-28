import unittest,tempfile
from preflight import *
class Checks(unittest.TestCase):
    def test_data(self):verify()
    def test_plan(self):
        for ds in SPECS:
            m,g=plan(ds);self.assertEqual(len(m),len(g))
            self.assertEqual(sum('rank' in t for lst in g.values() for t,_ in lst),SPECS[ds][0])
    def test_bad_id(self):
        for s in ['x-r4c3','bad','x-r1c6']:
            with self.assertRaises(ValueError):parse('UAVDT',s)
    def test_evd_geometry(self):
        self.assertEqual(parse('EVD4UAV','DJI_0365_1-r2c3')[1],(1120,675,86.4))
    def test_uav_geometry(self):
        self.assertEqual(parse('UAVDT','UAVDT-M0701-000001-r0c0')[1],(1024/12,67.5,43.2))
    def test_no_image(self):
        self.assertEqual(process('UAVDT',None,None)['prepared'],0)
    def test_file_identity(self):
        with tempfile.TemporaryDirectory() as td:
            f=P(td).resolve();r={'member':'UAV-benchmark-M/M0000/img000001.jpg','image_id':'t','file_sha256':sha(b'correct')}
            with self.assertRaises(ValueError):obtain(f,None,r,None)
            (f/'t.jpg').write_bytes(b'correct');self.assertEqual(obtain(f,None,r,None),b'correct')
            (f/'t.jpg').write_bytes(b'incorrect')
            with self.assertRaises(ValueError):obtain(f,None,r,None)
    def test_render(self):
        from PIL import Image
        for ds in SPECS:
            w,h,_=SPECS[ds][-3:]
            img=Image.new('RGB',(w,h),'gray')
            a=views(img,parse(ds,'mock-r3c5')[1])
            self.assertEqual(len(a),2);self.assertEqual(max(Image.open(io.BytesIO(a[1])).size),640)
            item=payload(a,CFG);self.assertEqual(item['temperature'],0)
            self.assertEqual(item['messages'][0]['content'][2]['text'],CFG['prompt_schema']['S-V']['prompt'])
if __name__=='__main__':unittest.main(verbosity=2)
