import unittest
from clean import *
from gaps import iou
class AuditTests(unittest.TestCase):
 def test_empty(self):self.assertEqual(parse(b''),[])
 def test_degenerate(self):
  with self.assertRaises(ValueError):parse(b'0 0.1 0.2 0.0 0.2')
 def test_outside(self):
  with self.assertRaises(ValueError):parse(b'1 0.02 0.25 0.3 0.2')
 def test_missing_id(self):
  with self.assertRaises(ValueError):parse(b'4 0.5 0.5 0.2 0.2')
 def test_nan(self):
  with self.assertRaises(ValueError):parse(b'1 nan 0.25 0.3 0.2')
 def test_edge(self):self.assertAlmostEqual(parse(b'1 0.1 0.5 0.2 0.2')[0][3][0],0)
 def test_person_not_merged(self):
  self.assertEqual(clusters(parse(b'3 .4 .4 .2 .2\n0 .4 .4 .2 .2'),set()),{2:2})
 def test_same_vehicle(self):
  self.assertEqual(clusters(parse(b'1 .4 .4 .2 .2\n0 .4 .4 .2 .2'),{(1,2)}),{1:1,2:1})
 def test_unreviewed(self):
  with self.assertRaises(ValueError):clusters(parse(b'1 .4 .4 .2 .2\n0 .4 .4 .2 .2'),set())
 def test_triple(self):self.assertEqual(clusters(parse(b'0 .4 .4 .2 .2\n'*3),{(1,2),(2,3),(1,3)}),{1:1,2:1,3:1})
 def test_neighbours(self):self.assertEqual(clusters(parse(b'0 .4 .4 .2 .2\n0 .6 .4 .2 .2'),set()),{1:1,2:2})
 def test_iou(self):self.assertAlmostEqual(iou((0,0,5,3),(0,0,4,3)),.8)
 def test_dh(self):self.assertEqual(dhash(Image.new('RGB',(10,20),'white')),'0'*16)
if __name__=='__main__':unittest.main()
