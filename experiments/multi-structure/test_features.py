import unittest
import numpy as np
from features import scores,paths

class Checks(unittest.TestCase):
    def test_line(self):
        a=np.zeros((1,11,11),np.uint8);a[:,4:7,:]=200;b=a.copy();b[:,:,5]=0
        s,ok=scores(a,b);self.assertGreater(s[0,0],0);self.assertTrue(ok[0])
        self.assertEqual(s[0,1],0)  # two intact cross-sections dominate the median
    def test_affine_light(self):
        a=np.arange(121,dtype=np.uint8).reshape(1,11,11)
        self.assertLess(scores(a,2*a+3)[0][0,2],1e-5)
    def test_corner_and_flat(self):
        a=np.zeros((1,11,11),np.uint8)
        s,ok=scores(a,a);self.assertFalse(ok[0]);self.assertTrue(np.all(s==0))
        a[0,np.arange(11),np.arange(11)]=255
        self.assertTrue(paths(a>0)[0,2])
    def test_narrow(self):
        a=np.zeros((1,11,11),np.uint8);a[:,3:8,:]=255;b=a.copy();b[:,3,:]=0
        s,ok=scores(a,b);self.assertTrue(ok[0]);self.assertEqual(s[0,1],1)
        self.assertEqual(s[0,0],0)
