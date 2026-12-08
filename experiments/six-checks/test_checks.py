import unittest
import numpy as np
from checks import channels,geometry
class Checks(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((110,110),np.uint8)
        self.a[:,30:42]=255;self.a[:,54:66]=255
    def test_id(self):
        s,c=channels(self.a,self.a)
        self.assertLess(abs(s).max(),1e-7);self.assertTrue(all(k[1]>0 for k in c))
    def test_shift(self):
        s,c=geometry(self.a,np.roll(self.a,2,axis=1))
        for v in s:self.assertLess(v.max(),1e-8)
    def test_narrowing_and_gap(self):
        y=self.a.copy();y[35:75,40:42]=0;y[35:75,51:54]=255
        s,c=geometry(self.a,y)
        self.assertGreaterEqual(s[0].max(),2);self.assertGreaterEqual(s[1].max(),1)
    def test_gone(self):
        s,c=geometry(self.a,np.zeros_like(self.a));self.assertEqual(c[0][1],0)
    def test_gradient(self):
        s,c=channels(self.a,np.roll(self.a,1,axis=1));self.assertTrue((s[:,5]<=s[:,4]+1e-7).all())
