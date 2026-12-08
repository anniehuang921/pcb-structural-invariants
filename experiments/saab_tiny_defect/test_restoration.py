import unittest
import numpy as np
from restoration import basis,ridge
from evaluation import matching
from synth_eval import rankmetrics
class Tests(unittest.TestCase):
    def test_affine(self):
        rng=np.random.default_rng(23);x=rng.uniform(0,255,(150,25));y=x+rng.normal(0,3,x.shape)
        u,b=basis(x);z=y@u.T+b;t=x@u.T+b
        a,c=ridge(y,x);h,g=ridge(z,t)
        np.testing.assert_allclose((z-b)@u,y,atol=1e-9)
        np.testing.assert_allclose(((z@h+g)-b)@u,y@a+c,atol=1e-8)
    def test_matches(self):
        self.assertEqual(matching([0,1,2],{0:[0,1],1:[0],2:[0]}),{0,1})
        self.assertEqual(rankmetrics(np.array([1]),np.array([1])),(.5,.5))
