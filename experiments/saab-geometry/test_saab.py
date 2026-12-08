import unittest
import numpy as np
from model import basis,reconstruct
from evaluate import add,auc
class SaabTests(unittest.TestCase):
    def test_full_inverse_and_distance(self):
        rng=np.random.default_rng(718)
        x=rng.integers(256,size=(300,121));W,b=basis(x)
        np.testing.assert_allclose(W@W.T,np.eye(121),atol=1e-10)
        a=rng.integers(256,size=(34,47),dtype='uint8')
        self.assertTrue(np.array_equal(reconstruct(a,W,b,121)[0],a))
        d=x[1]-x[0];self.assertAlmostEqual(np.linalg.norm(d),np.linalg.norm(d@W.T),places=9)
    def test_overlapping_boxes_and_ties(self):
        owner={};edge={0:[1,2],1:[1]}
        for p in (0,1):add(p,owner,edge,set())
        self.assertEqual(len(owner),2)
        self.assertEqual(auc(np.ones(2),np.array([True,False])),.5)
