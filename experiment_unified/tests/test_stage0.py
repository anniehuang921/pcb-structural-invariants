import unittest as u, csv,inspect
from unittest.mock import patch
from preprocess import *
from evaluate import *
def read(name):
    with open(name) as f:return list(csv.DictReader(f))
class Stage0(u.TestCase):
    def test_split(self):
        rows=read('protocol/manifest.csv')
        self.assertEqual(sha(Path('protocol/manifest.csv').read_bytes()),cfg['manifest'])
        fit,cal=whitelist('fit'),whitelist('cal')
        self.assertEqual((len(fit),len(cal),len(fit.keys()&cal.keys())),(750,188,0))
        self.assertEqual(set(fit)|set(cal),{r['id'] for r in rows if r['role']=='fit'})
        for r in [*fit.values(),*cal.values()]:
            self.assertEqual(set(r),{'template','id','group','raw_sha'})
            self.assertTrue(r['template'].endswith('/'+r['id']+'_temp.jpg'))
    def test_reject_before_io(self):
        allow=whitelist('fit');r=next(iter(allow.values()))
        with patch.object(Path,'read_bytes',side_effect=AssertionError('forbidden')):
            for a in [dict(r,template='x_test.jpg'),dict(r,template='x.txt'),dict(r,class1='4'),next(iter(whitelist('cal').values()))]:
                with self.assertRaises(PermissionError):template(Path('.'),a,allow)
            with self.assertRaises(PermissionError):whitelist('test')
    def test_p0_no_gt(self):
        a=np.arange(640**2).reshape(640,640).astype('uint8')
        with patch('builtins.open',side_effect=AssertionError('unexpected I/O')):
            x,y,m,h=p0(a,a)
            self.assertTrue(m.all() and x.dtype==np.float32 and np.array_equal(np.rint(x*255),a))
            self.assertTrue(np.array_equal(centers(x,y),fixed()))
            self.assertTrue(np.array_equal(candidates(x,1-y),fixed()))
            for f in [p0,centers,nms,normal_threshold]:
                with self.assertRaises(TypeError):f(x,y,gt='canary')
    def test_gt_permutation(self):
        p=fixed();s=np.arange(len(p));before=nms(p,s)
        for b in [[],[[0,0,640,640,3]]]:
            apply([(p,s,b)],top=5)
            self.assertEqual(nms(p,s),before)
    def test_coordinates(self):
        z=np.load('audit/C.npy');self.assertEqual(z.shape,(1500,3136,2))
        self.assertEqual(sha(z.tobytes()),json.loads(Path('audit/summary.json').read_text())['legacy_candidate_sha'])
        self.assertEqual(int(abs(z-fixed()).max()),5)
        self.assertEqual(fixed()[[0,-1]].tolist(),[[17,17],[622,622]])
    def test_boundary(self):
        self.assertEqual(edges(np.array([[1,1],[2,2],[3,1],[1,3]]),[[1,1,3,3]]),{0:[0],1:[0]})
    def test_augmenting(self):
        self.assertEqual(match([0,1],{0:[0,1],1:[0]}),{0:1,1:0})
    def test_one_to_one(self):
        self.assertEqual(len(match([1,2],{1:[0],2:[0]})),1)
        self.assertEqual(len(match([1],{1:[0,1]})),1)
    def test_nms(self):
        self.assertEqual(nms([[0,0],[6,8],[11,0]],[1,1,1]),[0,2])
        with self.assertRaises(ValueError):nms([[1,1]],[np.nan])
    def test_curve(self):
        p=np.array([[0,0],[20,20],[40,40]])
        a=[(p,[.9,.8,.8],[[0,0,2,2],[40,40,41,41]]),(p,[.85,.8,.1],[])]
        rows=list(curve(a));self.assertEqual(len(rows),5)
        self.assertEqual(at_budget(rows)['threshold'],.9)
        self.assertEqual(rows[2]['fpi'],.5)
        self.assertEqual(rows[3]['fp'],3)
        self.assertIsNone(rows[0]['precision'])
        for r in rows:self.assertEqual(r,apply(a,threshold=r['threshold'])[0])
        self.assertEqual(apply(a,top=1)[0]['precision'],.5)
    def test_calibration(self):
        self.assertGreater(normal_threshold([[1.],[1.]]),1.)
        self.assertLessEqual(normal_threshold([[1.],[.9]]),1.)
        self.assertIsNone(next(curve([(fixed(),np.zeros(3136),[])]))['recall'])
    def test_exhaustive(self):
        from itertools import product,permutations
        for bits in product([0,1],repeat=9):
            e={i:[j for j in range(3) if bits[3*i+j]] for i in range(3)}
            best=max(sum(j in e[i] for i,j in enumerate(a)) for a in permutations(range(3)))
            self.assertEqual(len(match(range(3),e)),best)
