"""Check a rotation on arbitrary signals, before any GPU is used."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from listen import *

class Test(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(77)
        self.keys=rng.normal(size=(4,6656)).astype('f')
        self.keys*=demo.BASE_NORM/np.linalg.norm(self.keys,axis=1,keepdims=True)
        self.x=demo.prepare(rng.normal(size=(5,82)),'span')

    def test_angles(self):
        views=frames(self.x,self.keys)
        gram=self.x.astype('d')@self.x.astype('d').T
        for name in ('random','rigid'):
            a=views[name].astype('d')/(demo.BASE_NORM*5)
            np.testing.assert_allclose(a@a.T,gram,atol=2.e-7)
        np.testing.assert_array_equal(views['broken'][:4],views['rigid'][:4])
        self.assertFalse(np.array_equal(views['broken'][4],views['rigid'][4]))
        v=views['translated'].astype('d')
        radius=np.linalg.norm(self.keys-self.keys.mean(0),axis=1).mean()
        dist=np.linalg.norm(v[:,None]-v,axis=2)/radius
        np.testing.assert_allclose(dist,np.linalg.norm(self.x[:,None]-self.x,axis=2),atol=3.e-7)

    def test_assignment_uses_only_support(self):
        original=frames(self.x,self.keys)
        alt=self.x.copy()
        alt[4]*=-1
        for name,v in frames(alt,self.keys).items():
            np.testing.assert_array_equal(original[name][:4],v[:4])
        perm=[3,2,0,1,4]
        for name,v in frames(self.x[perm],self.keys).items():
            np.testing.assert_array_equal(original[name][perm],v)

    def test_invalid(self):
        x=self.x.copy()
        x[2]=x[1]
        with self.assertRaises(ValueError):frames(x,self.keys)
        with self.assertRaises(ValueError):frames(self.x,self.keys[:2])
        with self.assertRaises(ValueError):frames(self.x,np.zeros_like(self.keys))

    def test_replay(self):
        check()


if __name__=='__main__':unittest.main()
