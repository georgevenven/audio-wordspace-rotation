"""Check lengths, recovery, binding independence and rank on unseen synthetic rows."""
import unittest

import numpy as np
from linear import FullMap, reflect, extension


class Geometry(unittest.TestCase):
    def test_random_widths(self):
        rng = np.random.default_rng(132537)
        for n,d,k in [(2,2,2),(4,5,12),(8,16,91),(4,1536,6656),(16,80,120)]:
            r = rng.normal(size=(n,d))
            w = rng.normal(size=(n,k))
            x = rng.normal(size=(18,d))
            for center in (False,True):
                m = FullMap(r,w,center=center,gain=3.5)
                other = FullMap(r[rng.permutation(n)],w,center=center,gain=3.5)
                self.assertEqual(m.state_id(),other.state_id())
                for oriented in (True,False):
                    h = m(x,oriented=oriented)
                    z = (x-m.origin)*m.gain
                    np.testing.assert_allclose(h@h.T,z@z.T,rtol=1e-10,atol=1e-9)
                    np.testing.assert_allclose(x,m.inverse(h,oriented=oriented),atol=1e-10)
                    np.testing.assert_allclose(m(x[5:6],oriented=oriented),h[5:6],atol=1e-10)
                    if d<100:
                        basis = m(np.eye(d)+m.origin,oriented=oriented)/m.gain
                        np.testing.assert_allclose(basis@basis.T,np.eye(d),atol=1e-10)
                # Only this diagnostic discards the orthogonal residual.
                reduced = ((x-m.origin)@m.acoustic_axes.T)@m.native_axes
                np.testing.assert_allclose((m(x)/m.gain)@m.native_axes.T,
                                           reduced@m.native_axes.T,atol=1.e-10)
                basis_r = m(r)/m.gain
                np.testing.assert_allclose(basis_r, (r-m.origin)@m.acoustic_axes.T@m.native_axes,
                                           atol=1.e-10)

    def test_antipodal(self):
        a = np.eye(5)
        b = np.diag([1,1,-1,1,-1])
        np.testing.assert_allclose(reflect(a,extension(a,b)),b)

    def test_invalid(self):
        for v,w in [(np.zeros((2,4)),np.eye(4)), (np.eye(4),np.zeros((4,8))),
                    (np.eye(4),np.eye(4)[:,:2]),(np.ones((4,5)),np.eye(7)[:4])]:
            with self.assertRaises(ValueError):
                FullMap(v,w)


if __name__=='__main__':
    unittest.main()
