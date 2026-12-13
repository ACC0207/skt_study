import numpy as np
from skt import utils


def test_convolution_cos() :
    ## v(x) = cos(pi x) donc v_1 = 1/2 avec la convention v = v_0 + 2 sum v_k cos(k pi x)
    v = np.zeros(4) ; v[1] = 0.5
    ## v^2 = 1/2 + 1/2 cos(2 pi x) donc (v*v)_0 = 1/2 et (v*v)_2 = 1/4
    vv = utils.convol_non_tronque(v, v)
    attendu = np.zeros(len(vv)) ; attendu[0] = 0.5 ; attendu[2] = 0.25
    assert np.allclose(vv, attendu)


def test_convolution_commutative() :
    rng = np.random.default_rng(0)
    u = rng.standard_normal(6)
    v = rng.standard_normal(6)
    assert np.allclose(utils.convol_non_tronque(u, v), utils.convol_non_tronque(v, u))


def test_inverse() :
    ## v(x) = 2 + cos(pi x) ne s'annule pas, on compare son inverse à 1/v(x)
    N = 40
    v = np.zeros(N) ; v[0] = 2 ; v[1] = 0.5
    w = utils.inverse(v)
    x = np.linspace(0, 1, 11)
    assert np.allclose(utils.eval_cos_series(w, x), 1/(2 + np.cos(np.pi*x)), atol=1e-12)
