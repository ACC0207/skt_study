import numpy as np
from skt import newton


def systeme_test(x) :
    ## petit système dont les solutions sont (1, 1) et (-1, 1)
    x1, x2 = x
    F = np.array([x1**2 + x2**2 - 2, x1**2 - x2])
    DF = np.array([[2*x1, 2*x2], [2*x1, -1.0]])
    return F, DF


def test_newton_converge() :
    x = newton.newton(systeme_test, np.array([1.5, 1.5]), 1e-12, np.linalg.norm)
    assert x is not None
    assert np.allclose(x, [1, 1])


def test_newton_jacobienne_singuliere() :
    ## en (0,0) la première ligne de DF est nulle, newton doit renvoyer None
    x = newton.newton(systeme_test, np.array([0.0, 0.0]), 1e-12, np.linalg.norm)
    assert x is None
