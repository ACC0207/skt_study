import numpy as np
from skt.continuation_all_params import H_DH_params_dynamique

PARAMS = (4.0, 1.0, 6.0, 1.0, 1.0, 1.0, 0.005) ## a1, b1, c1, a2, b2, c2, d2 comme dans le rapport


def H_DH(X, p) :
    H, DH = H_DH_params_dynamique(X, p)
    return H, DH[:, :len(X)] ## on garde seulement la différentielle par rapport à X = (v, tau)


def test_solution_constante() :
    ## (c*, tau*) de la partie III. 2. 1 doit être un zéro de H
    a1, b1, c1, a2, b2, c2, d2 = PARAMS
    A, B, C = a1/a2, b1/b2, c1/c2
    c_etoile = a2/c2 * (A - B)/(C - B)
    tau_etoile = a2**2 * (A - B)*(C - A) / (b2*c2*(C - B)**2)
    assert np.isclose(c_etoile, 0.6) and np.isclose(tau_etoile, 0.24)

    N = 10
    X = np.zeros(N + 1) ; X[0] = c_etoile ; X[-1] = tau_etoile
    H, _ = H_DH(X, PARAMS)
    assert np.allclose(H, 0, atol=1e-12)


def test_differentielle() :
    ## on compare DH(X)h avec (H(X + eps h) - H(X - eps h)) / (2 eps), l'erreur est en O(eps^2)
    N = 20
    X = np.zeros(N + 1) ; X[0] = 0.5 ; X[1] = 0.1 ; X[2] = -0.03 ; X[-1] = 0.2
    rng = np.random.default_rng(1)
    h = np.zeros(N + 1) ; h[:5] = rng.standard_normal(5) ; h[-1] = rng.standard_normal()

    _, DH = H_DH(X, PARAMS)
    eps = 1e-5
    diff_finie = (H_DH(X + eps*h, PARAMS)[0] - H_DH(X - eps*h, PARAMS)[0]) / (2*eps)
    assert np.max(np.abs(diff_finie - DH @ h)) < 1e-6 * np.max(np.abs(DH @ h))
