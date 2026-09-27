import numpy as np
from skt.spectral import (
    cosine_convolution,
    laplacian_eigenvalues,
    multiplication_matrix,
)


def test_laplacian_spectrum():
    lambdas = laplacian_eigenvalues(4)
    expected = np.array([0.0, np.pi**2, 4.0 * np.pi**2, 9.0 * np.pi**2])
    assert np.allclose(lambdas, expected, atol=1e-12)


def test_cosine_convolution_analytic():
    N = 8
    # v(x) = cos(\pi x) => a_1 = 0.5, a_k = 0 sinon
    v = np.zeros(N)
    v[1] = 0.5

    # v^2(x) = 0.5 + 0.5*cos(2\pi x) => c_0 = 0.5, c_2 = 0.25
    w = cosine_convolution(v, v)

    w_expected = np.zeros(N)
    w_expected[0] = 0.5
    w_expected[2] = 0.25

    assert np.allclose(w, w_expected, atol=1e-14)


def test_multiplication_matrix_bilinearity():
    N = 6
    u = np.random.randn(N)
    v = np.random.randn(N)

    # M_u @ v doit être rigoureusement égal à M_v @ u (commutativité du produit scalaire de fonctions)
    prod_uv = multiplication_matrix(u) @ v
    prod_vu = multiplication_matrix(v) @ u

    assert np.allclose(prod_uv, prod_vu, atol=1e-13)