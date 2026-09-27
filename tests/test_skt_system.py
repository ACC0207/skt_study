r"""Validation unitaire du système résiduel et du gradient de Fréchet."""

import numpy as np
import pytest
from skt.skt_sytem import SKTParameters, skt_jacobian, skt_residual



@pytest.fixture
def benchmark_params() -> SKTParameters:
    return SKTParameters(
        a1=5.0, b1=1.0, c1=2.0,
        a2=2.0, b2=1.0, c2=1.0,
        d2=0.05,
    )


def test_skt_jacobian_finite_differences(benchmark_params):
    r"""Test de gradient : ||DF(X)h - [F(X+eps*h) - F(X-eps*h)] / (2*eps)||_inf = O(eps^2)."""
    N = 8
    M = 64
    eps = 1e-7

    # État non linéaire admissible v(x) > 0
    np.random.seed(42)
    v_hat = np.zeros(N)
    v_hat[0] = 2.0        # Moyenne spatiale
    v_hat[1] = 0.2        # Mode cos(\pi x)
    v_hat[2] = -0.05      # Mode cos(2\pi x)
    tau = 1.5

    X0 = np.concatenate([v_hat, [tau]])

    JF_analytic = skt_jacobian(X0, benchmark_params, M=M)

    # Calcul de la Jacobienne par différences finies centrées colonne par colonne
    dim = N + 1
    JF_numeric = np.zeros((dim, dim))

    for j in range(dim):
        ej = np.zeros(dim)
        ej[j] = 1.0

        F_plus = skt_residual(X0 + eps * ej, benchmark_params, M=M)
        F_minus = skt_residual(X0 - eps * ej, benchmark_params, M=M)

        JF_numeric[:, j] = (F_plus - F_minus) / (2.0 * eps)

    # Tolérance fixée à 1e-6 pour capter tout facteur 2 ou signe manquant
    max_err = np.max(np.abs(JF_analytic - JF_numeric))
    assert max_err < 1e-6, f"Divergence Jacobienne analytique vs numérique : {max_err}"