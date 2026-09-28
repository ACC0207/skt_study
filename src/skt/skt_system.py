"""Fichier de résolution de l'équa diff.

Modélise le système non linéaire stationnaire réduit :
    -d_2 \Delta v = v(a_2 - c_2 v) - b_2 \tau
    \int_0^1 [a_1 / v(x) - b_1 \tau / v(x)^2 - c_1] dx = 0

sur \Omega = (0, 1) avec conditions de Neumann homogènes.
"""

import numpy as np
from scipy.fft import dct

from skt.parameters import SKTParameters
from skt.spectral import laplacian_eigenvalues, multiplication_matrix



def coeffs_to_nodal(v_hat: np.ndarray, M: int) -> np.ndarray:
    r"""Évalue le profil v aux M nœuds de Tchebychev-Gauss-Lobatto x_j = j / (M - 1)."""
    v_pad = np.zeros(M, dtype=np.float64)
    v_pad[: len(v_hat)] = v_hat
    return dct(v_pad, type=1)


def nodal_to_coeffs(values: np.ndarray, N: int) -> np.ndarray:
    r"""Projette un champ physique discrétisé aux nœuds sur les N premiers modes."""
    M = len(values)
    coeffs_full = dct(values, type=1) / (2.0 * (M - 1))
    return coeffs_full[:N]


def skt_residual(
    X: np.ndarray,
    params: SKTParameters,
    M: int = 128,
) -> np.ndarray:
    r"""Calcule le vecteur résidu augmenté F(X) \in \mathbb{R}^{N+1}.

    X = [\hat{v}_0, ..., \hat{v}_{N-1}, \tau]^T.
    """
    v_hat = X[:-1]
    tau = X[-1]
    N = len(v_hat)

    lambdas = laplacian_eigenvalues(N)
    M_v = multiplication_matrix(v_hat)

    F_v=np.dot(-params.d2*np.diag(lambdas)+params.a2*np.eye(N)-params.c2*M_v,v_hat)
    F_v[0] -= params.b2 * tau


    # Évaluation collocation pour les termes non polynomiaux
    V = coeffs_to_nodal(v_hat, M)
    if np.any(V <= 0.0):
        raise ValueError("Violation de positivité : inf_{x} v(x) <= 0.")

    G=params.a1/V - params.b1*tau/(V**2)-params.c1
    F_tau = nodal_to_coeffs(G, 1)[0]  

    return np.concatenate([F_v, [F_tau]])


def skt_jacobian(
    X: np.ndarray,
    params: SKTParameters,
    M: int = 128,
) -> np.ndarray:
    r"""Assemble la Jacobienne par blocs DF(X) \in \mathcal{M}_{N+1}(\mathbb{R})."""
    v_hat = X[:-1]
    tau = X[-1]
    N = len(v_hat)

    J = np.zeros((N + 1, N + 1), dtype=np.float64)

    lambdas = laplacian_eigenvalues(N)
    M_v = multiplication_matrix(v_hat)
    e0=np.zeros(N)
    e0[0]=1

    J[:N, :N] = -params.d2*np.diag(lambdas)+params.a2*np.eye(N)-2*params.c2*M_v  # <--- Complète ici (Bloc N x N)
    J[:N, N] = -params.b2*e0

    V = coeffs_to_nodal(v_hat, M)
    if np.any(V <= 0.0):
        raise ValueError("Violation de positivité : inf_{x} v(x) <= 0.")
    PHI=2*params.b1*tau/(V**3)-params.a1/(V**2)
    G=-params.b1/(V**2)
    Phi_vec=nodal_to_coeffs(PHI,N)

    J[N, :N] = 2*Phi_vec
    J[N,0]=Phi_vec[0]
    J[N, N] = nodal_to_coeffs(G,1)[0]   

    return J