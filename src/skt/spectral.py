"""Module d'analyse spectrale en base de Fourier-Cosinus sur (0, 1).
"""

import numpy as np

def laplacian_eigenvalues(N: int) -> np.ndarray:
    r"""Valeurs propres \lambda_k = (k * \pi)^2 de l'opérateur -\Delta avec Neumann sur (0, 1).

    Retourne un vecteur de taille N : [\lambda_0, ..., \lambda_{N-1}].
    """
    k = np.arange(N, dtype=np.float64)
    return (k * np.pi) ** 2


def multiplication_matrix(u: np.ndarray) -> np.ndarray:
    r"""Matrice M_u associée à v de sorte que le produit u*v soit le produit matriciel M_u*v.

    Utilise la décomposition Toeplitz + Hankel tronquée à l'ordre N.
    """
    u = np.asarray(u, dtype=np.float64)
    N = len(u)

    # Indices 2D pour vectorisation directe
    k = np.arange(N)[:, None]
    j = np.arange(N)[None, :]

    # 1. Matrice de Toeplitz : T_{k, j} = u_{|k - j|}
    diff_idx = np.abs(k - j)
    T = u[diff_idx]

    # 2. Matrice de Hankel tronquée : H_{k, j} = u_{k + j} si k + j < N, 0 sinon
    sum_idx = k + j
    mask = sum_idx < N
    H = np.zeros((N, N), dtype=np.float64)
    H[mask] = u[sum_idx[mask]]

    # 3. Assemblage avec pondération sur la première colonne (j = 0)
    M = T + H
    M[:, 0] *= 0.5

    return M


def cosine_convolution(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    r"""Produit discret tronqué \Pi_N(u \cdot v) = M_u * v."""
    return multiplication_matrix(u) @ np.asarray(v, dtype=np.float64)