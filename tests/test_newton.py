import numpy as np
import pytest
from skt.newton import newton_solve


def mock_quadratic_system(x: np.ndarray):
    x1, x2 = x[0], x[1]
    F = np.array([x1**2 + x2**2 - 2.0, x1**2 - x2], dtype=np.float64)
    JF = np.array([[2.0 * x1, 2.0 * x2], [2.0 * x1, -1.0]], dtype=np.float64)
    return F, JF


def test_newton_convergence_and_order():
    # Initialisation pas trop loin de la solution
    x0 = np.array([1.5, 1.5], dtype=np.float64)
    x_sol, success, history = newton_solve(
        mock_quadratic_system, x0, tol=1e-13, max_iter=15
    )

    # Vérification de la convergence
    assert success, "Le solveur de Newton n'a pas convergé."
    assert np.allclose(
        x_sol, np.array([1.0, 1.0]), atol=1e-12
    ), f"Erreur sur la racine : {x_sol}"

    # Vérification de la vitesse quadratique de la convergence
    valid_hist = [res for res in history if res > 1e-12]
    assert (
        len(valid_hist) >= 2
    ), "Trop peu d'itérations pour mesurer le taux de convergence."

    rates = []
    for k in range(len(valid_hist) - 1):
        rate = valid_hist[k + 1] / (valid_hist[k] ** 2)
        rates.append(rate)

    assert all(
        np.isfinite(r) for r in rates
    ), "Divergence ou indétermination du ratio quadratique."
    assert rates[-1] < 10.0, f"Défaut de convergence quadratique : {rates}"


def test_newton_singular_jacobian():
    # En x = [0, 0], la première ligne de JF s'annule identiquement
    x0 = np.array([0.0, 0.0], dtype=np.float64)
    with pytest.raises(np.linalg.LinAlgError):
        newton_solve(mock_quadratic_system, x0, max_iter=5)


if __name__ == "__main__":
    # Exécution directe sans passer par pytest si besoin
    test_newton_convergence_and_order()
    test_newton_singular_jacobian()
    print("Tous les tests unitaires de Newton sont validés.")