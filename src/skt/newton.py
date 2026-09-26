from typing import Callable, Tuple
import numpy as np


def newton_solve(
    problem_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 20,
) -> Tuple[np.ndarray, bool, list[float]]:
    # Newton non-amorti
    x = np.array(x0, dtype=np.float64, copy=True)
    history = []

    for it in range(max_iter):
        F, JF = problem_fn(x)
        res = float(np.linalg.norm(F, ord=np.inf))
        history.append(res)

        if res < tol:
            return x, True, history

        delta = np.linalg.solve(JF, -F)
        x += delta

    F, _ = problem_fn(x)
    res = float(np.linalg.norm(F, ord=np.inf))
    history.append(res)

    return x, (res < tol), history