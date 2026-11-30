"""Exploration des solutions : multi-start de Newton, puis continuations successives
à partir de solutions tirées dans le JSON, en y ajoutant au fur et à mesure les solutions trouvées."""

import random
import numpy as np
from skt import approx_solution, continuation_d2, utils, plot


def continuer(X, params, n_steps, epsilon, delta_s, bifurcations=None):
    """Continuation en d2 dans les deux sens depuis (X, params) (les autres paramètres restent ceux de parameters.py).
    Renvoie la branche entière (les deux moitiés recollées) et ses paramètres (7 paramètres par point, pour save_solutions).
    bifurcations : liste à laquelle on ajoute les points de bifurcation (X_bif, d2_bif) trouvés"""
    moities = []
    for direction in (-1, 1):
        s, valeurs_d2, raison = continuation_d2.continuer_demi_branche(X, params[6], direction, n_steps, epsilon, delta_s, bifurcations=bifurcations)
        print(f"    sens {direction:+d} : {len(s)} points, arrêt : {raison}")
        moities.append((s, [np.append(params[:6], d2) for d2 in valeurs_d2]))
    (sol_moins, params_moins), (sol_plus, params_plus) = moities
    return sol_moins[::-1] + [X] + sol_plus, params_moins[::-1] + [params] + params_plus


def deja_explore(X, params, branches_sol, branches_params, tol):
    """True si (X, params) est proche d'un point d'une branche déjà parcourue (même critère que save_solutions)"""
    return any(np.linalg.norm(X[:5] - Y[:5]) < tol and abs(X[-1] - Y[-1]) < tol and abs(params[6] - q[6]) < tol
               for s, v in zip(branches_sol, branches_params) for Y, q in zip(s, v))


def main():
    epsilon = 1e-10
    tol = 0.02  ## tolérance de similarité entre deux solutions (branche déjà parcourue)
    N = 500
    tau = 0.24
    rho = 1.5
    n_runs = 5000 ## multi-start
    n_rounds = 5  ## nombre de fois où l'on relance des continuations
    n_departs = 20  ## nombre de continuations par round
    n_steps = 1000
    delta_s = 0.015
    path = "data/solutions_exploration.json"  ## fichier propre à l'exploration 
    
    print(f"Multi-start : {n_runs} runs de Newton...")
    approx_solution.multi_start(n_runs, N, tau, rho, epsilon, 0, afficher=False, path=path)  ## ajoute au JSON les solutions vraiment différentes (tol = 0 : on garde aussi les constantes)
    print(f"Multi-start terminé : {len(utils.load_solutions(path)[0])} solutions dans le JSON")

    toutes_branches_sol, toutes_branches_params = [], []
    bifurcations = []  ## points de bifurcation (X_bif, d2_bif) de toutes les branches
    for r in range(n_rounds):
        sol_stock, params_stock = utils.load_solutions(path)
        if r == 0:  ## premier round : on part de toutes les solutions (celles du multi-start comprises)
            departs = list(range(len(sol_stock)))
        else:
            departs = random.sample(range(len(sol_stock)), min(n_departs, len(sol_stock)))
        print(f"\nRound {r + 1}/{n_rounds} : {len(departs)} continuations")
        for k, i in enumerate(departs):
            print(f"  départ {k + 1}/{len(departs)} (solution {i}, d2 = {params_stock[i][6]:.4f})")
            if deja_explore(sol_stock[i], params_stock[i], toutes_branches_sol, toutes_branches_params, tol):
                print("    déjà sur une branche parcourue : on passe")
                continue
            s, v = continuer(sol_stock[i], params_stock[i], n_steps, epsilon, delta_s, bifurcations)
            utils.save_solutions(s, v, path=path)  ## au fur et à mesure, sans les doublons
            toutes_branches_sol.append(s)
            toutes_branches_params.append(v)
            print(f"    nouvelle branche : {len(s)} points")
        print(f"Fin du round {r + 1} : {len(utils.load_solutions(path)[0])} solutions dans le JSON, {len(bifurcations)} bifurcations")

    plot.plot_bifurcation_diagram(toutes_branches_sol, toutes_branches_params, bifurcations)
    

if __name__ == "__main__":
    main()
