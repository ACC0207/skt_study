""" Calculs de la partie IV. 4 pour analyser les deux solutions de mode 2 :
- Figure 4.2 du rapport (profils des deux solutions de mode 2 et direction presque dans le noyau de DH) ;
- plus petites valeurs singulières de DH^{<N} sur les modes pairs / impairs et ||A||,
  pour les solutions de d2 = 0.005 puis le long des deux branches de mode 2.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from skt import utils, plot
from skt import continuation_d2
from skt.cap import conditionnement

D2_VALEURS = [0.01, 0.005, 0.002, 0.001]

## chemin de la Figure 4.2, indépendant du dossier depuis lequel on lance le script
RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHEMIN_FIGURE = os.path.join(RACINE, "notebooks", "plot", "plot_IV_4", "plot_2.png")


def afficher(nom, X, p):
  c = conditionnement(X, p)
  print(f"{nom:34s} ||A|| = {c['norme_A']:10.3e}   sigma_min : pairs = {c['sigma_min_pairs']:.2e}, "
        f"impairs = {c['sigma_min_impairs']:.2e}   (couplage {c['couplage_pairs_impairs']:.0e})")


def main():
  sol, params = utils.load_solutions()
  mode2 = [(X, p) for X, p in zip(sol, params) if abs(X[-1] - 0.1946) < 5e-4] ## solutions de mode 2
  mode2.sort(key=lambda t: utils.eval_cos_series(t[0][:-1], np.array([0.0]))[0])
  print("d2 = 0.005, solutions de mode 2 :")
  for (X, p), nom in zip(mode2, ["solution 1 (minimum aux bords)", "solution 5 (maximum aux bords)"]):
    afficher(nom, X, tuple(p))
  fig = plot.plot_mode2_translation(mode2[0][0], mode2[1][0], tuple(mode2[0][1]))
  fig.savefig(CHEMIN_FIGURE, dpi=200, bbox_inches="tight")
  print(f"Figure 4.2 enregistrée dans {CHEMIN_FIGURE}")
  plt.show()  ## fermer la fenêtre pour lancer la suite (continuation)

  ## continuation le long des deux branches
  tableau, _ = continuation_d2.methode_avec_continuation(n_runs=100, n_steps=1000, N=80, tau=0.24, rho=1.3,
  epsilon=1e-10, tol=0.001, delta_s=0.0015)
  p_fixes = tuple(params[0][:6])  ## a1, b1, c1, a2, b2, c2
  deja_vu = set()
  for s, d in tableau:
    nom = plot.classify_branch_mode(s)
    if not nom.startswith("Mode 2") or nom in deja_vu:
      continue
    deja_vu.add(nom)
    print(f"\n{nom} :")
    d = np.asarray(d)
    for d2 in D2_VALEURS:
      i = int(np.argmin(np.abs(d - d2)))
      afficher(f"  d2 = {d[i]:.2e}", np.asarray(s[i]), p_fixes + (d[i],))


if __name__ == "__main__":
  main()
