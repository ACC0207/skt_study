# Étude du système SKT

Projet réalisé par Étienne Chevrolat et Adrien Chaudeurge (septembre - décembre 2026).

On étudie en dimension 1 un système limite du modèle SKT, un modèle de compétition entre deux espèces avec diffusion croisée :

$$
\begin{cases}
d_2 v'' + v(a_2 - c_2 v) - b_2 \tau = 0 \quad \text{sur } (0,1), \\
\displaystyle\int_0^1 \left( \frac{a_1}{v} - \frac{b_1 \tau}{v^2} - c_1 \right) dx = 0, \\
v'(0) = v'(1) = 0.
\end{cases}
$$

Le travail se fait en trois étapes :

1. calcul de solutions approchées par méthode spectrale (base de cosinus) et méthode de Newton ;
2. suivi des branches de solutions par continuation lorsque $d_2$ varie ;
3. preuve assistée par ordinateur de l'existence de solutions exactes près des solutions approchées (théorème de Newton-Kantorovitch). Les bornes sont pour l'instant calculées en flottants, sans arithmétique d'intervalles.

Le rapport complet est dans `notebooks/SKT.ipynb`.

## Installation

Python 3.10 ou plus.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Utilisation

À lancer depuis la racine du dépôt :

```bash
python -m skt.approx_solution   # solutions approchées
python -m skt.continuation_d2   # continuation en d2
python -m skt.cap               # preuve assistée par ordinateur
python -m skt.conditionnement   # partie IV. 4 : Figure 4.2, valeurs singulières de DH et ||A|| (solutions de mode 2)
```

Les paramètres se modifient dans `src/skt/parameters.py`.

Pour lancer les tests : `pytest`

## Organisation

- `src/skt/` : code
- `notebooks/` : rapport et figures
- `data/` : solutions sauvegardées
- `tests/` : tests

## Références

- Y. Lou, W.-M. Ni, S. Yotsutani, *On a limiting system in the Lotka–Volterra competition with cross-diffusion*, 2004.
- M. Breden, *Computer-assisted proofs for differential equations and dynamical systems*, HDR, École polytechnique, 2025.
- M. Breden, *A short introduction to numerical continuation methods*, notes de cours.