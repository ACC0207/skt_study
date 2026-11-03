import json
import os
import numpy as np

NOMS_PARAMS = ["a1", "b1", "c1", "a2", "b2", "c2", "d2"]

def params_to_array(params):
    return np.array([
        params.a1, params.b1, params.c1,
        params.a2, params.b2, params.c2,
        params.d2,
    ])

def norme_l1_nu(u, nu=1) :  
    N = len(u) - 1
    weights = [1]  + [2*(nu **(j+1))for j in range(N)]
    norme = 0 
    for i in range(N+1):
        norme += np.abs(u[i]) * weights[i]
    return norme 

def eval_cos_series(coefs, x):
    """v(x) = c_0 + 2 * sum_{k>=1} c_k cos(k pi x)"""
    v = coefs[0] * np.ones_like(x)
    for k in range(1, len(coefs)):
        v += 2 * coefs[k] * np.cos(k * np.pi * x)
    return v

def save_solutions(sol, valeurs_params, path="data/solutions.json", tol=0.02):
    """Ajoute au fichier les nouvelles solutions X = (v, tau) avec les paramètres pour lesquels elles ont été calculées"""
    donnees = []
    if os.path.exists(path):
        with open(path) as f:
            donnees = json.load(f)

    for X, p in zip(sol, valeurs_params):
        if not any(
            np.linalg.norm(np.asarray(X[:5]) - np.asarray(d["v"][:5])) < tol
            and abs(float(X[-1]) - d["tau"]) < tol
            and np.linalg.norm(np.asarray(p) - np.array([d["params"][k] for k in NOMS_PARAMS])) < tol
            for d in donnees
        ):
            donnees.append({
                "params": dict(zip(NOMS_PARAMS, np.asarray(p).tolist())),
                "v": np.asarray(X[:-1]).tolist(),
                "tau": float(X[-1])
            })
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(donnees, f, indent=2)

def load_solutions(path="data/solutions.json"):
    """Renvoie (sol, valeurs_params) enregistrées par save_solutions"""
    with open(path) as f:
        donnees = json.load(f)
    sol = [np.array(d["v"] + [d["tau"]]) for d in donnees]
    valeurs_params = [np.array([d["params"][k] for k in NOMS_PARAMS]) for d in donnees]
    return sol, valeurs_params

def clear_solutions(path="data/solutions.json"):
  """Vide le fichier JSON de solutions."""
  if os.path.exists(path):
    with open(path, "w") as f:
      json.dump([], f, indent=2)

def toeplitz(u) : 
    N = len(u)
    A = np.zeros((N,N))
    for i in range(N) : 
        for j in range(N) : 
            k = int(np.abs(i-j))
            A[i][j] = u[k]
    return A

def hankel(u) : 
    N = len(u)
    A = np.zeros((N,N))
    for i in range(N):
        for j in range(N):
            if i + j < len(u):
                A[i][j] = u[i+j]
    return A 


def mul_operator(u):
    """la matrice associée à l'opérateur de multiplication par u"""
    T = toeplitz(u)
    H = hankel(u)
    H[:, 0] = 0
    return T + H

def mul_operator_non_tronque(u):
    """ Nécessaire pour la CAP d'avoir toutes les harmoniques """
    N=len(u)
    dim_target=2*N-1
    u_padded=np.zeros(2*dim_target)
    u_padded[:N]=u
    i=np.arange(dim_target)[:, None]
    j=np.arange(N)[None, :]
    T = u_padded[np.abs(i - j)] ## matrice de Toeplitz non tronquée
    H=u_padded[i + j] ## matrice de Hankel non tronquée
    H[:, 0] = 0
    return T+H


def inverse(v):
    N = len(v)
    M = mul_operator(v)
    one = np.zeros(N) ; one[0]=1
    w = np.linalg.solve(M,one)
    return w


def convol(u,v) : 
    """On renvoie les coefficients de Fourier de uv obtenu par produit de convolution
    """
    return np.matmul(mul_operator(u), v)

def convol_non_tronque(u,v):
    return np.matmul(mul_operator_non_tronque(u), v)

def convol_arbitraire(u, h):
  """Convolution pour deux vecteurs de tailles quelconques.

  Vecteur de sortie taille len(u) + len(h) - 1. Nécessaire si u et v ne sont pas de même dimension. 
  """
  Nu, Nh = len(u), len(h)
  out_dim = Nu + Nh - 1

  # m + j maximal vaut (out_dim - 1) + (Nh - 1) = out_dim + Nh - 2
  # u_pad doit donc avoir une taille d'au moins out_dim + Nh
  u_pad = np.zeros(out_dim + Nh)
  u_pad[:Nu] = u

  m = np.arange(out_dim)[:, None]  # Lignes : modes de sortie m
  j = np.arange(Nh)[None, :]  # Colonnes : modes d'entrée j

  T = u_pad[np.abs(m - j)]
  H = u_pad[m + j]
  H[:, 0] = 0.0  # Première colonne de Hankel nulle pour le mode constant

  return (T + H) @ h

