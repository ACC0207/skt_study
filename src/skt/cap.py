""" Fichier propre avec les fonctions nécessaires à la réalisation de la cap """

import numpy as np
from skt import newton
from skt import parameters
from skt import utils
from skt import approx_solution
from skt import plot
import os

from skt.continuation_all_params import H_DH_params_dynamique

def H_DH(X, p):
    "H et DH (par rapport à X=(v,tau) seulement) pour les paramètres p = (a1, b1, c1, a2, b2, c2, d2)"
    H, DH = H_DH_params_dynamique(X, p)
    return H, DH[:, :len(X)]

def norme_l1_nu_modes(v_modes, nu=1.0):
    "On définit une norme qui calcule juste la norme des harmoniques"
    K = len(v_modes)
    if K == 0:
        return 0.0
    weights = np.ones(K)
    if K > 1:
        weights[1:] = 2.0 * (nu ** np.arange(1, K))
    return float(np.sum(np.abs(v_modes) * weights))

def eval_H_etendue(X, p):
    "Evalue H en tenant compte des harmoniques >=N, renvoie la projection de H sur les N premières harmoniques et celle sur les harmoniques plus grandes que N"

    N = len(X) - 1
    v, tau = X[:-1], X[-1]
    c_2 = p[5]
    vv=utils.convol_non_tronque(v,v)
    H,_=H_DH(X, p) ## H est de taille N+1
    return H, -c_2*vv[N:]


def approximate_DH_inv_finie(X, p):
    "Calcule la partie finie de l'inverse approchée de DH en u=(v,tau)"
    DH_approch=H_DH(X, p)[1]
    return np.linalg.inv(DH_approch)

def apply_DH_inv_infinie(X_queue, N_start, d_2):
    """ Applique la partie infinie de l'inverse approchée de DH à X, en supposant que N est l'indice du premier mode de la queue"""
    k = np.arange(N_start, N_start + len(X_queue))
    return -X_queue/(d_2 * (np.pi * k) ** 2)

def eval_Y(X_barre, p, nu=1.0):
    H_n, H_queue =eval_H_etendue(X_barre, p)
    N=len(X_barre)-1 ## Nombre de modes spatiau qui ne sont pas dans la queue
    DH_inv_finie=approximate_DH_inv_finie(X_barre, p)
    Part_n=np.matmul(DH_inv_finie, H_n )
    Part_queue=apply_DH_inv_infinie(H_queue, N, p[6])
    Part_lv=np.concatenate((Part_n[:-1], Part_queue))
    Part_tau=Part_n[-1]
    return norme_l1_nu_modes(Part_lv, nu) + abs(Part_tau)


def eval_Z1(X_barre, p, nu=1.0):
  a_1, b_1, c_1, a_2, b_2, c_2, d_2 = p
  v_barre, tau_barre = X_barre[:-1], X_barre[-1]
  N = len(v_barre)

  # Calculs des matrices projetées sur les n premières harmoniques
  DH_N = H_DH(X_barre, p)[1]
  A_N = np.linalg.inv(DH_N)

  w_barre = utils.inverse(v_barre)
  ww_barre = utils.convol(w_barre, w_barre)
  www_barre = utils.convol(ww_barre, w_barre)
  psi = -a_1 * ww_barre + 2.0 * b_1 * tau_barre * www_barre
  dG_tau_coeff = -b_1 * ww_barre[0]

  # Fonction B = I - A*DH(X_barre)
  def apply_B(h_v, h_tau):
    """ h est la perturbation qui se décompose sur X x R"""
    len_h = len(h_v)
    k_h = np.arange(len_h)

    # Produit de convolution non tronqué v_bar * h_v
    vh = (utils.convol_arbitraire(v_barre, h_v) if len_h > 0 else np.zeros(N))  # taille N + len_h - 1
    len_f = max(N, len(vh))

    f = np.zeros(len_f)
    if len_h > 0:
      f[:len_h] += -d_2 * (np.pi * k_h) ** 2 * h_v + a_2 * h_v # termes ne concernant que les len_h premières harmoniques
    f[: len(vh)] -= 2.0 * c_2 * vh # termes dus au produit de convolution
    f[0] -= b_2 * h_tau

    # Évaluation scalaire de D_G
    g = dG_tau_coeff * h_tau
    if len_h > 0:
      g += psi[0] * h_v[0]
      if len_h > 1:
        modes_max = min(len_h, len(psi))
        g += 2.0 * np.dot(psi[1:modes_max], h_v[1:modes_max])

    # Application de A = (A_N, A_infini)
    low_vec = np.concatenate((f[:N], [g]))
    w_low = A_N @ low_vec

    tail_f = f[N:]
    w_tail=apply_DH_inv_infinie(tail_f, N, d_2)

    v_tilde = np.concatenate((w_low[:N], w_tail))
    tau_tilde = w_low[-1]

    # h - A(DH * h)
    diff_v = -v_tilde
    if len_h > 0:
      diff_v[:len_h] += h_v
    diff_tau = h_tau - tau_tilde

    return norme_l1_nu_modes(diff_v, nu=nu) + abs(diff_tau)

  # Colonne E_tau
  norm_B_tau = apply_B(np.zeros(N), 1.0)  # xi_tau = 1

  # Colonnes E_j pour j dans [0, 2N - 2]
  max_spatial_col = 0.0
  for j in range(2 * N - 1):
    h_v = np.zeros(j + 1)
    h_v[j] = 1.0
    xi_j = 1.0 if j == 0 else 2.0 * (nu**j)

    norm_col = apply_B(h_v, 0.0) / xi_j
    if norm_col > max_spatial_col:
      max_spatial_col = norm_col

  # Majoration de la queue inspirée du papier de Maxime
  maj_queue = (a_2 + 2.0 * c_2 * norme_l1_nu_modes(v_barre, nu=nu)) / (
      d_2 * ((2 * N - 1) * np.pi) ** 2
  )
  Z1 = max(max_spatial_col, norm_B_tau, maj_queue)
  return Z1


def eval_Z2(X_barre, p, r_star, nu=1.0):
    a_1, b_1, c_1, a_2, b_2, c_2, d_2 = p
    v, tau = X_barre[:-1], X_barre[-1]
    N = len(v)

    ## Calcul de la norme d'opérateur de A 
    A_N = np.linalg.inv(H_DH(X_barre, p)[1])
    max_spatial_col = 0.0

    for j in range(N + 1):
        ksi_j = 1.0 if j == 0 else 2.0*(nu**j)
        norm_col = norme_l1_nu_modes(A_N[:N,j], nu=nu) / ksi_j + np.abs(A_N[-1, j]) 
        max_spatial_col = max(max_spatial_col,norm_col)

    norme_A = max( max_spatial_col, 1/(d_2 * ((np.pi*(N))**2)))
    w = utils.inverse(v)
    norme_w = norme_l1_nu_modes(w, nu=nu) ## norme d' l'inverse tronquée, on corrige par un facteur 1/(1-epsilon) cf notebook.
    
    ## erreur approxiamation de l'inverse 
    wv = utils.convol_non_tronque(w, v)
    one = np.zeros(len(wv)) ; one[0] = 1
    correction_inverse_approchee =  1 / (1 - norme_l1_nu_modes( utils.convol_non_tronque(w, v) - one, nu=nu))
    norme_w = norme_w * correction_inverse_approchee

    q = r_star * norme_w
    term_F = 2.0 * c_2
    term_w2 = (a_1 + b_1) * (norme_w)**3 * (2.0 - q) / ((1.0 - q) ** 2)
    term_w3 = (2.0* b_1* abs(tau) * (norme_w)**4 * (3.0 - 3.0 * q + q**2)/ ((1.0 - q) ** 3))
    term_dtau = 2.0 * b_1 * (norme_w)**3 / ((1.0 - q) ** 3)
    lipschitz_factor = term_F + term_w2 + term_w3 + term_dtau

    return norme_A*lipschitz_factor

def r_min(y,z1,z2):
   return (1-z1 - np.sqrt((1-z1)**2-2*y*z2))/z2

def main():
    sol, params =utils.load_solutions()
    nu = 1.0  
    r_star = 10e-5

    for x_barre, p in zip(sol, params) :  
        y_val = eval_Y(x_barre, p, nu=nu)
        z1_val = eval_Z1(x_barre, p, nu=nu)
        z2_val = eval_Z2(x_barre, p, r_star, nu=nu)
        r = r_min(y_val, z1_val, z2_val)
        print(f"Y  = {y_val:.4e}")
        print(f"Z1 = {z1_val:.4e}")
        print(f"Z2 = {z2_val:.4e}")

        if z1_val < 1 and 2*y_val*z2_val < (1-z1_val)**2 : 
            print(f"There exist an exact solution to the system in the ball of radius {r} around {x_barre}")
        else: 
            print(f"The theorem is not applicable")

if __name__ == "__main__":
    main()
