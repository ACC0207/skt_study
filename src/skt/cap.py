""" Fichier propre avec les fonctions nécessaires à la réalisation de la cap """

import numpy as np
from skt import newton
from skt import parameters
from skt import utils
from skt import approx_solution
from skt import plot
import os

params = parameters.SKTParameters()
a_1 = params.a1
b_1 = params.b1
c_1 = params.c1
a_2 = params.a2 
b_2 = params.b2
c_2 = params.c2
d_2=params.d2



def norme_l1_nu_modes(v_modes, nu=1.0):
    "On définit une norme qui calcule juste la norme des harmoniques"
    K = len(v_modes)
    if K == 0:
        return 0.0
    weights = np.ones(K)
    if K > 1:
        weights[1:] = 2.0 * (nu ** np.arange(1, K))
    return float(np.sum(np.abs(v_modes) * weights))

def eval_H_etendue(X):
    "Evalue H en tenant compte des harmoniques >=N, renvoie la projection de H sur les N premières harmoniques et celle sur les harmoniques plus grandes que N"

    N = len(X) - 1
    v, tau = X[:-1], X[-1]
    vv=utils.convol_non_tronque(v,v)
    H,_=approx_solution.H_DH(X) ## H est de taille N+1
    return H, -c_2*vv[N:]



def approximate_DH_inv_finie(X):
    "Calcule la partie finie de l'inverse approchée de DH en u=(v,tau)"
    DH_approch=approx_solution.H_DH(X)[1]
    return np.linalg.inv(DH_approch)

def apply_DH_inv_infinie(X_queue, N_start):
    """ Applique la partie infinie de l'inverse approchée de DH à X, en supposant que N est l'indice du premier mode de la queue"""
    k = np.arange(N_start, N_start + len(X_queue))
    return -X_queue/(d_2 * (np.pi * k) ** 2)

def eval_Y(X_barre, nu=1.0):
    H_n, H_queue =eval_H_etendue(X_barre)
    N=len(X_barre)-1 ## Nombre de modes spatiau qui ne sont pas dans la queue
    DH_inv_finie=approximate_DH_inv_finie(X_barre)
    Part_n=np.matmul(DH_inv_finie, H_n )
    Part_queue=apply_DH_inv_infinie(H_queue, N)
    Part_lv=np.concatenate((Part_n[:-1], Part_queue))
    Part_tau=Part_n[-1]
    return norme_l1_nu_modes(Part_lv, nu) + abs(Part_tau)

def eval_Z1(X_barre):
    return None

def main():
    sol, _ =utils.load_solutions()
    x_barre=sol[0]
    print(eval_Y(x_barre))

if __name__ == "__main__":
    main()
