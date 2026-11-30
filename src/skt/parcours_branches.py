import numpy as np
import os
from skt import continuation_d2
from skt import newton
from collections import deque


def locate_bifurcation(f,w_left, w_right, eps=1e-3, n_iter=50):
    "Algo de dichotomie pour localiser l'endroit de la bifurcation. f est le déterminant"
    u=w_left; v=w_right
    compteur=0
    s_u = f(u)
    while compteur < n_iter and np.linalg.norm(u-v) > eps:
        w=(u+v)/2
        s_w=f(w)
        if s_u*s_w<0:
            v=w
        else:
            u=w
        compteur+=1
    return (u+v)/2


def switch_branch(w, w_star, delta_s=0.03, eps=1e-6, sign=+1):
    X, d2=w_star[:-1], float(w_star[-1])
    H, DH = continuation_d2.D_H_d2_dynamique(X, d2)
    _, sigma, V = np.linalg.svd(DH) 
    rn=V[-2]
    w_pred = w_star + sign * delta_s * rn
    def H_DH_extended(w):
            u=w[:-1]
            d2_curr=w[-1]
            h, d_H= continuation_d2.D_H_d2_dynamique(u,d2_curr)
            g= (w-w_star)@rn -delta_s
            Dg = rn[None, :]
            DH=np.vstack((Dg, d_H))
            H_d2 = np.concatenate(([g], h))
            return H_d2, DH
    
    w1=newton.newton(H_DH_extended, w_pred, eps, newton.norme_l1_nu_d2_variable)
    return w1


def explore_bifurcation_graph(sol_init, n_steps=200, delta_s=0.05, tol_bif_dist=1e-2, eps=1e-8):
    "sol_init est la liste de solutions initiales"
    queue = deque()  # Contient des tuples (w_start, direction)
    bifurcations_connues = []  
    toutes_les_branches = []

    for X0, d20 in sol_init:
        w0 = np.append(X0, d20)
        queue.append((w0, +1))
        queue.append((w0, -1))

    while queue : 
         break
    return None
