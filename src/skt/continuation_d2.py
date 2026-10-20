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



def D_H_d2_dynamique(X, d2):
    N = len(X) - 1
    v, tau = X[:-1], X[-1]

    identity = np.eye(N)
    e0 = np.zeros(N) ; e0[0] = 1

    lap = np.diag([-(n*np.pi)**2 for n in range(N)])

    lap_v = np.matmul(lap, v)
    
    vv = utils.convol(v, v)
    Mv = utils.mul_operator(v)
    FX = lap_v + (a_2 / d2)*v - (c_2/d2)*vv - (b_2/d2)*tau*e0 # vecteur F(X)
    w = utils.inverse(v) 
    ww = utils.convol(w,w)
    www = utils.convol(ww,w) 
    GX = a_1 * w[0] - b_1*tau*ww[0] - c_1
    H = np.concatenate((FX, np.array([GX])))

    DF_v = lap + (a_2 / d2)*identity - 2*(c_2/d2)*Mv # opérateur DF(u) 
    DF_tau = (-b_2/d2 * e0)[:, None]
    DF = np.hstack((DF_v, DF_tau))

    psi = -a_1 * ww + 2 * b_1 * tau * www
    DG_v = (2.0 * psi)[None, :]
    DG_v[0, 0] = psi[0]
    DG_tau = np.array([[-b_1*ww[0]]])
    DG = np.hstack((DG_v, DG_tau))
    
    DH = np.vstack((DF,DG))
    D_F_d2= ((-1.0/(d2**2))*(a_2*v-c_2*vv-b_2*tau*e0))[:, None] ## différentielle par rapport à d2
    d_H = np.vstack((D_F_d2, np.zeros((1, 1))))
    D_H_d2= np.hstack((DH, d_H))
    return H, D_H_d2

def find_v0(D_H_d2, v_prev= None):
    U, sigma, V= np.linalg.svd(D_H_d2)
    v0_1=V[-1]
    if v_prev is None:
        return v0_1 if v0_1[-1] > 0 else -v0_1 #démarrage pour les d2 croissants mais on peut changer
    if np.dot(v_prev, v0_1) < 0:  
        return -v0_1
    return v0_1

    


def find_next_x1_d2(u, d2, v_prev, eps, delta_s=0.01):
    w=np.append(u,d2)
    d_H= D_H_d2_dynamique(u,d2)[1]
    v0=find_v0(d_H, v_prev)
    w_pred= w+delta_s*v0

    def H_DH_continuation(w):
        u=w[:-1]
        d2_curr=w[-1]
        H, d_H= D_H_d2_dynamique(u,d2_curr)
        g= np.dot(w-w_pred, v0)
        Dg = v0[None, :]
        DH=np.vstack((Dg, d_H))
        H_d2 = np.concatenate(([g], H))
        return H_d2, DH

    w1=newton.newton(H_DH_continuation, w_pred, eps)
    return w1[:-1], w1[-1], v0

def approximate_DH_inv(X):
     DH_approch=approx_solution.H_DH(X)[1]
     DH_approx_inv=np.linalg.inv(DH_approch)
     N=len(DH_approch)
     DH_inv=np.zeros((2*N-2))
     DH_inv[:N,:N]=DH_approx_inv
     for i in range(N+1, 2*N-2):
          DH_inv[i,i]=1/(np.pi*i)**2
     return DH_inv


def methode_avec_continuation(n_runs, n_steps, N, tau, rho, epsilon, tol):
    if not os.path.exists("data/solutions.json"):
        runs_conv=approx_solution.multi_start(n_runs,N,tau, rho,epsilon, tol) ## enregistre ses solutions dans data/solutions.json
        if len(runs_conv)==0:
            print("Aucune solution intiale non constante")
            return [], []
    sol_stock, params_stock = utils.load_solutions()
    tableau_sol_d2=[]
    n=len(sol_stock)
    for i in range(n):
        X, d2 = sol_stock[i], params_stock[i][-1]
        v_prev=None
        sol, valeurs_d_2=[],[]
        for _ in range(n_steps):
            try:
                with np.errstate(all="ignore"):
                    X, d2, v_prev= find_next_x1_d2(X, d2, v_prev, epsilon, delta_s=0.1)
                    if (X is not None and np.all(np.isfinite(X)) and approx_solution.is_positive(X)):
                        sol.append(X)
                        valeurs_d_2.append(d2)
            except np.linalg.LinAlgError:
                        break
        tableau_sol_d2.append((sol, valeurs_d_2))
    return tableau_sol_d2


def main() : 
    epsilon = 1e-10
    approx_solution.comparaison_A_B_C()
    N = 20
    tol= 0.02 ## tolérance pour savoir si u est constante ou pas
    tau = 0.24
    rho = 1.3
    X = approx_solution.initialize(N,tau,rho)
    X_init = X.copy()  # newton modifie X en place
    n_runs=100
    n_steps=20

    tableau_sol_d2=methode_avec_continuation(n_runs, n_steps, N, tau, rho, epsilon, tol)
    plot.plot_all_bifurcation_branches(tableau_sol_d2)
    n=len(tableau_sol_d2)
    for i in range(n):
        sol, valeurs_d_2=tableau_sol_d2[i]
        if len(sol) > 0:
            #plot.plot_bifurcation_diagram(sol, valeurs_d_2)


            idx_echantillon = np.linspace(0, len(sol) - 1, min(6, len(sol)), dtype=int)
            echantillon_runs = [(sol[i], sol[i]) for i in idx_echantillon]
            #plot.plot_coefficients(echantillon_runs)


if __name__ == "__main__":
    main()