import os
import numpy as np
from skt import newton
from skt import parameters
from skt import utils
from skt import approx_solution
from skt import plot

 
params = parameters.SKTParameters()


def H_DH_params_dynamique(X, params):
    a1, b1, c1, a2, b2, c2, d2 = params
    N = len(X) - 1
    v, tau = X[:-1], X[-1]

    identity = np.eye(N)
    e0 = np.zeros(N) ; e0[0] = 1

    lap = np.diag([-(n*np.pi)**2 for n in range(N)])

    lap_v = np.matmul(lap, v)
    
    vv = utils.convol(v, v)
    Mv = utils.mul_operator(v)
    FX = d2*lap_v + a2*v - c2*vv - b2*tau*e0 # vecteur F(X)
    w = utils.inverse(v) 
    ww = utils.convol(w,w)
    www = utils.convol(ww,w) 
    GX = a1 * w[0] - b1*tau*ww[0] - c1
    H = np.concatenate((FX, np.array([GX])))

    DF_v = d2*lap + a2*identity - 2*c2*Mv # opérateur DF(u) 
    DF_tau = (-b2 * e0)[:, None]
    DF = np.hstack((DF_v, DF_tau))

    psi = -a1 * ww + 2 * b1 * tau * www
    DG_v = (2.0 * psi)[None, :]
    DG_v[0, 0] = psi[0]
    DG_tau = np.array([[-b1*ww[0]]])
    DG = np.hstack((DG_v, DG_tau))
    
    DH = np.vstack((DF,DG))
    dF_a2 = np.array(v)[:, None]
    dF_b2 = np.array(-tau * e0)[:, None]
    dF_c2 = np.array(-vv)[:, None]
    dF_d2 = np.array(lap_v)[:, None]
    dF_params = np.hstack((np.zeros((N, 3)), dF_a2, dF_b2, dF_c2, dF_d2))

    dG_params = np.array([w[0], -tau * ww[0], -1, 0, 0, 0, 0])[None, :]
    dH_params = np.vstack((dF_params, dG_params))
    DH = np.hstack((DH, dH_params))
    return H, DH


def H_DH_extended(w, w_pred, v7) : 
    H,DH = H_DH_params_dynamique(w[:-7], w[-7:])
    g = v7 @ (w - w_pred)
    dg = v7
    return np.concatenate((g, H)), np.vstack((dg, DH))
    
def branch_out(X, params, X_pred, params_pred, v_prev):
    """On est à un croisement ssi le déterminant de la différentielle étendue est nul. 
    En pratique on renvoie une direction correspondant à l'avant dernière valeur propre (quasi nulle) de la différentielle non étenude. 
    """
    _, DH = H_DH_params_dynamique(X, params)
    v7 = find_tangent_plane_vectors(DH)
    _, DH_extended = H_DH_extended(np.append(X, params), np.append(X_pred, params_pred), v7)
    
    det = np.linalg.det(DH_extended)
    _, sigma, V = np.linalg.svd(DH) 
    sigma_n = sigma[-1]
    #print(f"Avant dernière vap de la différentielle : {sigma_n}") 
    r_n = V[-8]
    if np.dot(v_prev, r_n) < 0:  
        return -r_n, det, sigma_n
    return r_n, det, sigma_n

def find_tangent_plane_vectors(DH, v_prev= None):
    """ v1, .. , vd sont des vecteurs dans l'espace tangent à la différentielle en x, tau
    """
    _, _, V= np.linalg.svd(DH)
    v7 = np.array(V[len(V)-7:])
    return v7

def find_next_X_params(X, params, v_prev, eps, delta_s=0.005, epsilon_branch = 1e-3):
    _, DH = H_DH_params_dynamique(X, params)
    v7 =find_tangent_plane_vectors(DH, v_prev)
    w=np.append(X,params)

    amplitudes_des_variations = np.array([delta_s/10 ,delta_s/10,delta_s/10, delta_s /10 ,delta_s / 10 , delta_s / 10 , delta_s/10 ]) ## c'est ici qu'on choisit dans quelle direction des paramètres on veut aller
    
    direction =amplitudes_des_variations @ v7
    w_pred = w + direction

    def H_DH_continuation(current_w):
        return H_DH_extended(current_w, w_pred, v7)

    w1=newton.newton(H_DH_continuation, w_pred.copy(), eps)
    if w1 is None : 
        print("Pas de convergence Newton avec la méthode de continuation")
        return None, None
    X1, params1 =  w1[:-7], w1[len(w1)-7:]
    rn, det, sigma_n = branch_out(X1, params1, X, params, v7[-1])
    if np.abs(det) < epsilon_branch : 
        ## on tente cette nouvelle branche 
        print(f"Nouvelle branche potentielle : {det}")
    return X1, params1


def methode_avec_continuation(params, n_runs, n_steps, N, tau, rho, epsilon, tol, delta_s):
    if not os.path.exists("data/solutions.json"):
        runs_conv=approx_solution.multi_start(n_runs,N,tau, rho,epsilon, tol) ## enregistre ses solutions dans data/solutions.json
        if len(runs_conv)==0:
            print("Aucune solution intiale non constante")
            return [], []
    sol_stock, params_stock = utils.load_solutions()
    X, params = sol_stock[-1], params_stock[-1] ## on repart de la dernière solution stockée, avec ses paramètres
    v_prev=None
    sol, valeurs_params = [],[]
    for _ in range(n_steps):
        try:
            with np.errstate(all="ignore"):
                X1, params1 = find_next_X_params(X, params, v_prev, epsilon, delta_s)
        except np.linalg.LinAlgError:
            break
        if X1 is None or not np.all(np.isfinite(X1)) or not approx_solution.is_positive(X1) or approx_solution.is_u_constant(X1, tol):
            break
        sol.append(X1)
        X, params = X1, params1
        valeurs_params.append(params1)
    return sol, valeurs_params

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
    n_steps=1000
    params_init = utils.params_to_array(params)
    sol, valeurs_params = methode_avec_continuation(params_init, n_runs, n_steps, N, tau, rho, epsilon, tol, delta_s=0.05)
    if len(sol) > 0:
        # for i in range(len(sol)) : 
            # print(sol[i], valeurs_params[i])
            ## plot.plot_solution(X_init, sol[i])
        plot.plot_bifurcation_diagram(sol, valeurs_params)
    else :
        print("pas de nouvelle solution par continuation")
if __name__ == "__main__":
    main()