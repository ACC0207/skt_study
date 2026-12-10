import numpy as np
from skt import newton
from skt import parameters
from skt import utils
from skt import approx_solution
from skt import plot
from skt import parcours_branches
import os

params = parameters.SKTParameters()
a_1 = params.a1
b_1 = params.b1
c_1 = params.c1
a_2 = params.a2 
b_2 = params.b2
c_2 = params.c2
d_2 = params.d2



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

def find_v0(D_H_d2, v_prev= None, direction=+1):
    # ajout de direction pour choisir dans quel sens on parcourt (d2 croissants ou décroissants)
    U, sigma, V= np.linalg.svd(D_H_d2)
    v0_1=V[-1]
    if v_prev is None:
        return v0_1 if (v0_1[-1] * direction > 0) else -v0_1 #démarrage pour les d2 croissants mais on peut changer
    if np.dot(v_prev, v0_1) < 0:  
        return -v0_1
    return v0_1

    


def find_next_x1_d2(u, d2, v_prev, eps, direction=+1, delta_s=0.001, d2_min=1e-5):
    # On ajoute la direction pour forcer à parcourir vers d2 tend vers 0
    if d2 <= d2_min and direction < 0:
        return None, None, None, None, None
    w=np.append(u,d2)
    d_H= D_H_d2_dynamique(u,d2)[1]
    v0=find_v0(d_H, v_prev, direction)
    w_pred= w+delta_s*v0

    if w_pred[-1] <= d2_min:
        return None, None, None, None, None

    def H_DH_continuation(w):
        u=w[:-1]
        d2_curr=w[-1]
        H, d_H= D_H_d2_dynamique(u,d2_curr)
        g= np.dot(w-w_pred, v0)
        Dg = v0[None, :]
        DH=np.vstack((Dg, d_H))
        H_d2 = np.concatenate(([g], H))
        return H_d2, DH

    w1=newton.newton(H_DH_continuation, w_pred, eps, newton.norme_l1_nu_d2_variable)
    if w1 is None or w1[-1] <= d2_min: 
        print("Pas de convergence Newton avec la méthode de continuation")
        return None, None, None, None, None
    X1, d2_1 = w1[:-1], w1[-1]
    r_n, signe, sigma_min = branch_out(X1, d2_1, u, d2, v0)
    return X1, d2_1, v0, signe, sigma_min


def H_DH_extended(w, w_pred, v0) : 
    H,DH = D_H_d2_dynamique(w[:-1], w[-1])
    g = v0 @ (w - w_pred)
    dg = v0[None, :]
    return np.concatenate(([g], H)), np.vstack((dg, DH))


def branch_out(X, d2, X_pred, params_pred, v0):
    """On est à un croisement ssi le déterminant de la différentielle étendue est nul. 
    En pratique on renvoie une direction correspondant à l'avant dernière valeur propre (quasi nulle) de la différentielle non étenude. 
    """
    _, DH_extended = H_DH_extended(np.append(X, d2), np.append(X_pred, params_pred), v0)
    DH = DH_extended[1:, :]
    
    signe, _ = np.linalg.slogdet(DH_extended)
    _, sigma, V = np.linalg.svd(DH) 
    sigma_n = sigma[-1]
    r_n = V[-2]
    return r_n, signe, sigma_n

def is_above_threshold(u, threshold=-0.15, n_pts=400):
    x = np.linspace(0.0, 1.0, n_pts)
    return bool(np.all(utils.eval_cos_series(u[:-1], x) > threshold))

def continuer_demi_branche(X_start, d2_start, direction, n_steps, epsilon, delta_s=0.015, bifurcations=None):
    """bifurcations : liste à laquelle on ajoute les points de bifurcation (X_bif, d2_bif) trouvés"""
    sol_branche, d2_branche = [], []
    X, d2 = X_start, d2_start
    v_prev = None
    signe_det_prev = None
    raison = f"Nombre max de pas ({n_steps})"
    for step in range(n_steps):
        try:
            with np.errstate(all="ignore"):
                X_next, d2_next, v_prev, signe_det, sigma_min = find_next_x1_d2(
                    X, d2, v_prev, epsilon, direction=direction, delta_s=delta_s
                )
                if X_next is None:
                    raison = f"Échec Newton ou asymptote d2->0 atteinte (d2={d2:.4f})"
                    break
                if not np.all(np.isfinite(X_next)):
                    raison = (f"Divergence numérique au pas {step} (d2 ="f" {d2_next:.4f})")
                    break

                if not approx_solution.is_positive(X_next):
                    raison = f"Solution non positive v[0]<0 (d2={d2_next:.4f})"
                    break
                if d2_next > a_2/np.pi**2:
                    raison = f"d2 atteint sa borne sup "
                    break 
                if signe_det_prev is not None and signe_det_prev != signe_det:
                    print(f"[BIFURCATION] Pas {step} | d2 = {d2_next:.5f} | Changement"f" det | sigma_min = {sigma_min:.2e}")
                    f = lambda w: np.linalg.slogdet(H_DH_extended(w, np.append(X_next, d2_next), v_prev)[1])[0]  ## fonction de dichotomie : signe du det de la diff étendue (v_prev = direction du pas)
                    bifurcation_point= parcours_branches.locate_bifurcation(f, np.append(X, d2), np.append(X_next, d2_next), eps=1e-6, n_iter=50)
                    X_bif, d2_bif = bifurcation_point[:-1], bifurcation_point[-1]
                    if bifurcations is not None:
                        bifurcations.append((X_bif, d2_bif))
                    ## changement de branche : un pas depuis X_bif dans la direction r_n (V[-2] de la SVD en X_bif)
                    w_new = parcours_branches.switch_branch(None, bifurcation_point, delta_s, epsilon)
                    if w_new is not None and w_new[-1] > 0:
                        v_prev = (w_new - bifurcation_point) / np.linalg.norm(w_new - bifurcation_point)  ## la direction devient r_n
                        X_next, d2_next, signe_det = w_new[:-1], w_new[-1], None  ## None : on ne compare pas le signe au pas suivant
                        print(f"[CHANGEMENT DE BRANCHE] Nouvelle branche : d2 = {d2_next:.5f}")
                X, d2, signe_det_prev = X_next, d2_next, signe_det

                sol_branche.append(X)
                d2_branche.append(d2)   
        except np.linalg.LinAlgError:
            raison = f"Singularité Jacobienne (d2={d2:.4f})"
            break
    return sol_branche, d2_branche, raison


def methode_avec_continuation(n_runs, n_steps, N, tau, rho, epsilon, tol, delta_s, exploration_data=False):
    if exploration_data : 
        path ="data/solutions_exploration.json"
    else: 
        path ="data/solutions.json"
    
    if not os.path.exists(path):
        runs_conv=approx_solution.multi_start(n_runs,N,tau, rho,epsilon, tol, path=path) ## enregistre ses solutions dans data/solutions.json
        if len(runs_conv)==0:
            print("Aucune solution intiale non constante")
            return [], []
    
    sol_stock, params_stock = utils.load_solutions(path)
    if any(len(X) - 1 != N for X in sol_stock): ## toutes les solutions doivent avoir N modes
        sol_stock, params_stock = approx_solution.upgrade_to_N(N, path=path)
    tableau_sol_d2=[]
    bifurcations = [] ## points de bifurcation (X_bif, d2_bif) de toutes les branches
    n=len(sol_stock)
    for i in range(n):
        X_init, d2_init = sol_stock[i], params_stock[i][-1]
        print(f"\n>>> [Branche {i+1}/{n}] Démarrage continuation | d2_init ="f" {d2_init:.4f}, tau = {X_init[-1]:.4f}")

        sol_back, d2_back, raison_back = continuer_demi_branche(X_init, d2_init, direction=-1, n_steps=n_steps, epsilon=epsilon, delta_s=delta_s, bifurcations=bifurcations)
        print(f"Fin d2 décroissants : {len(sol_back)} pts | Arrêt :"f" {raison_back}")

        sol_fwd, d2_fwd, raison_fwd = continuer_demi_branche(X_init, d2_init, direction=+1, n_steps=n_steps, epsilon=epsilon, delta_s=delta_s, bifurcations=bifurcations)
        print(f"Fin d2 croissants : {len(sol_fwd)} pts | Arrêt :"f" {raison_fwd}")

        sol_globale = sol_back[::-1] + [X_init] + sol_fwd
        d2_globale = d2_back[::-1] + [d2_init] + d2_fwd
        tableau_sol_d2.append((sol_globale, d2_globale))
        print(f"<<< [Branche {i+1}/{n}] Nbr de points : {len(sol_globale)} points sur d2"f" in [{min(d2_globale):.4f}, {max(d2_globale):.4f}]")
    return tableau_sol_d2, bifurcations


def main() : 
    epsilon = 1e-10
    approx_solution.comparaison_A_B_C()
    N = 80
    tol= 0.001 ## tolérance pour savoir si u est constante ou pas
    tau = 0.24
    rho = 1.3

    
    n_runs=100
    n_steps=1000
    delta_s=0.0015

    exploration_data = False

    tableau_sol_d2, bifurcations = methode_avec_continuation(n_runs, n_steps, N, tau, rho, epsilon, tol, delta_s, exploration_data=exploration_data)
    sol_branchs = [sol for sol, _ in tableau_sol_d2]
    d2_branchs = [d2 for _, d2 in tableau_sol_d2]
    plot.plot_bifurcation_diagram(sol_branchs, d2_branchs, bifurcations)
    #if len(bifurcations) > 0:
        #plot.viz_solutions([X for X, _ in bifurcations], [d2 for _, d2 in bifurcations], n_max=len(bifurcations))
    plot.plot_complete_bifurcation_analysis(tableau_sol_d2, params)
    plot.plot_monotone_branch_validation(tableau_sol_d2, params)
    

if __name__ == "__main__":
    main()
    