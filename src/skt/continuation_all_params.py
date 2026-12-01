import os
import numpy as np
from skt import newton
from skt import parameters
from skt import utils
from skt import approx_solution
from skt import plot
from skt import parcours_branches
 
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


def branch_out(X, params, X_pred, params_pred, contraintes):
    """On est à un croisement ssi le déterminant de la différentielle étendue est nul. 
    En pratique on renvoie une direction correspondant à l'avant dernière valeur propre (quasi nulle) de la différentielle non étenude. 
    """
    _, DH = H_DH_params_dynamique(X, params)
    ## même matrice de contraintes aux deux points, sinon le signe du déterminant dépend de la base choisie par la SVD
    _, DH_extended = H_DH_extended(np.append(X, params), np.append(X_pred, params_pred), contraintes)
    _, DH_extended_prev = H_DH_extended(np.append(X_pred, params_pred), np.append(X_pred, params_pred), contraintes)
    
    sign, logdet = np.linalg.slogdet(DH_extended)
    sign_prev, logdet_prev = np.linalg.slogdet(DH_extended_prev)
    X_bif, params_bif = X, params
    if sign != sign_prev :
        f = lambda w: np.linalg.slogdet(H_DH_extended(w, np.append(X_pred, params_pred), contraintes)[1])[0] ## fonction de dichotomie est le log du det de la diff étendude au nv point.
        bifurcation = parcours_branches.locate_bifurcation(f, np.append(X_pred, params_pred), np.append(X, params), eps=1e-6, n_iter=50)
        X_bif, params_bif = bifurcation[:-7], bifurcation[-7:]
        _, DH_bif = H_DH_params_dynamique(X_bif, params_bif)
        _, sigma, V = np.linalg.svd(DH_bif)
        sigma_n = sigma[-1]
        r_n = V[-8]
    else:
        _, sigma, V = np.linalg.svd(DH) 
        sigma_n = sigma[-1]
        r_n = V[-8]
    
    return r_n, sign_prev, logdet_prev, sign,logdet, sigma_n, X_bif, params_bif

def find_tangent_plane_vectors(DH, v_prev= None):
    """ v1, .. , vd sont des vecteurs dans l'espace tangent à la différentielle en x, tau
    """
    _, _, V= np.linalg.svd(DH)
    v7 = np.array(V[len(V)-7:])
    return v7

def kernel_direction(delta_s):
    """Retourne un vecteur de dim 7 qui donne l'amplitude des directions selon chaque vecteur du noyau de la diff étendue
    """
    amplitudes_des_variations = np.zeros(7) ## c'est ici qu'on choisit dans quelle direction des paramètres on veut aller
    amplitudes_des_variations[6] = delta_s
    return amplitudes_des_variations

def find_next_X_params(X, params, direction_prev, eps, delta_s=0.005, r_impose=None, sens=1):
    """Un pas de continuation. 
    direction_prev : direction du pas précédent (None au premier pas)
    r_impose : direction imposée pour partir sur une nouvelle branche (r_n de branch_out)
    Renvoie X1, params1, la direction du pas et (r_n, det_prev, det, sigma_n)"""
    _, DH = H_DH_params_dynamique(X, params)
    v7 = find_tangent_plane_vectors(DH)
    w = np.append(X, params)

    if r_impose is not None : ## branchement : on suit r_n à la place du dernier vecteur du noyau
        t = r_impose
        contraintes = np.vstack((v7[:-1], t))
    else :
        if direction_prev is None : 
            t = sens * kernel_direction(1.0) @ v7 ## sens = +1 ou -1 : on part dans un sens ou dans l'autre
        else : 
            t = v7.T @ (v7 @ direction_prev) ## on prolonge la direction du pas précédent 
        t /= np.linalg.norm(t)
        contraintes = v7

    w_pred = w + delta_s * t

    def H_DH_continuation(current_w):
        return H_DH_extended(current_w, w_pred, contraintes)

    w1 = newton.newton(H_DH_continuation, w_pred.copy(), eps, norm = newton.norme_l1_nu_d2_variable)
    if w1 is None : 
        print("Pas de convergence Newton avec la méthode de continuation")
        return None, None, None, None
    X1, params1 = w1[:-7], w1[-7:]
    direction = (w1 - w) / np.linalg.norm(w1 - w)
    return X1, params1, direction, branch_out(X1, params1, X, params, contraintes)


def methode_avec_continuation(X_init, params_init, n_steps, epsilon, tol, delta_s, r_impose=None, profondeur=0, profondeur_max=1, sens=1, d2_max=0.2):
    """Suit la branche partant de la solution X_init, calculée pour les paramètres params_init.
    Quand le déterminant de la différentielle étendue change de signe, on relance une continuation dans les directions r_n et -r_n (jusqu'à profondeur_max niveaux de branchement).
    Renvoie sol, valeurs_params et la liste des branches filles (sol, valeurs_params)"""
    X, params = X_init, params_init
    direction_prev = None
    branchement_possible = r_impose is None ## une branche fille part d'un point de croisement
    sol, valeurs_params, branches_filles = [], [], []
    for _ in range(n_steps):
        try:
            with np.errstate(all="ignore"):
                X1, params1, direction_prev, infos_branch = find_next_X_params(X, params, direction_prev, epsilon, delta_s, r_impose, sens)
        except np.linalg.LinAlgError:
            break
        r_impose = None ## r_n ne sert qu'au premier pas
        if X1 is None or not np.all(np.isfinite(X1)) or not approx_solution.is_positive(X1) or not 0 < params1[6] <= d2_max: ## or approx_solution.is_u_constant(X1, tol):
            break
        sol.append(X1)
        X, params = X1, params1
        valeurs_params.append(params1)

        r, sign_prev, logdet_prev, sign, logdet, sigma, X_bif, params_bif = infos_branch
        if sign == sign_prev : ## pas de changement de signe du déterminant de la différentielle étendue
            branchement_possible = True
        elif branchement_possible and profondeur < profondeur_max :
            print(f"Nouvelle branche potentielle : det passe de {sign_prev*np.exp(logdet_prev)} à {sign*np.exp(logdet)}")
            branchement_possible = False ## pas de second branchement au pas suivant
            for signe in (1, -1):
                sol_f, params_f, filles = methode_avec_continuation(X_bif, params_bif, n_steps, epsilon, tol, delta_s, signe * r, profondeur + 1, profondeur_max, d2_max=d2_max)
                if len(sol_f) > 0 :
                    branches_filles.append((sol_f, params_f))
                branches_filles += filles
    return sol, valeurs_params, branches_filles

def main() : 
    epsilon = 1e-10
    approx_solution.comparaison_A_B_C()
    n_sol_départ = 10
    N = 100
    tol= 0.02 ## tolérance pour savoir si u est constante ou pas
    tau = 0.24
    rho = 1.3
    n_runs=200
    n_steps=50
    delta_s=0.01
    
    if not os.path.exists("data/solutions.json"):
        runs_conv=approx_solution.multi_start(n_runs,N,tau, rho,epsilon, tol) ## enregistre ses solutions dans data/solutions.json
        if len(runs_conv)==0:
            print("Aucune solution intiale non constante")
            return

    sol_stock, params_stock = utils.load_solutions()
    sol_branchs, params_branchs = [], []   

    n = min(n_sol_départ, len(sol_stock))
    indices = np.random.default_rng().choice(len(sol_stock), size=n, replace=False)
    
    sol = [sol_stock[i] for i in indices]
    params = [params_stock[i] for i in indices]

    print(f"Lancement de la continuation à partir de {len(sol)} solutions")
    for X_init, params_init in zip(sol, params): ## une branche par solution stockée
        print(f"Exploration d'une nouvelle branche")
        ## on part dans les deux sens, puis on recolle les deux moitiés de la branche
        sol_moins, params_moins, filles_moins = methode_avec_continuation(X_init, params_init, n_steps, epsilon, tol, delta_s, sens=-1)
        sol_plus, params_plus, filles_plus = methode_avec_continuation(X_init, params_init, n_steps, epsilon, tol, delta_s, sens=1)
        sol = sol_moins[::-1] + [X_init] + sol_plus
        valeurs_params = params_moins[::-1] + [params_init] + params_plus
        branches_filles = filles_moins + filles_plus

        if len(sol) > 1 :
            sol_branchs.append(sol)
            params_branchs.append(valeurs_params)
        for sol_f, params_f in branches_filles :
            sol_branchs.append(sol_f)
            params_branchs.append(params_f)
    
    if len(sol_branchs) > 0:
        plot.plot_bifurcation_diagram(sol_branchs, params_branchs)
    for sol, params in zip(sol_branchs, params_branchs):
        plot.variation_des_paramètres(sol, params)
    if len(sol_branchs) == 0:
        print("pas de nouvelle solution par continuation")

if __name__ == "__main__":
    main()

