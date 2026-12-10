
"""On doit disposer d'une solution approchée du système limite. 
Pour cela on implémnete l'algorithme de Newton-Kantorovitch sur F pour obtenir une solution approchée tronquée à ses N premiers coeffs de Fourier.
Cette solution u est une liste de coefficients correspondant aux N premiers coefficients
dans sa série de Fourier, on travaille dans l'espace l1"""

import numpy as np
import random 
from skt.parameters import SKTParameters
from skt import plot, utils, newton


params = SKTParameters()
a_1 = params.a1
b_1 = params.b1
c_1 = params.c1
a_2 = params.a2 
b_2 = params.b2
c_2 = params.c2
d_2 = params.d2


def H_DH(X) : 
    """renvoie la fonctionelle de l'équa diff et sa différentielle en u, 
    étant donné que la convolution de u et u créée des coeffs non nuls pour i >2N, il est nécessaire de faire du padding pour éviter des erreurs de taille
    """

    N = len(X) - 1
    v, tau = X[:-1], X[-1]

    identity = np.eye(N)
    e0 = np.zeros(N) ; e0[0] = 1

    lap = np.diag([-(n*np.pi)**2 for n in range(N)])

    lap_v = np.matmul(lap, v)
    
    vv = utils.convol(v, v)
    Mv = utils.mul_operator(v)
    FX = d_2 * lap_v + a_2 * v - c_2*vv - b_2*tau*e0 # vecteur F(X)
    w = utils.inverse(v) 
    ww = utils.convol(w,w)
    www = utils.convol(ww,w) 
    GX = a_1 * w[0] - b_1*tau*ww[0] - c_1
    H = np.concatenate((FX, np.array([GX])))

    DF_v = d_2 * lap + a_2*identity - 2*c_2*Mv # opérateur DF(u) 
    DF_tau = (-b_2* e0)[:, None]
    DF = np.hstack((DF_v, DF_tau))

    psi = -a_1 * ww + 2 * b_1 * tau * www
    DG_v = (2.0 * psi)[None, :]
    DG_v[0, 0] = psi[0]
    DG_tau = np.array([[-b_1*ww[0]]])
    DG = np.hstack((DG_v, DG_tau))
    
    DH = np.vstack((DF,DG))

    return H, DH

def initialize(N, tau, rho):
    coefs = np.zeros(N+1)
    coefs[0] = random.uniform(1,3)
    
    for i in range(1,N): 
        valeur = random.uniform(-1,1)
        valeur /= rho **i
        coefs[i] = valeur 
    coefs[-1] = tau 
    while not is_positive(coefs[:]) : 
        coefs[0] += 0.5
    return coefs


def multi_start(n_runs, N, tau, rho, epsilon, tol, afficher=True, path="data/solutions.json"):
    """Lance Newton depuis n_runs initialisations aléatoires, affiche la fréquence de convergence
    puis trace toutes les runs sur une seule figure"""
    runs_conv = []
    for _ in range(n_runs):
        X = initialize(N, tau, rho)
        X_init = X.copy()
        try:
            with np.errstate(all="ignore"):
                u = newton.newton(H_DH, X, epsilon, newton.norme_l1_nu_d2_fixe)
        except np.linalg.LinAlgError:
            u = None
        if (u is not None and np.all(np.isfinite(u)) and is_positive(u)):# and not is_u_constant(u, tol)): ## ajout optionnel si on veut des solutions non constantes
            runs_conv.append((X_init, u))
    n_conv = len(runs_conv)
    if n_conv > 0:
        p = utils.params_to_array(params)
        utils.save_solutions([u for _, u in runs_conv], [p] * n_conv, path=path)
    print(f"Convergence : {n_conv}/{n_runs} ({100 * n_conv / n_runs:.1f} %)")
    if n_conv==0: return runs_conv
    if afficher:
        plot.plot_runs(runs_conv)
    return runs_conv


def is_positive(u, n_pts=500):
    """Test de positivité de la série tronquée sur 0,1
    """
    x = np.linspace(0.0, 1.0, n_pts)
    return bool(np.all(utils.eval_cos_series(u[:-1], x) > 0))

def A_B_C():
    """Calcul les grandeurs A=a_1/a_2, B=b_1/b_2 et C=c_1/c_2
    """
    return a_1/a_2, b_1/b_2, c_1/c_2

def comparaison_A_B_C():
    """ Compare les grandeurs A, B et C"""
    A,B,C=A_B_C()
    if (A==B or A==C or B==C): print("Attention A=B ou A=C ou B=C")
    if B<C: print("Cas B<C")
    else: print("Cas B>C)")
    if A<=B : print("Cas A<=B)")
    elif B<A<(B+C)/2: print ("Cas B<A<((B+C)/2)")
    else : print ("Cas A>=(B+C)/2")

def is_u_constant(u, tol):
    """ Permet de savoir si u est une solution constante """
    N=len(u)-1
    for i in range(1,N):
        if abs(u[i]) >tol : return False
    return True

def upgrade_to_N(N_target, epsilon=1e-12, path="data/solutions.json"):
    """Étends les solutions trouvées en des fonctions de N_target harmoniques"""
    from skt.continuation_all_params import H_DH_params_dynamique
    sol_old, params_old = utils.load_solutions(path)
    sol_new, params_new = [], []
    for X, p in zip(sol_old, params_old):
        X_pad = np.append(np.pad(X[:-1], (0, N_target - len(X[:-1]))), X[-1])
        def H_DH_p(X, p=p): ## H et DH avec les paramètres de la solution (et pas ceux de parameters.py)
            H, DH = H_DH_params_dynamique(X, p)
            return H, DH[:, :len(X)]
        X_conv = newton.newton(H_DH_p, X_pad, epsilon, newton.norme_l1_nu_d2_fixe)
        if X_conv is not None and np.all(np.isfinite(X_conv)):
            sol_new.append(X_conv)
            params_new.append(p)
    utils.clear_solutions(path)
    utils.save_solutions(sol_new, params_new, path=path)
    return sol_new, params_new

def main() : 
    epsilon = 1e-10
    comparaison_A_B_C()
    N = 50
    tol= 0.02 ## tolérance pour savoir si u est constante ou pas
    tau = 0.24
    rho = 1.5
    n_runs=100
    X = initialize(N,tau,rho)
    X_init = X.copy()  # newton modifie X en place

    ## Calcul d'une solution approchée 
    runs_conv = multi_start(n_runs, N, tau, rho, epsilon, tol)
    

if __name__ == "__main__":
    main()