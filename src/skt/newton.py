import numpy as np

def norme_l1_nu_d2_fixe(u, nu=1) :  
    N = len(u) - 1
    weights = [1]  + [2*(nu **(j+1))for j in range(N-1)]+[1]
    norme = 0 
    for i in range(N+1):
        norme += np.abs(u[i]) * weights[i]
    return norme 

def norme_l1_nu_d2_variable(u, nu=1) :  
    # u contient les vk, tau et d2
    N = len(u) - 2
    weights = [1, 1]  + [2*(nu **(j+1))for j in range(N-1)]+[1]
    norme = 0 
    for i in range(N+2):
        norme += np.abs(u[i]) * weights[i]
    return norme 

def newton(H_DH, X, epsilon, norm, max_iter=50) : 
    """Newton sur H (H_DH renvoie H(X) et DH(X)).
    renvoie la solution, ou None si Newton ne converge pas en max_iter itérations"""
    it = 0
    while it < max_iter : 
        HX, DH_X = H_DH(X)        
        res = norm(HX)
        if res<=epsilon:
            return X
        if not (np.all(np.isfinite(HX)) and np.all(np.isfinite(DH_X))):  ## ajout pour robustesse numérique 
            return None

        try:
            delta = np.linalg.solve(DH_X, -HX)
        except np.linalg.LinAlgError:
            return None
        X = X+delta
        
        it += 1

    HX, _ = H_DH(X)
    res = norm(HX)
    if res > epsilon or not np.all(np.isfinite(X)) :
        return None
    return X


