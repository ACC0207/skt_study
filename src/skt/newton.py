import numpy as np

def norme_l1_nu(u, nu=1) :  
    N = len(u) - 1
    weights = [1]  + [2*(nu **(j+1))for j in range(N)]
    norme = 0 
    for i in range(N+1):
        norme += np.abs(u[i]) * weights[i]
    return norme 

def newton(H_DH, X, epsilon, max_iter=50) : 
    """Newton sur H (H_DH renvoie H(X) et DH(X)).
    renvoie la solution, ou None si Newton ne converge pas en max_iter itérations"""
    HX, DH_X = H_DH(X)
    res = norme_l1_nu(HX)
    it = 0
    while res > epsilon and it < max_iter : 
        HX, DH_X = H_DH(X)        

        delta = np.linalg.solve(DH_X, -HX)
        X += delta
        res = norme_l1_nu(HX)
        it += 1

    if res > epsilon or not np.all(np.isfinite(X)) :
        return None
    return X

