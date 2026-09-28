
"""On doit disposer d'une solution approchée du système limite. 
Pour cela on implémnete l'algorithme de Newton-Kantorovitch sur F pour obtenir une solution approchée tronquée à ses N premiers coeffs de Fourier.
Cette solution u est une liste de coefficients correspondant aux N premiers coefficients
dans sa série de Fourier, on travaille dans l'espace l1"""

import numpy as np

def toeplitz(u) : 
    N = len(u)
    A = np.zeros((N,N))
    for i in range(N) : 
        for j in range(N) : 
            k = int(np.abs(i-j))
            A[i][j] = u[k]
    return A

def hankel(u) : 
    N = len(u)
    A = np.zeros((N,N))
    for i in range(N):
        for j in range(N):
            if i + j < len(u):
                A[i][j] = u[i+j]
    return A 


def mul_operator(u):
    """la matrice associée à l'opérateur de multiplication par u"""
    T = toeplitz(u)
    H = hankel(u)
    H[:, 0] = 0
    return T + H


def convol(u,v) : 
    """On renvoie les coefficients de Fourier de uv obtenu par produit de convolution
    """
    return np.matmul(mul_operator(u), v)


def F_DF(u, tau, a_2, b_2, c_2, d_2) : 
    """renvoie la fonctionelle de l'équa diff et sa différentielle en u, 
    étant donné que la convolution de u et u créée des coeffs non nuls pour i >2N, il est nécessaire de faire du padding pour éviter des erreurs de taille
    """
    N = len(u)
    identity = np.eye(N)
    e0 = np.zeros(N) ; e0[0] = 1

    lap = np.diag([-n**2 for n in range(N)])
    lap_u = np.matmul(lap, u)
    
    uu = convol(u, u)
    Mu = mul_operator(u)

    F = lap_u + (a_2 / d_2)*u - (c_2/d_2)*uu - (b_2/d_2)*tau*e0 # vecteur F(u)
    DF_u_tau = lap + (a_2 / d_2)*identity - 2*(c_2/d_2)*Mu # opérateur DF(u) 

    return F, DF_u_tau


def newton_basique(f, df, x0, epsilon) : 
    """xn+1  = xn - f(xn)/'f(xn)"""
    x = x0 
    while np.abs(f(x)) > epsilon : 
        x = x - f(x) / (df(x))
    return x 


def norme_l1_nu(u, nu=1) :  
    N = len(u) - 1
    weights = [1]  + [2*(nu **j) for j in range(N)]
    norme = 0 
    for i in range(N):
        norme += np.abs(u[i]) * weights[i]
    return norme 

def newton_cos_series(u, tau, a_2, b_2, c_2, d_2, epsilon) : 
    Fu, DF_u = F_DF(u, tau, a_2, b_2, c_2, d_2)

    while norme_l1_nu(Fu) > epsilon : 
        inv_DF_u = np.linalg.inv(DF_u)
        u = u -  np.matmul(inv_DF_u, Fu)
        tau = 
        Fu, DF_u = F_DF(u, tau, a_2, b_2, c_2, d_2)
    return u 

def main() : 
    epsilon = 1e-3
    tau = 0.2
    N = 10
    u = np.array([0.1, 0.5, 0.5])
    a_2 = 1.
    b_2 = 1.
    c_2 = 1.
    d_2 = 0.05 #il faut d_2 < 1 / pi^2

    ## Calcul d'une solution approchée 
    u = newton_cos_series(u, tau, a_2, b_2, c_2, d_2, epsilon)
    print(u)

if __name__ == "__main__":
    main()

def proof_ApproxInverse(u, tau, a_2, b_2, c_2, d_2, nu, rstar): 
    N=len(u) - 1
    ## poids pour le calcul des normes dans les l1 pondérés
    weights = [1]  + [2*(nu **j) for j in range(N)] 

    F, DF = F_DF(u, tau, a_2, b_2, c_2, d_2)
    y = 1
    z1 = 1
    z2 = 1

    return 1
