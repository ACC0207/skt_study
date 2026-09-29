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

def inverse(v):
    N = len(v)
    M = mul_operator(v)
    one = np.zeros(N) ; one[0]=1
    w = np.linalg.solve(M,one)
    return w


def convol(u,v) : 
    """On renvoie les coefficients de Fourier de uv obtenu par produit de convolution
    """
    return np.matmul(mul_operator(u), v)

