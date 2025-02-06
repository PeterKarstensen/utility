import numpy as np
from scipy.linalg import expm

def cont2discreteM(A: np.ndarray, B: np.ndarray, dt):
    # Build an exponential matrix
    n, nx, nu = B.shape
    em_upper = np.concatenate((A, B), axis=2)
    # Need to stack zeros under the A and B matrices
    em_lower = np.concatenate((np.zeros((n,nu,nx)), np.zeros((n, nu, nu))), axis=2)
    em = np.concatenate((em_upper, em_lower), axis=1)
    ms = expm(dt * em)
    # Dispose of the lower rows
    ms = ms[:,:A.shape[1], :]
    F = ms[:,:, 0:A.shape[2]]
    G = ms[:,:, A.shape[2]:]
    return F, G