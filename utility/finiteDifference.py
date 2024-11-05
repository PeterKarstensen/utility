from typing import Tuple, List

import numpy as np

from utility.utility.geometry import subtractState

def JacobianFD(f: callable, f_eval: np.ndarray, x: np.ndarray, u: np.ndarray,
               rad_sel: np.ndarray, *args: List) -> Tuple[np.ndarray]:
    """ Determines the Jacobians given a function [f] with respect to both [x] and [u]. Examples:
    
            x_dot = f(x, u)
            
            y = h(x, u)
            
        Results in i.e.
        
            x_dot = A * x + B * u
            
            y = H * x + D * u
    
    Args:
        f (callable): The callable function 
        f_eval (np.ndarray): The function evaluated at [x], and [u]
        x (np.ndarray): The state information
        u (np.ndarray): The input
        rad_sel: The elements with unit radian (used to wrap the values between -np.pi to np.pi)

    Returns:
        Tuple[np.ndarray, np.ndarray]: The two Jacobians 
    """
    # Prepare smallest step, determine sizes and initialize Jacobians
    pert = np.sqrt(np.finfo(np.float64).eps)
    n, nx, _ = x.shape
    _, nu, _ = u.shape
    _, nf, _ = f_eval.shape
    A = np.zeros((n, nf, nx))
    B = np.zeros((n, nf, nu))
    # Determine entries of A
    for i in range(nx):
        temp = np.ones((n, 2))
        temp[:,1] = np.abs(x[:,i,0])
        h = (pert*np.max(temp, axis=1))[:,None]
        xh = np.copy(x)
        xh[:,i] = xh[:,i] + h
        h = xh[:,i] - x[:,i]
        f_h_x = f(xh, u, *args)
        f_diff = subtractState(f_h_x, f_eval, rad_sel)
        A[:, :, i] = np.squeeze(f_diff/h[:,None], axis=2)
    # Determine entries of B  
    for j in range(nu):
        temp = np.ones((n, 2))
        temp[:,1] = np.abs(u[:,j,0])
        h = (pert*np.max(temp, axis=1))[:,None]
        uh = np.copy(u)
        uh[:,j] = uh[:,j] + h
        h = uh[:,j] - u[:,j]
        f_h_u = f(x, uh, *args)
        f_diff = subtractState(f_h_u, f_eval, rad_sel)
        B[:, :, j] = np.squeeze(f_diff/h[:,None], axis=2)
    # Return values
    return A, B


        