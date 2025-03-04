from typing import List, Tuple, Union
import numpy as np
import numpy.typing as npt

from utility.utility.Structs import GaussianParam, GOSPACost
from utility.utility.auctionAlgorithm import auctionAlgorithm
from utility.utility.density import GaussianDensity




def GOSPA(x_mat: np.ndarray[np.dtype(GaussianParam), np.dtype(GaussianParam)], y_mat: np.ndarray[GaussianParam, GaussianParam], rad_sel: np.ndarray, p: Union[int, str], c: float, alpha: int) \
        -> Tuple[float, List[np.ndarray[bool, bool]], GOSPACost]:
    """
        AUTHOR: Abu Sajana Rahmathullah
        DATE OF CREATION: 7 August, 2017
        
        [d_gospa, x_to_y_assignment] = GOSPA(x_mat, y_mat, p, c, alpha)
        computes the generalized optimal sub-pattern assignment metric (GOSPA)
        metric between the two finite sets, x_mat and y_mat for the given
        parameters c, p and alpha. Note that this implementation is based on
        auction algortihm, implementation of which is also available in this
        repository. For details about the metric, check
        https://arxiv.org/abs/1601.05585. Also visit https://youtu.be/M79GTTytvCM
        for a 15-min presentation about the metric.
    """
            
    _, nx = x_mat.shape
    ny = y_mat.size
    
    cost_mat = np.zeros((nx, ny))
    
    m_dist = False
    
    un_ass_ind = -1
    
    if type(p) == str:
        if p == "m":
            p = 2
            m_dist = True
    
    for ix in range(nx):
        for iy in range(ny):
            if not m_dist:
                cost_mat[ix, iy] = np.minimum(np.linalg.norm(x_mat[:,ix] - y_mat[iy].x[0,:,0]), c)
            else:
                val, _, _ = GaussianDensity.mahalanobisDistance(y_mat[iy], x_mat[:,ix,None], rad_sel)
                cost_mat[ix, iy] = np.minimum(np.sqrt(val), c)
    
    decomposed_cost = GOSPACost()
    
    x_to_y_assignment = list()
    opt_cost = 0
    
    dummy_cost = np.power(c, p) / alpha
    
    if nx == 0:
        opt_cost = -ny * dummy_cost
        decomposed_cost.false = opt_cost
    else:
        if ny == 0:
            opt_cost = -nx*dummy_cost
            if (alpha == 2):
                decomposed_cost.missed = opt_cost
        else:
            cost_mat = -np.power(cost_mat, p)
            x_to_y_assignment, y_to_x_assignment, _ = auctionAlgorithm(cost_mat, 50*nx*ny, un_ass_ind)
            for ind in range(nx):
                if x_to_y_assignment[ind] != un_ass_ind:
                    opt_cost += cost_mat[ind, x_to_y_assignment[ind]]
                    if alpha == 2:
                        decomposed_cost.localisation += cost_mat[ind, x_to_y_assignment[ind]] \
                            * float(cost_mat[ind, x_to_y_assignment[ind]] > -np.power(c, p))
                        decomposed_cost.missed -= dummy_cost \
                            * float(cost_mat[ind, x_to_y_assignment[ind]] == -np.power(c, p))
                        decomposed_cost.false -= dummy_cost \
                            * float(cost_mat[ind, x_to_y_assignment[ind]] == -np.power(c, p))
                else:
                    opt_cost -= dummy_cost
                    if alpha == 2:
                        decomposed_cost.missed -= dummy_cost
            opt_cost -= np.sum(y_to_x_assignment == un_ass_ind) * dummy_cost
            if alpha == 2:
                decomposed_cost.false -= np.sum(y_to_x_assignment == un_ass_ind) * dummy_cost
    
    
    d_gospa                      = np.power(-opt_cost, 1/p)
    decomposed_cost.localisation = (-decomposed_cost.localisation)
    decomposed_cost.missed       = (-decomposed_cost.missed)
    decomposed_cost.false        = (-decomposed_cost.false)
    
    
    return d_gospa, x_to_y_assignment, decomposed_cost