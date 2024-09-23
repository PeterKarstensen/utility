from typing import Tuple
import numpy as np


def auctionAlgorithm(cost_mat: np.ndarray[float, float], max_iter: int, un_ass_ind: int= -1) \
        -> Tuple[np.ndarray[int, int], np.ndarray[int, int], float]:
    """
        AUTHOR: Abu Sajana Rahmathullah
        DATE OF CREATION: 7 August, 2017
        
        person_to_obj, obj_to_person, opt_cost = auctionAlgortihm(cost_mat, epsil, max_iter)
        returns the results of auction algorithm in assigning 'm' unique persons
        to the 'n' objects, such that the overall cost is maximised.
        
        REFERENCE: Section 6.5.1 in 'Design and Analysis of Modern Tracking
                   Systems' by Blackman and Popoli, 1999 edition
    """
    m_person, n_obj = cost_mat.shape
    
    if m_person == 1:
        opt_cost = np.max(cost_mat)
        person_to_obj = np.array([np.argmax(cost_mat)], dtype=int)
        obj_to_person = un_ass_ind * np.ones(n_obj, dtype=int)
        obj_to_person[person_to_obj] = 0
        return person_to_obj, obj_to_person, opt_cost
    if n_obj == 1:
        opt_cost = np.max(cost_mat)
        obj_to_person = np.array([np.argmax(cost_mat)], dtype=int)
        person_to_obj = un_ass_ind * np.ones(m_person, dtype=int)
        person_to_obj[obj_to_person] = 0
        return person_to_obj, obj_to_person, opt_cost
    
    swap_dim_flags = False
    epsil = 1/np.max([n_obj, m_person])
    
    if n_obj < m_person:
        cost_mat = cost_mat.T
        m_person, n_obj = cost_mat.shape
        swap_dim_flags = True
    
    person_to_obj = un_ass_ind * np.ones(m_person, dtype=int)
    obj_to_person = un_ass_ind * np.ones(n_obj, dtype=int)
    opt_cost = 0
    p_obj = np.zeros(n_obj)
    
    iter = 0
    
    while not np.all(person_to_obj != un_ass_ind):
        if iter > max_iter:
            print(f"Maximum number of iterations reached! Retry with more than {max_iter} number of iterations.")
            break
        for i in range(m_person):
            if person_to_obj[i] == un_ass_ind:
                temp = cost_mat[i, :] - p_obj
                val_i_j = np.sort(temp)
                j = np.argsort(temp)
                
                j_star = j[-1]
                
                v_ij_star = val_i_j[-1]
                w_ij_star = val_i_j[-2]
                
                if w_ij_star != -np.inf:
                    p_obj[j_star] += v_ij_star - w_ij_star + epsil
                else:
                    p_obj[j_star] += v_ij_star + epsil
                    
                if obj_to_person[j_star] != un_ass_ind:
                    opt_cost -= cost_mat[obj_to_person[j_star], j_star]
                    person_to_obj[obj_to_person[j_star]] = un_ass_ind
                
                obj_to_person[j_star] = i
                person_to_obj[i] = j_star
                
                opt_cost += cost_mat[i, j_star]
        iter += 1
        
    if swap_dim_flags == True:
        tmp = obj_to_person
        obj_to_person = person_to_obj
        person_to_obj = tmp
    
    return person_to_obj, obj_to_person, opt_cost