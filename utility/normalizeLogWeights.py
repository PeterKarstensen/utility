from multiprocessing import managers
import numpy as np

def normalizeLogWeights(log_w: np.ndarray) -> np.ndarray:
    
    len_w = len(log_w)
    
    if len_w <= 1:
        if not np.isinf(log_w):
            log_sum_w = log_w
            log_w_r = log_w - log_sum_w
        else:
            log_sum_w = -np.Inf
            log_w_r = -np.Inf
    else:
        idx = np.argsort(log_w)
        log_w_ordered = log_w[idx]
        log_w_max = log_w.max()
        if not np.isinf(log_w_max):
            log_sum_w = log_w_max + np.log(1 + np.sum(np.exp(log_w[idx[0:-1]] - log_w_max)))
            log_w_r = log_w - log_sum_w
        else:
            log_sum_w = -np.inf
            log_w_r = log_w
        
    return log_w_r, log_sum_w
        
        
           