import math

import numpy as np
    

def combinations_np(iterable, r):
    # combinations('ABCD', 2) --> AB AC AD BC BD CD
    # combinations(range(4), 3) --> 012 013 023 123
    pool = tuple(iterable)
    n = len(pool)
    if r > n:
        return np.empty(0, dtype="U16")
    l = int(math.factorial(n) / math.factorial(r) / math.factorial(n-r))
    indices = list(range(r))
    return_mat = np.empty((l, r), dtype="U16")
    return_mat[0,:] = iterable[indices]
    entry = 1
    while True:
        for i in reversed(range(r)):
            if indices[i] != i + n - r:
                break
        else:
            return return_mat
        indices[i] += 1
        for j in range(i+1, r):
            indices[j] = indices[j-1] + 1
        return_mat[entry,:] = iterable[indices]
        # yield tuple(pool[i] for i in indices)
        entry += 1
    return return_mat

def combinations_np_bool(iterable, r, hypo_size):
    # combinations('ABCD', 2) --> AB AC AD BC BD CD
    # combinations(range(4), 3) --> 012 013 023 123
    pool = tuple(iterable)
    n = len(pool)
    if r > n:
        return np.empty(0, dtype="U16")
    l = int(math.factorial(n) / math.factorial(r) / math.factorial(n-r))
    indices = list(range(r))
    return_mat = np.zeros((hypo_size, l), dtype=bool)
    return_mat[iterable[indices],0] = True
    entry = 1
    while True:
        for i in reversed(range(r)):
            if indices[i] != i + n - r:
                break
        else:
            return return_mat
        indices[i] += 1
        for j in range(i+1, r):
            indices[j] = indices[j-1] + 1
        return_mat[iterable[indices],entry] = True
        # yield tuple(pool[i] for i in indices)
        entry += 1
    return return_mat