import math

import numpy as np
from scipy.special import binom
    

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


def maximumNumCombinations(iterable: list):
    power_set_num = 2**(len(iterable)) - 1
    support_keys_matrix = np.zeros((len(iterable), power_set_num), dtype=bool)
    rf_origin_range = np.arange(len(iterable))
    entry_temp = 0
    for j in range(len(iterable)):
        temp_combinations = combinations_np_bool(rf_origin_range, len(iterable) - j, len(iterable))
        _, comb_num = temp_combinations.shape
        support_keys_matrix[:,entry_temp:entry_temp+comb_num] = temp_combinations
        entry_temp += comb_num
        
        
    # Visited
    visited = np.zeros(power_set_num, dtype=bool)
    # Find size
    n = len(iterable)
    binom_big_comb = combinations_np_bool(rf_origin_range, int(np.ceil(n/2)), n)
    for column in binom_big_comb.T:
        visited[(support_keys_matrix == column[:,None]).all(axis=0)] = True
    count_big = binom(n, int(np.ceil(n/2)))
    print(f"Initial number of combinations: {count_big}")
    # Now loop over the biggest combinations set
    for column_big in binom_big_comb.T:
        n_temp = column_big.sum()
        range_temp = rf_origin_range[column_big]
        comb = combinations_np_bool(range_temp,  int(np.ceil(n_temp/2)), n)
        count = 0 
        for column in comb.T:
            if visited[(support_keys_matrix == column[:,None]).all(axis=0)]:
                continue
            count += 1
        if count > 1:
            for column in comb.T:
                visited[(support_keys_matrix == column[:,None]).all(axis=0)] = True
            count_big += count - 1
    print(f"Maximum number of combinations: {count_big}")
    
    
    

if __name__ == "__main__":
    # test_list = np.array(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'], dtype="U16")
    test_list = np.array(['A', 'B', 'C', 'D', 'E'], dtype="U16")
    # print(combinations_np(test_list, 2))
    # print(combinations_np_bool(np.arange(4), 2, 4))
    maximumNumCombinations(test_list)