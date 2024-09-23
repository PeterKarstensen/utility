# COPIED FROM BA-NGU VO MATLAB IMPLEMENTATION: https://ba-tuong.vo-au.com/codes.html (visited 11th August 2023)

import numpy as np
from scipy.sparse import bsr_matrix
import scipy

from utility.utility.BFMSpathwrap import BFMSpathwrap


def kShortestPath_any(netCostMatrix, source, destination, k_paths):
    if source > netCostMatrix.shape[0] or destination > netCostMatrix.shape[0]:
        print('The source or destination node are not part of netCostMatrix')
        shortestPaths = []
        totalCosts = []
    else:
        k = 1
        sparse_netCostMatrix = bsr_matrix(netCostMatrix)
        cost, path, _ = BFMSpathwrap(sparse_netCostMatrix, source, destination)
        del sparse_netCostMatrix
        
        if not path:
            shortestPaths = []
            totalCosts = []
        else:
            path_number = 0
            P = [[path, cost]]
            current_P = path_number
            size_X = 1
            X = [[path_number, path, cost]]
            S = [path[0]]

            shortestPaths = [path]
            totalCosts = [cost]

            while k < k_paths and size_X != 0:
                for i in range(len(X)):
                    if X[i][0] == current_P:
                        element = X.pop(i)
                        size_X -= 1
                        break

                P_ = P[current_P][0]

                w = S[current_P]
                w_index_in_path = P_.index(w)

                for index_dev_vertex in range(w_index_in_path, len(P_) - 1):
                    temp_netCostMatrix = netCostMatrix.copy()

                    for i in range(index_dev_vertex):
                        v = P_[i]
                        temp_netCostMatrix[v, :] = np.inf
                        temp_netCostMatrix[:, v] = np.inf

                    SP_sameSubPath = [P_]

                    for i, sp_path in enumerate(shortestPaths):
                        if (len(sp_path) - 1) >= (index_dev_vertex+1):
                            if P_[:index_dev_vertex] == sp_path[:index_dev_vertex]:
                                SP_sameSubPath.append(sp_path)

                    v_ = P_[index_dev_vertex]
                    for _, sp_path in enumerate(SP_sameSubPath):
                        next_ = sp_path[index_dev_vertex + 1]
                        temp_netCostMatrix[v_, next_] = np.inf

                    sub_P = P_[:index_dev_vertex+1]
                    cost_sub_P = sum(netCostMatrix[sub_P[i], sub_P[i+1]] for i in range(len(sub_P) - 1))

                    temp_sparse_netCostMatrix = bsr_matrix(temp_netCostMatrix)
                    c, dev_p, _ = BFMSpathwrap(temp_sparse_netCostMatrix, P_[index_dev_vertex], destination)
                    del temp_sparse_netCostMatrix
                    
                    if dev_p:
                        path_number += 1
                        new_path = sub_P[:-1] + dev_p
                        new_cost = cost_sub_P + c
                        P.append([new_path, new_cost])

                        S.append(P_[index_dev_vertex])

                        size_X += 1
                        X.append([path_number, new_path, new_cost])

                if size_X > 0:
                    shortestXCost = X[0][2]
                    shortestX = X[0][0]
                    for i in range(1, size_X):
                        if X[i][2] < shortestXCost:
                            shortestX = X[i][0]
                            shortestXCost = X[i][2]
                    current_P = shortestX

                    k += 1
                    shortestPaths.append(P[current_P][0])
                    totalCosts.append(P[current_P][1])

    return shortestPaths, totalCosts



def kshortestwrap_pred(rs, k):
    #TODO: Remake such to return a boolean array instead
    if k == 0:
        paths = []
        costs = []
        return paths, costs
    
    ns = len(rs)
    ds = np.sort(rs, axis=None)[::-1]
    is_sorted = np.argsort(rs, axis=None)[::-1]
    
    CM = np.zeros((ns, ns))
    
    for i in range(ns):
        CM[0:i, i] = ds[i]
    
    CMPad = np.zeros((ns+2, ns+2))
    CMPad[0, 1:-1] = ds
    CMPad[0, -1] = np.finfo(float).eps
    CMPad[1:-1, -1] = np.finfo(float).eps
    CMPad[1:-1, 1:-1] = CM
    
    paths, costs = kShortestPath_any(CMPad, 0, ns+1, k)
    
    for p in range(len(paths)):
        if np.array_equal(paths[p], [0, ns+1]):
            paths[p] = []
        else:
            paths[p] = (np.array(paths[p][1:-1]) - 1).tolist()
            paths[p] = is_sorted[paths[p]]
    
    return paths, costs