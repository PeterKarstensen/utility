import numpy as np

from sklearn.cluster import KMeans
from scipy.signal import find_peaks
from scipy.stats import chi2
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from rdp import rdp



def spectralClustering(k: int, sim_matrix_upper_tri: np.ndarray):
    # Complete the similarity matrix
    expont_dist = np.triu(np.exp(-sim_matrix_upper_tri**2))
    sim_matrix = expont_dist + expont_dist.T - 2*np.eye(sim_matrix_upper_tri.shape[0])
    # Zero entries
    # sim_matrix[sim_matrix < zero] = 0
    # Construct the degree matrix
    deg_matrix = np.diag(np.sum(sim_matrix, axis=1))
    # Construct the laplacian matrix
    laplacian = np.eye(sim_matrix.shape[0]) - np.linalg.inv(deg_matrix) @ sim_matrix 
    # Spectral clustering, first comput the eigenvalues and eigenvectors
    e, V = np.linalg.eig(laplacian)
    # Sort the eigenvalues and eigenvectors
    idx = np.argsort(np.real(e))
    e = np.real(e[idx])
    V = np.real(V[:,idx])
    # Run k-means clustering on the associated eigenvectorss
    kmeans = KMeans(n_clusters=k).fit(V[:,:k])
    
    return kmeans.labels_


def spectralClusteringUnknownClusterNum(sim_matrix_upper_tri: np.ndarray, tol: float=0.01, zero: float=1e-10, opt: int=0):
    # Complete the similarity matrix
    sim_matrix = sim_matrix_upper_tri + sim_matrix_upper_tri.T
    # Zero entries
    # sim_matrix[sim_matrix < zero] = 0
    # Construct the degree matrix
    deg_matrix = np.diag(np.sum(sim_matrix, axis=1))
    # Construct the laplacian matrix
    laplacian = np.eye(sim_matrix.shape[0]) - np.linalg.inv(deg_matrix) @ sim_matrix 
    # Spectral clustering, first comput the eigenvalues and eigenvectors
    e, V = np.linalg.eig(laplacian)
    # Sort the eigenvalues and eigenvectors
    idx = np.argsort(np.real(e))
    e = np.real(e[idx])
    V = np.real(V[:,idx])
    # Check where the eigenvalues make the first biggest jump
    if opt == 0:
        jump = np.diff(e)
        # Find the peaks (typicaly one at the beginning and a second one at the end,
        # add the zeroth and last index, since the true maximum can also be there)
        peaks = np.concatenate(([0], find_peaks(jump)[0], [jump.size-1]))
        jump_values = jump[peaks]
        # Set number of clusters and iterate until we find the true first largest peak
        max_value = jump_values[0]
        k = 1
        for i in range(1, jump_values.size):
            if max_value < jump_values[i]:
                max_value = jump_values[i]
                k += 1
            else:
                break
    # Otherwise use tolerance
    elif opt == 1:
        hypo_range = np.arange(sim_matrix_upper_tri.shape[0])
        k = np.max(hypo_range[e/np.max(deg_matrix) < tol]) + 1
    elif opt == 2:
        e_diff = np.diff(e)
        mu_diff = np.mean(e_diff)
        std_diff = np.std(e_diff)
        within = ((mu_diff + std_diff) > e_diff) & ((mu_diff - std_diff) < e_diff)
    # # Check whether we the jump occurence before that reach the tolerance, otherwise pick some below as the number of clusters
    # jump_range = np.arange(biggest_jump_p1)
    # up_until_bool = e[jump_range] < tol
    # # Biggest jump is at the beginning, only one cluster
    # if jump_range[up_until_bool].size == 0:
    #     return np.zeros(sim_matrix_upper_tri.shape[0], dtype=int)
    # # Number of clusters
    # k = np.argmax(jump_range[up_until_bool])
    # Biggest jump is at the beginning, only one cluster
    if k == 1:
        return np.zeros(sim_matrix_upper_tri.shape[0], dtype=int)
    if k > 2:
        pass
    # Run k-means clustering on the associated eigenvectorss
    kmeans = KMeans(n_clusters=k).fit(V[:,:k])
    return kmeans.labels_
    
    
    
def convexHullClustering(m_D_matrix: np.ndarray, mu: np.ndarray, threshold_percentile: float, dof: int):
    n = m_D_matrix.shape[0]
    # Semi clustering
    m_D_tot = m_D_matrix + m_D_matrix.T
    # Set all distances below threshold to zero
    m_D_tot[m_D_tot < chi2.ppf(threshold_percentile, dof)] = 0
    indices = np.arange(n)
    boolean_m_D_tot = m_D_tot <  chi2.ppf(threshold_percentile, dof)
    # Find and eliminate "mid-points"
    keep_entry = np.ones(n, dtype=bool)
    keep_entry = ~boolean_m_D_tot.all(axis=0)
    # Elimiate row and the column, and reduce indices array
    m_D_tot = m_D_tot[keep_entry,:] 
    m_D_tot = m_D_tot[:,keep_entry]
    boolean_m_D_tot = boolean_m_D_tot[keep_entry,:]
    boolean_m_D_tot = boolean_m_D_tot[:,keep_entry]
    indices = indices[keep_entry]
    # Find clusters
    m_D_tot, boolean_m_D_tot, indices = equal_subset(m_D_tot, boolean_m_D_tot, indices)
    # Find convex hull
    if indices.size < 1:
        return np.array([0]), np.array([0])
    if indices.size < 3:
        return indices, indices
    else:
        # Compute hull
        hull = ConvexHull(mu[indices])
        # # Check the rank of the 
        # centered = mu[indices] - np.mean(mu[indices], axis=0)
        # u, s, vh = np.linalg.svd(centered)
        # if s[1]/s[0] < 0.01:
        #     # Collinear case, return farthest apart points
        #     i, j = np.unravel_index(m_D_tot.argmax(), m_D_tot.shape)
        #     return indices, np.array([indices[i],indices[j]])
        # else:
        # Normal polygon, reduce using
        mask = rdp(mu[indices[hull.vertices]], epsilon=0.3, return_mask=True)
        # Further reduce, if possible
        hull_vert = hull.vertices[mask]
        indices_post = indices[hull_vert]
        m_D_tot = m_D_tot[np.ix_(hull_vert,hull_vert)] 
        boolean_m_D_tot = boolean_m_D_tot[np.ix_(hull_vert,hull_vert)]
        m_D_tot, boolean_m_D_tot, indices_post = equal_subset(m_D_tot, boolean_m_D_tot, indices_post)
        return indices[hull_vert], indices_post
    
    
def equal_subset(m_D_tot: np.ndarray, boolean_m_D_tot: np.ndarray, indices: np.ndarray):
    n = indices.size
    keep_indices = np.ones(n, dtype=bool)
    for i in range(n):
        equal_subset = np.zeros(0, dtype=int)
        for j in range(i+1,n):
            equal = (boolean_m_D_tot[:,i] == boolean_m_D_tot[:,j]).all()  
            if equal:
                equal_subset = np.append(equal_subset, j)
        if equal_subset.size > 0:
            equal_subset = np.append(i, equal_subset)
            # Find index with sum of maximum distance
            idx = equal_subset[np.argmax(np.sum(m_D_tot[equal_subset,:], axis=1))]
            # Remove index
            keep_indices[np.setdiff1d(equal_subset, idx)] = False
    # Reduce distance matrix
    m_D_tot = m_D_tot[keep_indices,:]
    m_D_tot = m_D_tot[:,keep_indices]
    boolean_m_D_tot = boolean_m_D_tot[keep_indices,:]
    boolean_m_D_tot = boolean_m_D_tot[:,keep_indices]
    indices = indices[keep_indices]
    return m_D_tot, boolean_m_D_tot, indices
    