import numpy as np
from sklearn.cluster import KMeans


def spectralClustering(sim_matrix_upper_tri: np.ndarray, tol: float=0.01, zero: float=1e-10, opt: int=0):
    # Complete the similarity matrix
    sim_matrix = sim_matrix_upper_tri + sim_matrix_upper_tri.T
    # Zero entries
    # sim_matrix[sim_matrix < zero] = 0
    # Construct the degree matrix
    deg_matrix = np.diag(np.sum(sim_matrix, axis=0))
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
        k = np.argmax(jump) + 1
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
    
    