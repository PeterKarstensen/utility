import numpy as np
from scipy.stats.distributions import chi2

def errorEllipse(P_C, points, A, mean: np.array=np.array([[0],[0]]), angles: np.ndarray=np.array([np.pi, -np.pi])) -> np.ndarray[float, float]:
    # Calculate the containment area 
    C = np.sqrt(chi2.ppf(P_C, len(mean)))
    # C = np.sqrt(-2*np.log(1 - P_C))
    # Construct the parametric vector 
    theta = np.linspace(angles[0], angles[1], points)
    Q = np.block([[np.cos(theta)],[np.sin(theta)]])
    # Determine eigenvalues and the eigenvectors
    e, V = np.linalg.eig(A)
    e_tol = np.abs(e) < 1e-9
    if e_tol.any():
        e[e_tol] = 0
    D_sqrt = np.diag(np.sqrt(e))

    return mean + C*V@D_sqrt@Q



def ellipse(scale: float, points, A, mean: np.array=np.array([[0],[0]]), angles: np.ndarray=np.array([np.pi, -np.pi])) -> np.ndarray[float, float]:
    # Construct the parametric vector 
    theta = np.linspace(angles[0], angles[1], points)
    Q = np.block([[np.cos(theta)],[np.sin(theta)]])
    # Determine eigenvalues and the eigenvectors
    e, V = np.linalg.eig(A)
    e_tol = np.abs(e) < 1e-9
    if e_tol.any():
        e[e_tol] = 0
    D_sqrt = np.diag(np.sqrt(e))
    return mean + scale*V@D_sqrt@Q


def circle(scale: float, points: int, rho: np.ndarray, center: np.array=np.array([[0],[0]]), angles: np.ndarray=np.array([np.pi, -np.pi])) -> np.ndarray[float, float]:
    # Construct the parametric vector 
    theta = np.linspace(angles[0], angles[1], points)
    perimeter = np.zeros((2, points))
    perimeter[0, :] = center[0,0] + scale * rho * np.cos(theta)
    perimeter[1, :] = center[0,1] + scale * rho * np.sin(theta)
    return perimeter