import numpy as np
from numpy import cos, sin, arctan2

FOURPOLYGON = 4

def ROTM2D(angle: np.ndarray) -> np.ndarray:
    R = np.zeros((angle.size, 2, 2))
    R[:,[0,1],[0,1]] = np.repeat(cos(angle), 2, axis=1)
    R[:,[0,1],[1,0]] = np.repeat(sin(angle), 2, axis=1)
    R[:,0,1] = -R[:,0,1]
    return R

def ROTM2DDiff(angle: np.ndarray, angleDiff) -> np.ndarray:
    R = np.zeros((angle.size, 2, 2))
    R[:,[0,1],[1,0]] = np.repeat( np.cos(angle), 2, axis=1)
    R[:,[0,1],[0,1]] = np.repeat(-np.sin(angle), 2, axis=1)
    R[:,0,1] = -R[:,0,1]
    return R*angleDiff[:,:,None]

def ROTM2DTransposeDiff(angle: np.ndarray, angleDiff) -> np.ndarray:
    R = np.zeros((angle.size, 2, 2))
    R[:,[0,1],[1,0]] = np.repeat( np.cos(angle), 2, axis=1)
    R[:,[0,1],[0,1]] = np.repeat(-np.sin(angle), 2, axis=1)
    R[:,1,0] = -R[:,1,0]
    return R*angleDiff[:,:,None]

def ROTM(angles: np.ndarray[float, float]) -> np.ndarray:
    """ Computes the roll-pitch-yaw (XYZ) rotation matrix given the three angles. The angles are denoted as phi(tx), theta(ty) and psi(tz).
    
    R_z = [[ cos(tz), -sin(tz),  0     ],
           [ sin(tz),  cos(tz),  0     ],
           [ 0,        0,        1     ]]
    R_y = [[ cos(ty),  0,       sin(ty)],
           [ 0,        1,       0      ],
           [-sin(ty),  0,       cos(ty)]]
    R_x = [[1,        0,        0      ],
           [0,        cos(tx), -sin(tx)],
           [0,        sin(tx),  cos(tx)]]

    R_{zyx} = R_z * R_y * R_x

    Args:
        angles (np.ndarray[float, float]): A three dimensional vector containing [yaw, pitch, roll] angles

    Returns:
        np.array: The rotation matrix
    """
    tx = angles[:,0,0]
    ty = angles[:,1,0]
    tz = angles[:,2,0]
    # return np.array([[cos(tx)*cos(ty), cos(tx)*sin(ty)*sin(tz)-sin(tx)*cos(tz), cos(tx)*sin(ty)*cos(tz)+sin(tx)*sin(tz)],
    #                   [sin(tx)*cos(ty), sin(tx)*sin(ty)*sin(tz)+cos(tx)*cos(tz), sin(tx)*sin(ty)*cos(tz)-cos(tx)*sin(tz)],
    #                   [-sin(ty),       cos(ty)*sin(tz),                      cos(ty)*cos(tz)]])
    R = np.zeros((len(tx), 3, 3))
    R[:,0,:] = np.array([cos(ty)*cos(tz),                           -cos(ty)*sin(tz),                            sin(ty)        ]).T
    R[:,1,:] = np.array([cos(tx)*sin(tz) + cos(tz)*sin(tx)*sin(ty),  cos(tx)*cos(tz) - sin(tx)*sin(ty)*sin(tz), -cos(ty)*sin(tx)]).T
    R[:,2,:] = np.array([sin(tx)*sin(tz) - cos(tx)*cos(tz)*sin(ty),  cos(tz)*sin(tx) + cos(tx)*sin(ty)*sin(tz),  cos(tx)*cos(ty)]).T
    return R
    # return np.array([[cos(ty)*cos(tz),                           -cos(ty)*sin(tz),                            sin(ty)        ],
    #                  [cos(tx)*sin(tz) + cos(tz)*sin(tx)*sin(ty),  cos(tx)*cos(tz) - sin(tx)*sin(ty)*sin(tz), -cos(ty)*sin(tx)],
    #                  [sin(tx)*sin(tz) - cos(tx)*cos(tz)*sin(ty),  cos(tz)*sin(tx) + cos(tx)*sin(ty)*sin(tz),  cos(tx)*cos(ty)]])
    
    
    
def rotationalVelocityTransformZYX(angles: np.ndarray[float, float]) -> np.ndarray:
    """ Computes the transformation matrix from bodyframe rotational velocity to the reference frame rotational velocity.
        The angles are denoted as phi(tx), theta(ty) and psi(tz).

    Args:
        angles (np.ndarray[float, float]): A three dimensional vector containing [yaw, pitch, roll] angles

    Returns:
        np.ndarray: The transformation matrix
    """
    tx, ty = angles[0,0,0], angles[0,1,0]
    return np.array([[1,        0,        -sin(ty)],
                     [0,  cos(tx), cos(ty)*sin(tx)],
                     [0, -sin(tx), cos(ty)*cos(tx)]])
    
    
def ROTMQuaternion(q: np.ndarray) -> np.ndarray:
    """ Computes the rotation matrix when using quaternions

    Args:
        q (np.ndarray): Four-dimensional vector containing the quaternions

    Returns:
        np.ndarray: The rotation matrix computed from quaternions
    """
    q1, q2, q3, q4 = q
    # Derive the rotation matrix and the quaternion propagation matrix
    return 2*np.array([[q1**2 + q2**2 - 0.5, q2*q3 - q1*q4,     q1*q3 + q1*q3      ],
                       [q1**2*q4**2 + q2*q3, q1**2+q3**2 - 0.5, q3*q4 - q1*q2      ],
                       [q2*q4 - q1*q3,       q1*q2 + q3*q4,     q1**2 + q4**2 - 0.5]])
    
    
def rotationalVelocityTransformQuaternions(omega: np.ndarray[float, float]) -> np.ndarray:
    """ Computes the quaternion propagation matrix

    Args:
        omega (np.ndarray[float, float]): The bodyframe rotational velocities
        
    Returns:
        np.ndarray: The quaternion propagation matrix
    """
    w1, w2, w3 = omega
    return np.array([[0,  -w1, -w2, -w3],
                     [w1,  0,   w3, -w2],
                     [w2, -w3,  0,   w1],
                     [w3,  w2, -w1,  0]])

    
def insidePolygon(polygon: np.ndarray, p: np.ndarray) -> bool:
    """ Determines whether a point is inside a polygon. Hardcoded to work with a polygon with four points such as a projected FOV onto
    the 0 z-coordinate plane in a 3D world frame.
    From website https://www.eecs.umich.edu/courses/eecs380/HANDOUTS/PROJ2/InsidePoly.html, retrieved 8th Nov 2022

    Args:
        polygon (np.ndarray[State, State]): The polygon as an iterable array
        p (State): The point which needs to be determined whether is inside the polygon

    Returns:
        bool: True if the point is inside the polygon
    """
    counter: int = 0
    x_inters: float = 0
    
    p1 = polygon[:,0]
    for i in range(1, FOURPOLYGON + 1):
        p2 = polygon[:,i % FOURPOLYGON]
        if p[1] > np.minimum(p1[1], p2[1]):
            if p[1] <= np.maximum(p1[1], p2[1]):
                if p[0] <= np.maximum(p1[0], p2[0]):
                    if p1[1] != p2[1]:
                        x_inters = (p[1] - p1[1])*(p2[0]-p1[0])/(p2[1] - p1[1]) + p1[0]
                        if (p1[0] == p2[0]) or (p[0] <= x_inters):
                            counter += 1
        p1 = p2
    if (counter % 2) == 0:
        return False
    else:
        return True
    
def insidePie(angles: np.ndarray, range: float, origo: np.ndarray, p: np.ndarray):
    _,_,n,_ = origo.shape
    withinRange = np.linalg.norm([p - origo],axis=3) <= range
    bearing = arctan2(p[:,:,1,:] - origo[:,:,1,:], p[:,:,0,:] - origo[:,:,0,:])
    withInFOV = (angles[1] >= bearing) & (bearing > angles[0])
    measured = np.squeeze(withinRange & withInFOV, axis=0)
    temp = np.repeat(measured[:,:,None,:], n, axis=2)
    return p[temp], measured
    
    
def inFoV(descriptor: str, p: np.ndarray, *args):
    if descriptor == "Cartesian":
        polygon = args[0]
        return insidePolygon(polygon, p)
    elif descriptor == "Spherical":
        angles = args[0]
        range_to = args[1]
        origo = args[2]
        return insidePie(angles, range_to, origo, p[:,:,:2])
        
        
def wrappingPi(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """ Takes in two arrays of radians and computes the difference when the scale is -pi to pi

    Args:
        x (np.ndarray): First vector
        y (np.ndarray): Second vector

    Returns:
        np.ndarray: Difference of vector
    """
    n, nx, _ = x.shape
    if x.size:
        return ((x - y + np.pi) % (2*np.pi)) - np.pi
    else:
        return np.zeros(shape=(n, nx, 1), dtype=x.dtype)
    
def subtractState(s0x: np.ndarray, s1x: np.ndarray, rad_sel: np.ndarray) -> np.ndarray:
    # Handle states with radians as units
    n0, nx, _ = s0x.shape
    n1, _, _  = s1x.shape
    n = np.maximum(n0, n1)
    x_diff = np.zeros((n, nx, 1))
    # Radian subtraction
    x_diff[:,rad_sel] = wrappingPi(s0x[:,rad_sel], s1x[:,rad_sel])
    # Other states; normal subtraction
    x_diff[:,~rad_sel] = s0x[:,~rad_sel] - s1x[:,~rad_sel]
    return x_diff
    