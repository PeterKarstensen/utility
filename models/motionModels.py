from abc import ABC, abstractmethod
from typing import Tuple
from dataclasses import dataclass

import numpy as np
from scipy.signal import cont2discrete

from utility.utility.geometry import ROTM2D, ROTM, ROTMQuaternion, rotationalVelocityTransformQuaternions, rotationalVelocityTransformZYX
from utility.utility.finiteDifference import JacobianFD
from utility.utility.discretization import cont2discreteM

### FLOATINGPLATFORM DEFINES ###
FLOATING_PLATFORM_INPUT_DIM = 4
FLOATING_PLATFORM_EULER_SIGNATURE = np.array(["vx", "vy", "vz", "wx", "wy", "wz", "x", "y", "z", "phi", "theta", "psi"])
FLOATING_PLATFORM_STATE_DIM_EULER = len(FLOATING_PLATFORM_EULER_SIGNATURE)
FLOATING_PLATFORM_QUATERNION_SIGNATURE = np.array(["vx", "vy", "vz", "wx", "wy", "wz", "x", "y", "z", "q0", "q1", "q2", "q3"])
FLOATING_PLATFORM_STATE_DIM_QUATERNION = len(FLOATING_PLATFORM_QUATERNION_SIGNATURE)

### CONSTANTVELOCITY DEIFNES ###
CONSTANT_VELOCITY_2D_SIGNATURE = np.array(["x", "y", "vx", "vy"])
CONSTANT_VELOCITY_STATE_DIM_2D = len(CONSTANT_VELOCITY_2D_SIGNATURE)
CONSTANT_VELOCITY_3D_SIGNATURE = np.array(["x", "y", "z", "vx", "vy", "vz"])
CONSTANT_VELOCITY_STATE_DIM_3D = len(CONSTANT_VELOCITY_3D_SIGNATURE)

### TURNMODEL DEFINES ###
TURN_MODEL_SIGNATURE = np.array(["x", "y", "v", "theta", "omega"])
TURN_MODEL_STATE_DIM = len(TURN_MODEL_SIGNATURE)
TURN_MODEL_INPUT_SIGNATURE = np.array(["v", "omega"])
TURN_MODEL_INPUT_DIM = len(TURN_MODEL_INPUT_SIGNATURE)
TURN_MODEL_STATE_UNIT = np.array(["m", "m", "m_p_s", "rad", "rad_p_s"], dtype=str)

### TURNMODELHOLONOMIC DEFINES ###
TURN_MODEL_HOLONOMIC_SIGNATURE = np.array(["x", "y", "vx", "vy", "theta", "omega"])
TURN_MODEL_HOLONOMIC_STATE_DIM = len(TURN_MODEL_HOLONOMIC_SIGNATURE)
TURN_MODEL_HOLONOMIC_INPUT_SIGNATURE = np.array(["vx", "vy", "omega"])
TURN_MODEL_HOLONOMIC_INPUT_DIM = len(TURN_MODEL_HOLONOMIC_INPUT_SIGNATURE)
TURN_MODEL_HOLONOMIC_STATE_UNIT = np.array(["m", "m", "m_p_s", "m_p_s", "rad", "rad_p_s"], dtype=str)
### TURNMODELHOLONOMICCONSTANTTURN DEFINES ###
TURN_MODEL_HOLONOMIC_ANGULAR_RATE_SIGNATURE = np.array(["x", "y", "vx", "vy", "theta"])
TURN_MODEL_HOLONOMIC_ANGULAR_RATE_STATE_DIM = len(TURN_MODEL_HOLONOMIC_ANGULAR_RATE_SIGNATURE)
TURN_MODEL_HOLONOMIC_ANGULAR_RATE_INPUT_SIGNATURE = np.array(["vx", "vy", "theta"])
TURN_MODEL_HOLONOMIC_ANGULAR_RATE_INPUT_DIM = len(TURN_MODEL_HOLONOMIC_ANGULAR_RATE_INPUT_SIGNATURE)
TURN_MODEL_HOLONOMIC_ANGULAR_RATE_STATE_UNIT = np.array(["m", "m", "m_p_s", "m_p_s", "rad"], dtype=str)
### TURNMODELHOLONOMICPOSE DEFINES ###
TURN_MODEL_HOLONOMIC_POSE_SIGNATURE = np.array(["x", "y", "theta"])
TURN_MODEL_HOLONOMIC_POSE_STATE_DIM = len(TURN_MODEL_HOLONOMIC_POSE_SIGNATURE)
TURN_MODEL_HOLONOMIC_POSE_INPUT_SIGNATURE = np.array(["vx", "vy", "theta"])
TURN_MODEL_HOLONOMIC_POSE_INPUT_DIM = len(TURN_MODEL_HOLONOMIC_POSE_INPUT_SIGNATURE)
TURN_MODEL_HOLONOMIC_POSE_STATE_UNIT = np.array(["m", "m","rad"], dtype=str)

### OUTPUT UNITS ###
CONSTANT_VELOCITY_2D_STATE_UNIT =  np.array(["m", "m", "m_p_s", "m_p_s"], dtype=str)
CONSTANT_VELOCITY_3D_STATE_UNIT =  np.array(["m", "m", "m", "m_p_s", "m_p_s", "m_p_s"], dtype=str)
FLOATING_PLATFORM_EULER_SIGNATURE_STATE_UNIT = np.array(["m_s", "m_s", "m_s", "rad_p_s", "rad_p_s", "rad_p_s", "m", "m", "m", "rad", "rad", "rad"], dtype=str)
RANGE_BEARING_OUTPUT_UNIT = np.array(["m", "rad"], dtype=str)

class MotionModel(ABC):
    """ Base motionmodel class
    """
    
    @property
    @abstractmethod
    def T(self) -> float:
        """ Sampling period
        """
        pass
    
    @property
    @abstractmethod
    def Q(self) -> np.ndarray:
        """ Process noise
        """
        pass
    
    @property
    @abstractmethod
    def nx(self) -> int:
        """ The size of state space
        """
        pass
    
    @property
    @abstractmethod
    def nu(self) -> int:
        """ The input size
        """
        pass
    
    @property
    @abstractmethod
    def nd(self) -> int:
        """ The disturbance size
        """
        pass
    
    @property
    @abstractmethod
    def state_signature(self) -> int:
        """ Selects states that have radians as unit
        """
        pass
    
    @property
    @abstractmethod
    def rad_sel(self) -> int:
        """ Selects states that have radians as unit
        """
        pass

    @abstractmethod
    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """ Computes the prediction of the object from time 'k' to time 'k+1'

        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input and disturbance at time 'k'
            
        Returns:
            (np.ndarray): The predicted state information at time 'k+1'
        """
        pass
    
    @abstractmethod
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        A, B = JacobianFD(self.f, self.f(x, u), x, u, self.rad_sel)
        nx, nu_nd = B.shape
        F, G, _, _, _ = cont2discrete((A, B, np.zeros((nx, 0)), np.zeros((0, nu_nd))), self._T)
        B_d = B[:,self.nu:]
        B = B[:,:self.nu]
        G_d = G[:,self.nu:]
        G = G[:,:self.nu]
        return A, B, B_d, F, G, G_d
    
    
    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    
    
    
class ConstantVelocity(MotionModel):
    def __init__(self, T: float, sigma: float, two_D: bool = True):
        """ Constant velocity motion model

        Args:
            T (float): Sampling period
            sigma (float): Noise description
            two_D (bool, optional): Choose 2D or 3D. Defaults to True.
        """
        self._T = T
        self._sigma = sigma
        self._two_D = two_D
        self._F_m: np.array
        self._nu = 2
        self._nd = 0
        if two_D:
            self._nx = 4
            self._Q: np.array = np.power(sigma, 2) *  np.array([
                [np.power(T, 4)/4, 0, np.power(T, 3)/2, 0],
                [0, np.power(T, 4)/4, 0, np.power(T, 3)/2],
                [np.power(T, 3)/2, 0, np.power(T, 2), 0],
                [0, np.power(T, 3)/2, 0, np.power(T, 2)]
            ])
            self._F_m = np.array([
                [1, 0, self._T, 0],
                [0, 1, 0, self._T],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
            self._B_m = np.array([[0, 0],
                                  [0, 0],
                                  [1, 0],
                                  [0, 1]])
            self._state_signature = CONSTANT_VELOCITY_2D_SIGNATURE
            self._state_unit = CONSTANT_VELOCITY_2D_STATE_UNIT
            self._rad_sel = self._state_unit == "rad"
        else:
            self._nx = 6
            self._Q: np.array = np.power(sigma, 2) *  np.array([
                [np.power(T, 4)/4, 0, 0, np.power(T, 3)/2, 0, 0],
                [0, np.power(T, 4)/4, 0, 0,  np.power(T, 3)/2, 0],
                [0, 0, np.power(T, 4)/4, 0, 0, np.power(T, 3)/2],
                [np.power(T, 3)/2, 0, 0, np.power(T, 2), 0, 0],
                [0, np.power(T, 3)/2, 0, 0, np.power(T, 2), 0],
                [0, 0, np.power(T, 3)/2, 0, 0, np.power(T, 2)]
            ])
            self._F_m = np.array([
                [1, 0, 0, self._T, 0, 0],
                [0, 1, 0, 0, self._T, 0],
                [0, 0, 1, 0, 0, self._T],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1]
            ])
            self._B_m = np.array([[0, 0, 0],
                                  [0, 0, 0],
                                  [0, 0, 0],
                                  [1, 0, 0],
                                  [0, 1, 0],
                                  [0, 0, 1]])
            self._state_signature = CONSTANT_VELOCITY_3D_SIGNATURE
            self._state_unit = CONSTANT_VELOCITY_3D_STATE_UNIT
            self._rad_sel = self._state_signature == "rad"
            
    @property
    def Q(self):
        return self._Q
    
    @property
    def nx(self):
        return self._nx
    
    @property
    def nd(self):
        return self._nd
    
    @property
    def nu(self):
        return self._nu
    
    @property
    def T(self) -> float:
        """ Sampling period
        """
        return self._T
    
    @property
    def state_signature(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._state_signature
    
    @property
    def rad_sel(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._rad_sel
    
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n, _, _ = x.shape
        F_return = np.tile(self._F_m, (n, 1, 1))
        return F_return, self._B_m, self._B_m, F_return, self._B_m,  self._B_m
        
    def f(self, x: np.ndarray, u: np.array) -> np.array:
        return self._F_m @ x + self._B_m @ u
    
    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    
    
    
class TurnModel(MotionModel):
    def __init__(self, T: float, sigma_V: float, sigma_Omega: float):
        """ Constant polar velocity and turn rate motion model
            States are [x, y, v, theta, w], [x position, y position, velocity, heading, turn rate]

        Args:
            T (float): Sampling period
            sigmaV (float): Noise description on velocity component
            sigma_Omega (float): Noise description on turn rate component
        """
        self._T = T
        self._sigma_V = sigma_V
        self._sigma_Omega = sigma_Omega
        self._nx = 5
        self._nd = 2
        self._nu = 2
        self._G = np.array([[0,  0],
                            [0,  0],
                            [T,  0],
                            [0,  0],
                            [0,  T]])
        self._Q = self._G @ np.diag([self._sigma_V, self._sigma_Omega]) @ self._G.T
        self._state_signature = TURN_MODEL_SIGNATURE
        self._state_unit = TURN_MODEL_STATE_UNIT
        self._rad_sel = self._state_unit == "rad"
    
    @property
    def nx(self):
        return self._nx
    
    @property
    def nd(self):
        return self._nd
    
    @property
    def nu(self):
        return self._nu
    
    @property
    def Q(self):
        return self._Q
    
    @property
    def T(self) -> float:
        """ Sampling period
        """
        return self._T
    
    @property
    def state_signature(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._state_signature
    
    @property
    def rad_sel(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._rad_sel
    
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        A = self.A(x,u)
        B = self.B(x,u)
        F, G = cont2discreteM(A, B, self._T)
        B_d = B[:,:,self.nu:]
        B = B[:,:,:self.nu]
        G_d = G[:,:,self.nu:]
        G = G[:,:,:self.nu]
        return A, B, np.array([]), F, G, np.array([])
    
    def A(self, x:np.ndarray, u: np.ndarray):
        n, nx, _ = x.shape
        F = np.zeros((n, nx, nx))
        temp_02_13 = np.squeeze(np.cos(x[:,3]))
        temp_12_03 = np.squeeze(np.sin(x[:,3]))
        # F[:,0,0] = np.ones(n)
        # F[:,1,1] = np.ones(n)
        # F[:,2,2] = np.ones(n)
        # F[:,3,3] = np.ones(n)
        # F[:,4,4] = np.ones(n)
        F[:,0,2] = temp_02_13
        F[:,1,2] = temp_12_03
        F[:,0,3] = np.squeeze(-x[:,2])*temp_12_03
        F[:,1,3] = np.squeeze(x[:,2])*temp_02_13
        return F
    
    def B(self, x: np.ndarray, u: np.ndarray):
        n, nu, _ = u.shape
        _, nx, _ = x.shape
        B = np.zeros((n, nx, nu))
        B[:,2,0] = 1
        B[:,4,1] = 1
        B[:,0,2] = np.cos(u[:,3,0])
        B[:,1,2] = np.sin(u[:,3,0])
        B[:,0,3] = -u[:,2,0]*np.sin(u[:,3,0])
        B[:,1,3] =  u[:,2,0]*np.cos(u[:,3,0])
        return B
        
        
    def f(self, x: np.ndarray, u: np.array) -> np.array:
        #TODO: Should integrate the inputs according to below, implementation only has e.g. x[4] = x[4] + u[1] instead of x[4] = x[4] + T * u[1]
        # Following structure (discrete)
        # x[0] + x[2] * T * cos(x[3]) + T*d[0]*cos(d[1])
        # x[1] + x[2] * T * sin(x[3]) + T*d[0]*sin(d[1])
        # x[2] + T * u[0]
        # x[3] + T * x[4]
        # x[4] + T * u[1]
        d = u[:,self._nu:]
        u = u[:,:self._nu]
        temp0 = self._T*x[:,2]
        temp1 = self._T*d[:,0]
        d1 = d[:,1]
        x3 = x[:,3]
        x_out = np.zeros(x.shape)
        x_out[:,0] = x[:,0] + temp0*np.cos(x3) + temp1*np.cos(d1)
        x_out[:,1] = x[:,1] + temp0*np.sin(x3) + temp1*np.sin(d1)
        x_out[:,2] = x[:,2]
        x_out[:,3] = x[:,3] + self._T*x[:,4]
        x_out[:,4] = x[:,4]
        return x_out + self._G @ u
    
    def fContODE(self, x: np.ndarray, u: np.ndarray):
        d = u[:,self._nu:]
        u = u[:,:self._nu,]
        d1 = d[:,1]
        x3 = x[:,3]
        x_out = np.zeros(x.shape)
        x_out[:,0] = x[:,2]*np.cos(x3) + d[:,0]*np.cos(d1)
        x_out[:,1] = x[:,2]*np.sin(x3) + d[:,0]*np.sin(d1)
        x_out[:,2] = u[:,0]
        x_out[:,3] = x[:,4]
        x_out[:,4] = u[:,1]
        return x_out
         
    def F(self, x: np.ndarray) -> np.array:
        # Following structure
        # [[1, 0, self._T * np.cos(x[3]), -self._T * x[2] * np.sin(x[3]), 0      ],
        #  [0, 1, self._T * np.sin(x[3]),  self._T * x[2] * np.cos(x[3]), 0      ],
        #  [0, 0, 1,                       0,                             0      ],
        #  [0, 0, 0,                       1,                             self._T],
        #  [0, 0, 0,                       0,                             1      ]
        n, nx, _ = x.shape
        F = np.zeros((n, nx, nx))
        temp_02_13 = np.squeeze(self._T * np.cos(x[:,3]))
        temp_12_03 = np.squeeze(self._T * np.sin(x[:,3]))
        F[:,0,0] = np.ones(n)
        F[:,1,1] = np.ones(n)
        F[:,2,2] = np.ones(n)
        F[:,3,3] = np.ones(n)
        F[:,4,4] = np.ones(n)
        F[:,0,2] = temp_02_13
        F[:,1,2] = temp_12_03
        F[:,0,3] = np.squeeze(-x[:,2])*temp_12_03
        F[:,1,3] = np.squeeze(x[:,2])*temp_02_13
        F[:,3,4] = self._T
        return F
    
    def G(self, x: np.ndarray, u: np.array) -> np.array:
        return self._G
    
    
    
    
    
    
    
class TurnModelHolonomic(MotionModel):
    def __init__(self, T: float, Q: np.ndarray):
        """ Constant polar velocity and turn rate motion model
            States are [x, y, v, theta, w], [x position, y position, velocity, heading, turn rate]

        Args:
            T (float): Sampling period
            sigmaV (float): Noise description on velocity component
            sigma_Omega (float): Noise description on turn rate component
        """
        self._T = T
        self._nx = 6
        self._nd = 2
        self._nu = 3
        self._G = np.array([[0, 0, 0],
                            [0, 0, 0],
                            [T, 0, 0],
                            [0, T, 0],
                            [0, 0, 0],
                            [0, 0, T]])
        self._Q = Q
        self._state_signature = TURN_MODEL_HOLONOMIC_SIGNATURE
        self._state_unit = TURN_MODEL_HOLONOMIC_STATE_UNIT
        self._rad_sel = self._state_unit == "rad"
    
    @property
    def nx(self):
        return self._nx
    
    @property
    def nd(self):
        return self._nd
    
    @property
    def nu(self):
        return self._nu
    
    @property
    def Q(self):
        return self._Q
    
    @property
    def T(self) -> float:
        """ Sampling period
        """
        return self._T
    
    @property
    def state_signature(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._state_signature
    
    @property
    def rad_sel(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._rad_sel
    
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        A = self.A(x,u)
        B = self.B(x,u)
        F, G = cont2discreteM(A, B, self._T)
        B_d = B[:,:,self.nu:]
        B = B[:,:,:self.nu]
        G_d = G[:,:,self.nu:]
        G = G[:,:,:self.nu]
        return A, B, np.array([]), F, G, np.array([])
    
    def A(self, x:np.ndarray, u: np.ndarray):
        n, nx, _ = x.shape
        F = np.zeros((n, nx, nx))
        cosx = np.squeeze(np.cos(x[:,4]))
        sinx = np.squeeze(np.sin(x[:,4]))
        x2 = np.squeeze(x[:,2])
        x3 = np.squeeze(x[:,3])
        F[:,0,2] =  cosx
        F[:,0,3] = -sinx
        F[:,0,4] = -x2*sinx - x3*cosx
        F[:,1,2] =  sinx
        F[:,1,3] =  cosx
        F[:,1,4] =  x2*cosx - x3*sinx
        F[:,4,5] = 1
        return F
    
    def B(self, x: np.ndarray, u: np.ndarray):
        n, nu, _ = u.shape
        _, nx, _ = x.shape
        B = np.zeros((n, nx, nu))
        B[:,2,0] = 1
        B[:,3,1] = 1
        B[:,5,2] = 1
        B[:,0,3] = np.cos(u[:,4,0])
        B[:,1,3] = np.sin(u[:,4,0])
        B[:,0,4] = -u[:,3,0]*np.sin(u[:,4,0])
        B[:,1,4] =  u[:,3,0]*np.cos(u[:,4,0])
        return B
        
        
    def f(self, x: np.ndarray, u: np.array) -> np.array:
        # x[:2] + T * R(x[3]) @ x[2:4]
        # x[2:4] + T * u[:2]
        # x[4] + T * x[4]
        # x[5] + T * u[3]
        u = u[:,:self._nu]
        x4 = x[:,4]
        R = ROTM2D(x4)
        x_out = np.zeros(x.shape)
        x_out[:,:2]  = x[:,:2] + self._T * R @ x[:,2:4]
        x_out[:,2:4] = x[:,2:4]
        x_out[:,4]   = x4 + self._T*x[:,5]
        x_out[:,5]   = x[:,5]
        return x_out + self._G @ u
    
    def fContODE(self, x: np.ndarray, u: np.ndarray):
        d = u[:,self._nu:]
        u = u[:,:self._nu,]
        d1 = d[:,1]
        x4 = x[:,4]
        R = ROTM2D(x4)
        x_out = np.zeros(x.shape)
        x_out[:,:2] =  R @ x[:,2:4]
        x_out[:,2] = u[:,0]
        x_out[:,3] = u[:,1]
        x_out[:,4] = x[:,5]
        x_out[:,5] = u[:,2]
        return x_out
    
    
    
    
    
class TurnModelHolonomicAngularRate(MotionModel):
    def __init__(self, T: float, Q: np.ndarray):
        """ Constant polar velocity and turn rate motion model
            States are [x, y, v, theta, w], [x position, y position, velocity, heading, turn rate]

        Args:
            T (float): Sampling period
            sigmaV (float): Noise description on velocity component
            sigma_Omega (float): Noise description on turn rate component
        """
        self._T = T
        self._nx = 5
        self._nd = 2
        self._nu = 3
        self._G = np.array([[0, 0, 0],
                            [0, 0, 0],
                            [T, 0, 0],
                            [0, T, 0],
                            [0, 0, T]])
        self._Q = Q
        self._state_signature = TURN_MODEL_HOLONOMIC_ANGULAR_RATE_SIGNATURE
        self._state_unit = TURN_MODEL_HOLONOMIC_ANGULAR_RATE_STATE_UNIT
        self._rad_sel = self._state_unit == "rad"
    
    @property
    def nx(self):
        return self._nx
    
    @property
    def nd(self):
        return self._nd
    
    @property
    def nu(self):
        return self._nu
    
    @property
    def Q(self):
        return self._Q
    
    @property
    def T(self) -> float:
        """ Sampling period
        """
        return self._T
    
    @property
    def state_signature(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._state_signature
    
    @property
    def rad_sel(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._rad_sel
    
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        A = self.A(x,u)
        B = self.B(x,u)
        F, G = cont2discreteM(A, B, self._T)
        B_d = B[:,:,self.nu:]
        B = B[:,:,:self.nu]
        G_d = G[:,:,self.nu:]
        G = G[:,:,:self.nu]
        return A, B, np.array([]), F, G, np.array([])
    
    def A(self, x:np.ndarray, u: np.ndarray):
        n, nx, _ = x.shape
        F = np.zeros((n, nx, nx))
        cosx = np.squeeze(np.cos(x[:,4]))
        sinx = np.squeeze(np.sin(x[:,4]))
        x2 = np.squeeze(x[:,2])
        x3 = np.squeeze(x[:,3])
        F[:,0,2] =  cosx
        F[:,0,3] = -sinx
        F[:,0,4] = -x2*sinx - x3*cosx
        F[:,1,2] =  sinx
        F[:,1,3] =  cosx
        F[:,1,4] =  x2*cosx - x3*sinx
        return F
    
    def B(self, x: np.ndarray, u: np.ndarray):
        n, nu, _ = u.shape
        _, nx, _ = x.shape
        B = np.zeros((n, nx, nu))
        B[:,2,0] = 1
        B[:,3,1] = 1
        B[:,4,2] = 1
        B[:,0,3] = np.cos(u[:,4,0])
        B[:,1,3] = np.sin(u[:,4,0])
        B[:,0,4] = -u[:,3,0]*np.sin(u[:,4,0])
        B[:,1,4] =  u[:,3,0]*np.cos(u[:,4,0])
        return B
        
        
    def f(self, x: np.ndarray, u: np.array) -> np.array:
        # x[:2] + T * R(x[3]) @ x[2:4]
        # x[2:4] + T * u[:2]
        # x[4] + T * x[4]
        # x[5] + T * u[3]
        u = u[:,:self._nu]
        x4 = x[:,4]
        R = ROTM2D(x4)
        x_out = np.zeros(x.shape)
        x_out[:,:2]  = x[:,:2] + self._T * R @ x[:,2:4]
        x_out[:,2:4] = x[:,2:4]
        x_out[:,4]   = x4
        return x_out + self._G @ u
    
    def fContODE(self, x: np.ndarray, u: np.ndarray):
        d = u[:,self._nu:]
        u = u[:,:self._nu,]
        d1 = d[:,1]
        x4 = x[:,4]
        R = ROTM2D(x4)
        x_out = np.zeros(x.shape)
        x_out[:,:2] =  R @ x[:,2:4]
        x_out[:,2] = u[:,0]
        x_out[:,3] = u[:,1]
        x_out[:,4] = u[:,2]
        return x_out
    
    
    
class TurnModelHolonomicPose(MotionModel):
    def __init__(self, T: float, Q: np.ndarray):
        """ Constant polar velocity and turn rate motion model
            States are [x, y, v, theta, w], [x position, y position, velocity, heading, turn rate]

        Args:
            T (float): Sampling period
            sigmaV (float): Noise description on velocity component
            sigma_Omega (float): Noise description on turn rate component
        """
        self._T = T
        self._nx = 3
        self._nd = 0
        self._nu = 3
        self._G = np.array([[T, 0, 0],
                            [0, T, 0],
                            [0, 0, T]])
        self._Q = Q
        self._state_signature = TURN_MODEL_HOLONOMIC_ANGULAR_RATE_SIGNATURE
        self._state_unit = TURN_MODEL_HOLONOMIC_ANGULAR_RATE_STATE_UNIT
        self._rad_sel = self._state_unit == "rad"
    
    @property
    def nx(self):
        return self._nx
    
    @property
    def nd(self):
        return self._nd
    
    @property
    def nu(self):
        return self._nu
    
    @property
    def Q(self):
        return self._Q
    
    @property
    def T(self) -> float:
        """ Sampling period
        """
        return self._T
    
    @property
    def state_signature(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._state_signature
    
    @property
    def rad_sel(self) -> int:
        """ Selects states that have radians as unit
        """
        return self._rad_sel
    
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        A = self.A(x,u)
        B = self.B(x,u)
        F, G = cont2discreteM(A, B, self._T)
        B_d = B[:,:,self.nu:]
        B = B[:,:,:self.nu]
        G_d = G[:,:,self.nu:]
        G = G[:,:,:self.nu]
        return A, B, np.array([]), F, G, np.array([])
    
    def A(self, x:np.ndarray, u: np.ndarray):
        n, nx, _ = x.shape
        A = np.zeros((n, nx, nx))
        return A
    
    def B(self, x: np.ndarray, u: np.ndarray):
        n, nu, _ = u.shape
        _, nx, _ = x.shape
        B = np.zeros((n, nx, nu))
        cosx = np.squeeze(np.cos(x[:,2]))
        sinx = np.squeeze(np.sin(x[:,2]))
        B[:,0,0] =  cosx
        B[:,0,1] = -sinx
        B[:,0,2] = -u[:,0]*sinx - u[:,1]*cosx
        B[:,1,0] =  sinx
        B[:,1,1] =  cosx
        B[:,1,2] =  u[:,0]*cosx - u[:,1]*sinx
        B[:,2,2] =  1
        return B
        
        
    def f(self, x: np.ndarray, u: np.array) -> np.array:
        u = u[:,:self._nu]
        x2 = x[:,2]
        R = ROTM2D(x2)
        x_out = np.zeros(x.shape)
        x_out[:,:2]  = x[:,:2] + self._T * R @ u[:,:2]
        x_out[:,2] = x[:,2] + self._T * u[:,2]
        return x_out
    
    def fContODE(self, x: np.ndarray, u: np.ndarray):
        u = u[:,:self._nu]
        x2 = x[:,2]
        R = ROTM2D(x2)
        x_out = np.zeros(x.shape)
        x_out[:,:2] =  R @ u[:,:2]
        x_out[:,2] = u[:,2]
        return x_out
    
    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    
@dataclass
class FloatingPlatformParameters:
    m: float = 0.5
    L: float = 0.225
    k: float = 0.01
    b: float = 0.001
    D: float = 0.01
    Ixx: float = 3e-6
    Iyy: float = 3e-6
    Izz: float = 1e-5
    g: float = 9.81
    angle_representation: float = "Euler"





class FloatingPlatform(MotionModel):
    
    def __init__(self, Ts: float, sigma_V: np.ndarray, parameters: FloatingPlatformParameters):
        self._T = Ts
        self._sigma_V = sigma_V
        self._par = parameters
        
        if self._par.angle_representation == "Euler":
            self._nx = FLOATING_PLATFORM_STATE_DIM_EULER
            self._state_signature = FLOATING_PLATFORM_EULER_SIGNATURE
            self._state_unit = FLOATING_PLATFORM_EULER_SIGNATURE_STATE_UNIT
            self._rad_sel = self._state_unit == "rad"
        elif self._par.angle_representation == "Quaternion":
            self._nx = FLOATING_PLATFORM_STATE_DIM_QUATERNION
            self._state_signature = np.array(["vx", "vy", "vz", "wx", "wy", "wz", "x", "y", "z", "q0", "q1", "q2", "q3"])
            
        self._nu = FLOATING_PLATFORM_INPUT_DIM
        self._I = np.diag([self._par.Ixx, self._par.Iyy, self._par.Izz])
        self._I_inv = np.linalg.inv(self._I)
        self._M_inv = np.diag([1/self._par.m, 1/self._par.m, 1/self._par.m])  
        self._G = np.array([0, 0, -self._par.m*self._par.g])[:,None]
        
    
    @property
    def Q(self) -> np.ndarray:
        """ Process noise
        """
        return self._sigma_V
    
    
    @property
    def nx(self) -> int:
        """ The size of state space
        """
        return self._nx
    
    
    @property
    def nu(self) -> int:
        """ The input size
        """
        return self._nu
    
    
    @property
    def nd(self) -> int:
        """ The disturbance size
        """
        return 0
    
    
    @property
    def state_signature(self) -> np.ndarray:
        """ The state signature
        """
        return self._state_signature
    
    
    @property
    def rad_sel(self) -> np.ndarray:
        """ Selects states that have radians as unit
        """
        return self._rad_sel
        
        
    @property
    def T(self) -> float:
        return self._T


    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """ Computes the prediction of the object from time 'k' to time 'k+1'

        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The predicted state information at time 'k+1'
        """
        # See state signature above for how velocity (v), bodyframe rotational velocity (w), position (p) and angles (Theta) and
        # quaternions (q) are indexed
        v = x[:,0:3,:]
        w = x[:,3:6,:]
        p = x[:,6:9,:]
        # u1, u2, u3, u4 = u
        # Compute matrices
        FD = -self._par.D*v
        FB = np.array([0, 0, self._par.k*np.sum(u**2)])[:,None]
        # First, compute the rotation and rotational transformation matrices, compute the angles based on angle representation
        if self._par.angle_representation == "Euler":
            Theta = x[:,9:12,:]
            R = ROTM(Theta)
            T = rotationalVelocityTransformZYX(Theta)
            dangle_dt = np.linalg.inv(T)@w
        elif self._par.angle_representation == "Quaternion":
            q = x[9:13]
            R = ROTMQuaternion(q)
            T = rotationalVelocityTransformQuaternions(w)
            dangle_dt = 1/2 * T @ q
        # Compute next 
        dp_dt = R@v
        # Compute the mixing matrix
        Tau = np.array([self._par.L*self._par.k*(u[0,0,0]**2 - u[0,2,0]**2),
                        self._par.L*self._par.k*(u[0,1,0]**2 - u[0,3,0]**2),
                        self._par.b*(u[0,0,0]**2 - u[0,1,0]**2 + u[0,2,0]**2 - u[0,3,0]**2)])[None,:,None]
        # Compute the prediction of the bodyframe translational and rotational velocity and append the position and angle prediction
        return np.concatenate([self._M_inv @ (np.linalg.inv(R) @ self._G + FD + FB),
                               self._I_inv @ (Tau - np.cross(w.flatten(), (self._I @ w).flatten())[None,:,None]),
                               dp_dt,
                               dangle_dt], axis=1)
        
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return super().linearize(x, u)

    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    
class Test(MotionModel):
    
    def __init__(self):
        self._T = 0.5
        self._sigma_V = np.array([[1, 0], [0, 1]])
        self._nx = 2
        self._nu = 1
        
    
    @property
    def Q(self) -> np.ndarray:
        """ Process noise
        """
        return self._sigma_V
    
    @property
    def nx(self) -> int:
        """ The size of state space
        """
        return self._nx
    
    @property
    def nu(self) -> int:
        """ The input size
        """
        return self._nu
    
    @property
    def T(self) -> float:
        """ Sampling period
        """
        return self._T

    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """ Computes the prediction of the object from time 'k' to time 'k+1'

        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The predicted state information at time 'k+1'
        """
        # See state signature above for how velocity (v), bodyframe rotational velocity (w), position (p) and angles (Theta) and
        # quaternions (q) are indexed
        return np.concatenate([-x[0]**2 * x[1] + x[1]**2 * u,
                               -x[1]**2 * x[0] + x[0]**2 * u])
        
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return super().linearize(x, u)
    
    # def linearize(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    #     A, B = JacobianFD(self.f, self.f(state, u), x, u)
    #     nx, nu = B.shape
    #     F, G, C, D, dt = cont2discrete((A, B, np.zeros((nx, 0)), np.zeros((0, nu))), self._Ts)
    #     return A, B, F, G
        
    
    def F(self, x: np.ndarray, u: np.ndarray[float, float]) -> np.ndarray[float, float]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information
            
        Returns:
            (np.ndarray): The [d x d] jacobian evaluated at time 'k' with the information in 'x'
        """
        A, _ = JacobianFD(self.f, self.f(x))
        # return np.array([[-self._par.D/self._par.m, ]])
        return A

    def G(self, x: np.ndarray, u: np.ndarray):
        """ Computes the Jacobian of the input ndarray at specific point in state space and input   

        Args:
            x (np.ndarray): The information at time 'k'
            u (np.ndarray): Input at time 'k'
        """
        pass
    

if __name__ == "__main__":
    pass
