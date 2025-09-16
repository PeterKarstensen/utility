from abc import ABC, abstractmethod
from typing import Tuple, List
from dataclasses import dataclass
import copy

import numpy as np
from numpy import cos, sin
from scipy.stats import chi2
from scipy.stats import multivariate_normal
from scipy.linalg import block_diag, sqrtm

from utility.utility.finiteDifference import JacobianFD
from utility.utility.geometry import wrappingPi, ROTM
from utility.utility.Structs import GaussianParam
from utility.utility.geometry import wrappingPi, subtractState
# from utility.density import GaussianDensity, normalizeLogWeights


### CONSTANTVELOCITY DEIFNES ###
CONSTANT_VELOCITY_MEAS_2D_SIGNATURE = np.array([["x"], ["y"]], dtype=str)
CONSTANT_VELOCITY_MEAS_DIM_2D = len(CONSTANT_VELOCITY_MEAS_2D_SIGNATURE)
CONSTANT_VELOCITY_MEAS_3D_SIGNATURE = np.array([["x"], ["y"], ["z"]], dtype=str)
CONSTANT_VELOCITY_MEAS_DIM_3D = len(CONSTANT_VELOCITY_MEAS_3D_SIGNATURE)

### OUTPUT UNITS ###
CONSTANT_VELOCITY_MEAS_2D_OUTPUT_UNIT = np.array(["m", "m"], dtype=str)
CONSTANT_VELOCITY_MEAS_3D_OUTPUT_UNIT = np.array(["m", "m", "m"], dtype=str)
RANGE_BEARING_OUTPUT_UNIT = np.array(["m", "rad"], dtype=str)
RANGE_AOA_DOA_OUTPUT_UNIT = np.array(["m", "rad", "rad"], dtype=str)
RANGE_OUTPUT_UNIT = np.array(["m"], dtype=str)
RANGE_OUTPUT_2UNIT = np.array(["m", "m"], dtype=str)
LINE_OUTPUT_UNIT = np.array(["m", "m", "rad"], dtype=str)

ONE_SIGMA = 0.682689492137086
TWO_SIGMA = 0.954499736103642
THREE_SIGMA = 0.997300203936740

class MeasModel(ABC):
    """ Base measurement model class
    """
    
    @property
    @abstractmethod
    def R(self) -> np.ndarray:
        """ Measurement covariance matrix
        """
        pass
    
    @property
    @abstractmethod
    def nx(self) -> int:
        """ The size of measurement space
        """
        pass
    
    @property
    @abstractmethod
    def nz(self) -> int:
        """ The size of output space
        """
        pass
    
    @property
    @abstractmethod
    def state_signature(self) -> int:
        """ The state signature of the system
        """
        pass
    
    @property
    @abstractmethod
    def output_unit(self) -> np.array:
        """ The output units. Applicable when the dealing with radians.
        """
        pass
    
    @property
    @abstractmethod
    def radian_sel(self) -> np.array:
        """ Selects the outputs with radians as units.
        """
        pass
    
    @property
    @abstractmethod
    def invertOrder(self) -> bool:
        """ Returns whether the order should be reversed, such as for the pin-hole model

        Returns:
            bool: True if it should be inverted
        """
        
    @property
    @abstractmethod
    def under_determined(self) -> bool:
        """ Returns True if the measurement model is under determined
        """
        pass
    
    @abstractmethod
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'

        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        pass
    
    @abstractmethod
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        H, D = JacobianFD(self.h, self.h(x, u, *args), x, u, self.radian_sel, *args)
        n, nx, nu = D.shape
        return H, D
    
    
    # @abstractmethod
    # def H(self, x: State) -> np.ndarray[float, float]:
    #     """ Computes the evaluation of the measurement Jacobian at a specific point in state space

    #     Args:
    #         x (State): The state information
            
    #     Returns:
    #         (np.ndarray): The [d x n] measurement Jacobian evaluated at a specific point in state space
    #     """
    #     pass
    
    
    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    

class ConstantVelocityObs(MeasModel):
    def __init__(self, sigma: float, state_signature: np.ndarray[str, str]):
        """ Constant velocity observation model, expects state space to be
            [x, y, vx, vz] in 2D case and [x, y, z, vx, vy, vz] in 3D case

        Args:
            sigma (float): Noise description
            state_signature (np.ndarray): A state signature. The model then extracts the position of the x, y and z states. It excludes
            any of them if their not part of it.
        """
        self._sigma = sigma
        self._state_signature = state_signature
        self._nx = len(state_signature)
        # Get indices of where x, y and z are in the state-vector
        state_info: np.ndarray = state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        # Check whether it is 2D or 3D
        state_present = state_info.any(axis=1)
        # Define output unit 
        if np.sum(state_present) == 2:
            self._output_unit = CONSTANT_VELOCITY_MEAS_2D_OUTPUT_UNIT
        else:
            self._output_unit = CONSTANT_VELOCITY_MEAS_3D_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Form measurement array
        self._H_m = np.array(state_info[state_present].astype(int))
        self._nz, _ = self._H_m.shape
        self._R: np.array = np.power(sigma, 2) * np.eye(self._nz)
        self._under_determined = False
        
    
    @property
    def nx(self):
        return self._nx

    @property
    def nz(self):
        return self._nz
    
    @property
    def invertOrder(self) -> bool:
        return False
    
    @property
    def R(self):
        return self._R
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
            
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        return self._H_m @ x
    
    def hm1(self, z: np.ndarray) -> np.ndarray:
        return z
    
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        n, nx, _ = x.shape
        return np.tile(self._H_m, (n,1,1)), np.array([])
    
    # def H(self, state: State) -> np.array:
    #     return self._H_m
    
    
    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
    
    
class CameraPlanarGround(MeasModel):
    def __init__(self, K: np.ndarray, Ktilde: np.ndarray, state: np.ndarray, sigma_r_cam: float, state_signature: np.array) -> None:
        """ A pinhole measurement model for a camera. The measurement model assumes that all detections in the image plane can be
        mapped to the 0 z-coordinate plane 

        Args:
            K (np.array): The intrinsic camera array
            ROT (np.array): The rotation of the camera coordinate system around the focal point
            t (np.array): The position of the focal point. A translation of the camera coordinate system from the origin of the world
            reference frame
            R (np.array): The measurement noise array in the image plane of [d x d] size 
            state_signature (np.array): The state space
        """
        self._nz = 2
        self._state_signature = state_signature
        self._nx = len(state_signature)
        self._K = K
        self._Ktilde = Ktilde 
        # Compute rotation matrix
        self._determineCameraMatrix(state)
        # Compute camera matrix
        self._P = (self._K @ self._ROT[0])
        self._Pi = np.linalg.inv(self._P)
        self._t = state[:,:3,:]
        self._sigma = sigma_r_cam
        self._R = sigma_r_cam**2 * np.eye(self._nz)
        
        # Variable for determining whether or not we measure on 0 z-coordinate plane
        self._append_zero_z = False
        state_info: np.ndarray = state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        # Define unit of output
        self._output_unit = CONSTANT_VELOCITY_MEAS_2D_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Check whether it is 2D or 3D
        state_present = state_info.any(axis=1)
        self._append_zero_z = not state_present[2]
        self._get_coordinates = state_info.any(axis=0)
        if not state_present[2]:
            self._append_zero_z = True
            
        self._under_determined = False
        
    def update(self, state: np.ndarray) -> None:
        """ Update the matrices used to map a 3D point to the image plane 

        Args:
            K (np.array): The intrinsic camera array
            ROT (np.array): The rotation of the camera coordinate system around the focal point
            t (np.array): The position of the focal point. A translation of the camera coordinate system from the origin of the world
            reference frame
        """
        # Update rotation matrix
        self._ROT = self._determineROTM(state[:,3:6,:])
        self._t = state[:,:3,:]
        self._P = (self._K @ self._ROT)[0]
        self._Pi = np.linalg.inv(self._P)
    
    @property
    def R(self) -> np.array:
        return self._R
    
    @property
    def nx(self) -> int:
        return self._nx
    
    @property
    def nz(self) -> int:
        return self._nz
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def invertOrder(self) -> bool:
        return True
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
    
    def _determineROTM(self, orientation: np.ndarray[float, float]) -> None:
        """ Determines the current rotation array. To be called each time

        Args:
            orientation (np.ndarray[float, float]): The current rotation of the camera
        """
        return ROTM(orientation)
    
    def _determineCameraMatrix(self, state: GaussianParam) -> None:
        """ Determines the camera array P. It will first determine the rotation array and then compute the camera array

        Args:
            state (State): The pose of the camera
        """
        self._ROT = self._determineROTM(state[:,3:6,:])
        self._P = (self._K @ self._ROT[0])
        # self._P = self._Ktilde @ np.block([[self._ROT,       -self._ROT@state[:,:3,:]],
        #                                    [np.zeros((1, 3)), 1              ]])
    
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.array:
        """ Computes the pixel coordinates
        
        xtilde = KR(xw - xo)1/l = Pd/l
        
        Where [xw] is the coordinate in the world reference frame and [xo] is the focal point, i.e. the camera coordinates here denoted
        as [self._t]
        The homogenenous coordinates are, i.e. the constant [l] disappears
        
        xs = [p1d/p3d, p2d/p3d, 1]

        Args:
            x (np.ndarray): The state information at xw

        Returns:
            np.array: The pixel coordinates
        """
        # The view-point state
        vp_state = args[0]
        n, _, _ = vp_state.shape
        # Append fixed states to form R3-SO2 states
        z, roll, pitch = args[1:]
        x = np.concatenate((x[:,:2,:], np.array([z])[None,:,None], np.array([roll])[None,:,None], np.array([pitch])[None,:,None], -x[:,3,None]), axis=1)
        # Compute rotation
        self._determineCameraMatrix(x)
        if self._append_zero_z:
            vp_state = np.concatenate((vp_state, np.zeros((n, 1, 1))), axis=1)
        xtilde = self._P @ (vp_state - x[:,:3,:])
        xs = xtilde/xtilde[:,2,:]
        return xs[:,0:2,:]
    
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        return super().linearize(x, u, *args)
    
    def H(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray[float, float]:
        """ Computes the evaluation of the measurement Jacobian at a specific point in state space. See the measurement function h(state)
        The Jacobian is derived with the help of a symbolic toolbox.

        Args:
            x (np.ndarray): The state information
            
        Returns:
            (np.array): The [d x n] measurement Jacobian evaluated at a specific point in state space
        """
        x = x[self._get_coordinates]
        if self._append_zero_z:
            x = np.concatenate((x, np.array([0])))
        d = x - self._t
        Pd = self._P @ d
        Pd0 = Pd[0]
        Pd1 = Pd[1]
        Pd2 = Pd[2]
        return np.array([[self._P[2,0]*Pd0/np.power(Pd2, 2)-self._P[0,0]/Pd2, self._P[2,1]*Pd0/np.power(Pd2, 2)-self._P[0,1]/Pd2, 0, 0],
                          [self._P[2,0]*Pd1/np.power(Pd2, 2)-self._P[1,0]/Pd2, self._P[2,1]*Pd1/np.power(Pd2, 2)-self._P[1,1]/Pd2, 0, 0]])
    
    def Hinv(self, x: np.ndarray, n:int) -> np.ndarray[float, float]:
        """ Computes the Jacobian of the function that maps from the image plane to the world frame and evaluates it at [state].
        The function is 
        
        xw = (KR)^{-1}*xs*l + xo
        
        Where xs is [state] and l is determined by setting the last equation to zero, since the image plane maps onto the 0 z-coordinate
        plane. xo is the focal point 
        
        Args:
            x (np.ndarray): The state information
            
        Returns:
            (np.array): The [d x n] measurement Jacobian evaluated at a specific point in state space
        """
        Pixs = self._Pi @ np.concatenate((x[0:2,:], np.ones((1,n))))
        Pixs0 = Pixs[0,:]
        Pixs1 = Pixs[1,:]
        Pixs2 = Pixs[2,:]
        temp = np.zeros((n, 2, 2))
        # return self._t[2,0] * np.array([[self._Pi[2,0]*Pixs0/np.power(Pixs2, 2)-self._Pi[0,0]/Pixs2, self._Pi[2,1]*Pixs0/np.power(Pixs2, 2)-self._Pi[0,1]/Pixs2, self._P[2,2]*Pixs0/np.power(Pixs2, 2)-self._P[0,2]/Pixs2],
        #                                  [self._Pi[2,0]*Pixs1/np.power(Pixs2, 2)-self._Pi[1,0]/Pixs2, self._Pi[2,1]*Pixs1/np.power(Pixs2, 2)-self._Pi[1,1]/Pixs2, self._P[2,2]*Pixs1/np.power(Pixs2, 2)-self._P[1,2]/Pixs2]])
        # return self._t[2] * np.array([[self._Pi[2,0]*Pixs0/np.power(Pixs2, 2)-self._Pi[0,0]/Pixs2, self._Pi[2,1]*Pixs0/np.power(Pixs2, 2)-self._Pi[0,1]/Pixs2],
        #                                 [self._Pi[2,0]*Pixs1/np.power(Pixs2, 2)-self._Pi[1,0]/Pixs2, self._Pi[2,1]*Pixs1/np.power(Pixs2, 2)-self._Pi[1,1]/Pixs2]])
        temp[:,0,0] = self._Pi[2,0]*Pixs0/np.power(Pixs2, 2)-self._Pi[0,0]/Pixs2
        temp[:,0,1] = self._Pi[2,1]*Pixs0/np.power(Pixs2, 2)-self._Pi[0,1]/Pixs2
        temp[:,1,0] = self._Pi[2,0]*Pixs1/np.power(Pixs2, 2)-self._Pi[1,0]/Pixs2
        temp[:,1,1] = self._Pi[2,1]*Pixs1/np.power(Pixs2, 2)-self._Pi[1,1]/Pixs2
        return self._t[2] * temp
        

### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###

class RangeBearing(MeasModel):
    
    def __init__(self, pos: np.ndarray, heading: float, sigma_r: float, sigma_b: float, state_signature: np.ndarray):
        # Store noise info
        self._sigma_r = sigma_r
        self._sigma_b = sigma_b
        # For post mortem analysis
        self._sigma = "sigma_r_" + str(self._sigma_r) + "_sigma_b_" + str(self._sigma_b)
        # Store position
        self._pos = pos
        self._heading = heading
        # Define output unit
        self._output_unit = RANGE_BEARING_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        state_info: np.ndarray = state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constanst
        self._nx = len(state_signature)
        self._nz = 2
        self._R: np.ndarray = np.array([[np.power(self._sigma_r, 2), 0],
                                        [0, np.power(self._sigma_b, 2)]])
        
    @property
    def nx(self) -> int:
        return self._nx
    
    @property
    def nz(self) -> int:
        return self._nz

    @property
    def invertOrder(self) -> bool:
        return False
    
    @property
    def R(self) -> np.ndarray:
        return self._R
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
    
    def update(self, pos: np.ndarray, heading: np.ndarray):
        self._pos = pos.copy()
        self._heading = heading
        
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        x = x[:,self._get_coordinates]
        return np.concatenate((self.rangeMeas(x),self.bearingMeas(x)), axis=1)
    
    def hm1(self, z: np.ndarray):
        return np.concatenate(((self._pos[0] + z[:,0]*np.cos(z[:,1]))[:,None], (self._pos[1] + z[:,0]*np.sin(z[:,1]))[:,None]),axis=1)
    
    def linearize(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.H(x), np.array([])
    
    def H(self, x: np.ndarray) -> np.ndarray:
        x_temp = x[:,self._get_coordinates]
        n, _, _ = x_temp.shape
        H = np.zeros((n, self._nz, self._nx))
        # TODO: Hard coding in terms of the measurement vector
        H[:, 0, 0] = (x_temp[:,0,0] - self._pos[0])/(self.rangeMeas(x_temp).flatten())
        H[:, 0, 1] = (x_temp[:,1,0] - self._pos[1])/(self.rangeMeas(x_temp).flatten())
        H[:, 1, 0] = -(x_temp[:,1,0] - self._pos[1])/(np.power(self.rangeMeas(x_temp), 2).flatten())
        H[:, 1, 1] = (x_temp[:,0,0] - self._pos[0])/(np.power(self.rangeMeas(x_temp), 2).flatten())
        # H[:,:, self._get_coordinates] = np.array([
        #     [ (x_temp[0,:] - self._pos[0])/self.rangeMeas(x_temp), (x_temp[1,:] - self._pos[1])/self.rangeMeas(x_temp)],
        #     [-(x_temp[1,:] - self._pos[1])/np.power(self.rangeMeas(x_temp), 2), (x_temp[0,:] - self._pos[0])/np.power(self.rangeMeas(x_temp), 2)]
        # ])
        return H
        
    def rangeMeas(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x - self._pos, axis=1, keepdims=True)
    
    def bearingMeas(self, x: np.ndarray) -> np.ndarray:
        return np.arctan2(x[:,1] - self._pos[1], x[:,0] - self._pos[0])[:,None,:]
        # return np.arctan2(x[1] - self._pos[1], x[0] - self._pos[0]) + self._heading
        
        
     
    
    
    
    
    
    
    
    
class mmWaveScatter(MeasModel):
    """ Base measurement model class
    """
    def __init__(self, BS_pos: np.ndarray, sigma_tau: float, sigma_phi: float, sigma_theta: float, state_signature: np.ndarray):
        # Store noise info
        self.sigma_t = sigma_tau
        self.sigma_p = sigma_phi
        self.sigma_th = sigma_theta
        self._R = np.diag([self.sigma_t, self.sigma_p, self.sigma_th])**2
        # Store base-station position
        self.BS_pos = BS_pos
        # Define output unit
        self._output_unit = RANGE_OUTPUT_2UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        state_info: np.ndarray = state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constants
        self._nx = len(state_signature)
        self._nz = 2
        
        
    @property
    def R(self) -> np.ndarray:
        """ Measurement covariance matrix
        """
        return self._R
    
    @property
    def nx(self) -> int:
        """ The size of measurement space
        """
        return self._nx
    
    @property
    def nz(self) -> int:
        """ The size of output space
        """
        return self._nz
    
    @property
    def state_signature(self) -> int:
        """ The state signature of the system
        """
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        """ The output units. Applicable when the dealing with radians.
        """
        return self._output_unit
    
    @property
    def radian_sel(self) -> np.array:
        """ Selects the outputs with radians as units.
        """
        return self._radian_sel
    
    @property
    def invertOrder(self) -> bool:
        """ Returns whether the order should be reversed, such as for the pin-hole model

        Returns:
            bool: True if it should be inverted
        """
        return False
        
    @property
    def under_determined(self) -> bool:
        """ Returns True if the measurement model is under determined
        """
        return False
    
    # def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
    #     """ Computes the measurement of state x at time 'k'
    #     Args:
    #         x (np.ndarray): The information of the state at time 'k'
    #         u (np.ndarray): The input at time 'k'
            
    #     Returns:
    #         (np.ndarray): The measurement of state x 
    #     """
    #     _, n = x.shape
    #     z = x[:3,:]
    #     s = x[3:,:]
    #     BS = args[0]
    #     xVA = np.zeros((2,n))
    #     xVA[0,:] = s[0,:] + z[0,:]*np.cos(z[2,:])
    #     xVA[1,:] = s[1,:] + z[0,:]*np.sin(z[2,:])
    #     u = (BS[:,None]-xVA)/np.linalg.norm(BS[:,None]-xVA,axis=0)
    #     f = 1/2*(BS[:,None]+xVA)
    #     temp = s[:2,:] - xVA
    #     return  xVA + np.sum((f - xVA)*u, axis=0)/np.sum(temp*u, axis=0)*temp
    
     
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.h, self.h(x, u, *args), x, u, self.radian_sel, *args)
        return H, D
    
    def hToLine(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'
        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        _, n = x.shape
        p = np.zeros((3,n))
        z = x[:3,:]
        s = x[3:,:]
        BS = args[0]
        xVA = np.zeros((2,n))
        xVA[0,:] = s[0,:] + z[0,:]*np.cos(z[2,:])
        xVA[1,:] = s[1,:] + z[0,:]*np.sin(z[2,:])
        u = (BS[:,None]-xVA)/np.linalg.norm(BS[:,None]-xVA,axis=0)
        f = 1/2*(BS[:,None]+xVA)
        temp = s[:2,:] - xVA
        p[:2,:] = xVA + np.sum((f - xVA)*u, axis=0)/np.sum(temp*u, axis=0)*temp
        p[2,:] = 1/2*(z[1,:] + z[2,:] - np.pi) 
        return p
    
    
    def linearizeToLine(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.hToLine, self.hToLine(x, u, *args), x, u, np.array([False,False,True], dtype=bool), *args)
        return H, D
    
    
    def predictedLikelihood(self, z:np.ndarray, z_pred: np.ndarray, S: np.ndarray, idx: np.ndarray, rad_sel: np.ndarray, *args):
        nz, n = z_pred.shape
        _, u_idx, cnt = np.unique(idx, return_index=True, return_counts=True)
        pred_likeli = np.zeros(n)
        for i in range(len(u_idx)):
            z_diff = subtractState(z[:,u_idx[i]:u_idx[i]+cnt[i]], z_pred[:,u_idx[i],None], rad_sel)
            pred_likeli[u_idx[i]:u_idx[i]+cnt[i]] = np.log(multivariate_normal.pdf(x=z_diff.T, mean=np.zeros(nz), cov=S[u_idx[i],:,:])) 
        return pred_likeli
    
    def computePredictedPriorParameters(self, state_pred: GaussianParam, meas: np.ndarray, UE: np.ndarray, *args: List) \
                -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ Computes the predicted prior parameters, z_hat and S

        Args:
            state_pred (State): The prior state information
            meas_model (MeasModel): The measurement model

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: z_hat, S, H 
        """
        BS = args[0]
        c = args[1]
        #TODO: Compute also the angle of the new line
        # Assumes that the arrays are prepared such that each second element will correspond to a scatter evolving into a line
        nx, n = state_pred.x.shape
        nz, _ = meas.shape
        # Make the index list to load the hypothesis whether a scatter point remains a point or evolves into a line,
        # each second entry is assumed to be a transistion from a scatter point to a line
        idx_remain_sc = np.arange(0, n, 2)
        z_hat = np.zeros((3, n))
        K = np.zeros((n, 3, nz))
        S = np.zeros((n, 3, 3))
        S_inv = np.zeros((n, 3, 3))
        # Linearize 
        z_hat, K[:,:2,:], S, S_inv = \
            self.curbarturePredictedParameters(state_pred, UE, BS, c)
        return z_hat, K, S, S_inv
    
    def update(self, state: GaussianParam, z_pred: np.ndarray, S_inv: np.ndarray) -> GaussianParam:
        nx, n = state.x.shape
        state_upd = GaussianParam(np.zeros((nx,n)), np.zeros((n,nx,nx)))
        K = state.P[:,:2,:2] @ S_inv
        state_upd.P[:,:2,:2] = state.P[:,:2,:2] - K @ state.P[:,:2,:2]
        state_upd.x[:2,:] = state.x[:2,:] + np.squeeze((K @ np.transpose((z_pred[:2,:] - state.x[:2,:]).T[:,None], axes=[0,2,1])), axis=2).T
        return state_upd
    
    def curbarturePredictedParameters(self, state: GaussianParam, UE: np.ndarray, BS: np.ndarray, c: float):
        n_D = 2
        zeta = np.sqrt(n_D)*np.concatenate((np.eye(n_D), -np.eye(n_D)), axis=1)
        n, nx, _ = state.P.shape
        factor_P = np.zeros((n, nx-1, nx-1))
        z_hat = np.zeros((3, n))
        K = np.zeros((n, nx-1, 3))
        S = np.zeros((n, 3, 3))
        S_inv = np.zeros((n, 3, 3))
        for i in range(n):
            factor_P[i] = sqrtm(state.P[i,:2,:2])
            xx = np.zeros((2, 2*n_D))
            Z = np.zeros((3, 2*n_D))
            for j in range(2*n_D):
                xx[:,j] = state.x[:2,i] + factor_P[i] @ zeta[:,j]
                Z[:,j:j+1] = self.h(UE, BS, xx[:,j,None], c)
            z_hat[:,i] = np.mean(Z, axis=1)
            xijk = np.mean(xx, axis=1)
            ZZ = Z @ Z.T
            S[i] = ZZ/(2*n_D) - z_hat[:,i,None] @ z_hat[:,i,None].T + self.R
            S_inv[i] = np.linalg.inv(S[i])
            P_cross = (xx @ Z.T)/(2*n_D) - xijk[:,None] @ z_hat[:,i,None].T
            K[i] = P_cross @ S_inv[i]
        return z_hat, K, S, S_inv
    
    def curbartureUpdate(self, state: GaussianParam, z: np.ndarray, z_hat: np.ndarray, K: np.ndarray, S: np.ndarray):
        n, _ = state.x.shape
        state_return: GaussianParam = GaussianParam(np.zeros(state.x.shape), np.zeros(state.P.shape), state.opt_info)
        state_return.x = state.x + np.squeeze(K @ (z - z_hat).T[:,:,None], axis=2).T
        state_return.P = state.P - K @ S @ np.transpose(K, axes=[0,2,1])
        return state_return
        
    
    def hsc(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'
        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        _, n = x.shape
        z = x[6:8,:]
        x = x[:2,:]
        return np.linalg.norm(x-z, axis=0, keepdims=True)
    
    def linearizesc(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.hsc, self.hsc(x, u, *args), x, u, np.array([False], dtype=bool), *args)
        return H, D
    
    
    def hscToLine(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'
        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        _, n = x.shape
        s = x[9:,:]
        z_hat = x[6:8,:]
        z = x[3:6,:]
        x = x[:2,:]
        # Fetch sampling frequency
        T_s = args[2]
        # Compute velocity scaling with the distance to the reflection point
        dUE = np.linalg.norm(s[:2,:]-z_hat, axis=0, keepdims=True)
        v = T_s*(z[0,:]-dUE)/z[0,:]*s[2,:] * np.array([cos(s[3,:]), sin(s[3,:])])
        # Compute the normalized direction to the new measurement and the 
        r = z_hat - x
        dr = np.linalg.norm(r, axis=0, keepdims=True)
        rn = r/dr
        # Get scaling of projection of velocity vector to determine how likelily the point traveled
        tv = np.sum(v * rn, axis=0)
        p_proj = x + tv*rn
        p_return = np.zeros((2,n))
        e = p_proj - z_hat[:2,:]
        p_return[0,:] = np.linalg.norm(e, axis=0, keepdims=True)
        p_return[1,:] = np.arctan2(e[1], e[0])
        return p_return
    
    def linearizescToLine(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.hscToLine, self.hscToLine(x, u, *args), x, u, np.array([False, True], dtype=bool), *args)
        return H, D
    
    
    
    def h(self, UE: np.ndarray, BS: np.ndarray, sc: np.ndarray, c: float):
        toa = self._getTOA(UE, BS, sc, c)
        aod = self._getAOD(UE, BS, sc)
        aoa = self._getAOA(UE, sc)
        return np.array([toa, np.squeeze(aod), np.squeeze(aoa)])[:,None]
    
    def _getAOA(self, x: np.ndarray, sc: np.ndarray) -> float:
        return np.arctan2(sc[1,:]-x[1], sc[0,:]-x[0])#-x[3,:]
    
    def _getAOD(self, x: np.ndarray, BS: np.ndarray, sc: np.ndarray) -> Tuple[np.ndarray, float]:
        """_summary_

        Args:
            VA (np.ndarray): _description_
            BS (np.ndarray): _description_

        Returns:
            _type_: _description_
        """
        return np.arctan2(sc[1,:]-BS[1], sc[0,:]-BS[0])

    def _getTOA(self, x: np.ndarray, BS: np.ndarray, sc: np.ndarray, C: float) -> float:
        return (np.linalg.norm(sc-x[0:2,:]) + np.linalg.norm(x[0:2,:]-BS[:,None]))/C
    
    def h_getSpecularReflection(self, UE: np.ndarray, BS: np.ndarray, VA: np.ndarray):
        f = (VA + BS)/2
        u = (BS - VA)/np.linalg.norm(BS-VA)
        return VA + np.vdot(f-VA, u)/np.vdot(UE-VA,u)*(UE - VA)
    
    
    
    
    
    
    
    
    
class mmWaveLine(mmWaveScatter):
    """ Base measurement model class
    """
    def __init__(self, BS_pos: np.ndarray, sigma_tau: float, sigma_phi: float, sigma_theta: float, state_signature: np.ndarray):
        # Store noise info
        self.sigma_t = sigma_tau
        self.sigma_p = sigma_phi
        self.sigma_th = sigma_theta
        self._R = np.diag([self.sigma_t, self.sigma_p, self.sigma_th])**2
        # Store base-station position
        self.BS_pos = BS_pos
        # Define output unit
        self._output_unit = LINE_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        state_info: np.ndarray = state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constants
        self._nx = len(state_signature)
        self._nz = 2
    
    
    # def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
    #     """ Computes the measurement of state x at time 'k'
    #     Args:
    #         x (np.ndarray): The information of the state at time 'k'
    #         u (np.ndarray): The input at time 'k'
            
    #     Returns:
    #         (np.ndarray): The measurement of state x 
    #     """
    #     _, n = x.shape
    #     p = np.zeros((3,n))
    #     z = x[:3,:]
    #     s = x[3:,:]
    #     BS = args[0]
    #     xVA = np.zeros((2,n))
    #     xVA[0,:] = s[0,:] + z[0,:]*np.cos(z[2,:])
    #     xVA[1,:] = s[1,:] + z[0,:]*np.sin(z[2,:])
    #     u = (BS[:,None]-xVA)/np.linalg.norm(BS[:,None]-xVA,axis=0)
    #     f = 1/2*(BS[:,None]+xVA)
    #     temp = s[:2,:] - xVA
    #     p[:2,:] = xVA + np.sum((f - xVA)*u, axis=0)/np.sum(temp*u, axis=0)*temp
    #     p[2,:] = 1/2*(z[1,:] + z[2,:] - np.pi) 
    #     return p
    
    def h_line(self, state: GaussianParam, tau: float, BS: np.ndarray, UE: np.ndarray, c):
        x = state.x[:2,:] + tau * np.array([np.cos(state.x[2,:]), np.sin(state.x[2,:])])
        return self.h(UE, BS, x, c)
    
    def _projectReflectionOnLine(self, state: GaussianParam, refl: np.ndarray):
        r = np.array([np.cos(state.x[2,:]), np.sin(state.x[2,:])])
        r_temp = np.transpose(r.T[:,None,:], axes=[0,2,1])
        val_temp = (r_temp @ np.transpose(r_temp, axes=[0,2,1])) @ np.transpose((refl.x[:2,:] - state.x[:2,:]).T[:,None,:], axes=[0,2,1]) + np.transpose(state.x[:2,:].T[:,None,:], axes=[0,2,1])
        return np.squeeze(val_temp, axis=2).T
        # return state.x[:2,:] + np.vdot((refl.x[2:,:] - state.x[:2,:]), r) * r
        
    
    def curbartureEval(self, x: np.ndarray, z: np.ndarray, s: np.ndarray, *args: List):
        BS = args[0]
        xVA = np.array([x[0] + z[0]*np.cos(z[2]),
                        x[1] + z[0]*np.sin(z[2])])
        u = (BS-xVA)/np.linalg.norm(BS-xVA)
        f = 1/2*(BS+xVA)
        return  xVA + np.vdot(f - xVA, u)/np.vdot(x[0:2] - xVA, u)*(x[0:2] - xVA)
    
    def curbartureTransform(self, UE: np.ndarray, z: np.ndarray, *args: List):
        _, nz = z.shape
        n_D = 3
        BS = args[0]
        c = args[1]
        zeta = np.sqrt(n_D)*np.concatenate((np.eye(n_D), -np.eye(n_D)), axis=1)
        C = np.linalg.inv(self.R)
        factor_R = sqrtm(self.R)
        rad_sel = np.array([0, 1, 1], dtype=bool)
        XX = np.zeros((nz, 3,3))
        xx = np.zeros((nz, 2, 2*n_D))
        Z = np.zeros((nz, 3, 2*n_D))
        for j in range(nz):
            Z[j] = factor_R @ zeta + z[:,j,None]
            for i in range(2*n_D):
                x_0 = self.curbartureEval(UE, Z[j,:,i,None], *args)
                f_eval = self.h(UE, BS, x_0, c)
                A = self.JacobianFD(self.h, f_eval, UE, np.array([0, 1, 1], dtype=bool), BS, x_0, c)[0]
                Gx = np.zeros((0))
                Gx = np.append(Gx, subtractState(f_eval, Z[j,:,i,None], rad_sel).T @ C @ subtractState(f_eval, Z[j,:,i,None], rad_sel))
                Gx = np.append(Gx, Gx[0]+1)
                x_stack = np.zeros((2,0))
                x_stack = np.concatenate((x_stack, x_0), axis=1)
                iter = 0
                alpha = 0.2
                while iter==0 or (Gx[iter+1] < Gx[iter]):
                    iter += 1
                    if alpha + .2 <= 1:
                        alpha += .2
                    K = np.linalg.inv(A.T @ C @ A + A.T @ C.T @ A)
                    B = - A @ x_0 + f_eval - Z[j,:,i,None]
                    BM_hat = K @ (-A.T @ C @ B - A.T @ C.T @ B)
                    x_stack = np.concatenate((x_stack, ((1-alpha)*x_0 + alpha*BM_hat)), axis=1)
                    x_0 = x_stack[:, iter, None]
                    f_eval = self.h(UE, BS, x_0, c)
                    A = self.JacobianFD(self.h, f_eval, UE, np.array([0, 1, 1], dtype=bool), BS, x_0, c)[0]
                    Gx = np.append(Gx, subtractState(f_eval, Z[j,:,i,None], rad_sel).T @ C @ subtractState(f_eval, Z[j,:,i,None], rad_sel))
                xx[j,:,i] = x_stack[:, iter-1]
        x_return = np.mean(xx, axis=2, keepdims=True)
        XX = xx @ np.transpose(xx, axes=[0,2,1])
        P = XX/(2*n_D) - x_return @ np.transpose(x_return, axes=[0,2,1])
        P_temp = np.zeros((nz,3,3))
        for i in range(nz):
            P[i] = np.diag(np.diag(P[i]))
            P_temp[i,:2,:2] = P[i]
        return GaussianParam(np.concatenate((np.squeeze(x_return, axis=2).T, np.zeros((1,nz))), axis=0), P_temp)
    
    
    def curbarturePredictedParameters(self, state: GaussianParam, UE: np.ndarray, BS: np.ndarray, c: float):
        n_D = 3
        zeta = np.sqrt(n_D)*np.concatenate((np.eye(n_D), -np.eye(n_D)), axis=1)
        n, nx, _ = state.P.shape
        factor_P = np.zeros((n, nx, nx))
        z_hat = np.zeros((3, n))
        K = np.zeros((n, nx, 3))
        S = np.zeros((n, 3, 3))
        S_inv = np.zeros((n, 3, 3))
        for i in range(n):
            factor_P[i] = sqrtm(state.P[i,:,:])
            xx = np.zeros((3, 2*n_D))
            Z = np.zeros((3, 2*n_D))
            for j in range(2*n_D):
                xx[:,j] = state.x[:,i] + factor_P[i] @ zeta[:,j]
                Z[:,j:j+1] = self.h(UE, BS, xx[:2,j,None], c)
            z_hat[:,i] = np.mean(Z, axis=1)
            xijk = np.mean(xx, axis=1)
            ZZ = Z @ Z.T
            S[i] = ZZ/(2*n_D) - z_hat[:,i,None] @ z_hat[:,i,None].T + self.R
            S_inv[i] = np.linalg.inv(S[i])
            P_cross = (xx @ Z.T)/(2*n_D) - xijk[:,None] @ z_hat[:,i,None].T
            K[i] = P_cross @ S_inv[i]
        return z_hat, K, S, S_inv
    
    
    def computePredictedPriorParameters(self, state_pred: GaussianParam, meas: np.ndarray, UE: np.ndarray, *args: List) \
                -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ Computes the predicted prior parameters, z_hat and S

        Args:
            state_pred (State): The prior state information
            meas_model (MeasModel): The measurement model

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: z_hat, S, H 
        """
        # 1. Determine the value of tau, that extends the line to where the reflection occurs
        # 2. Use this value of tau in the computation of the curbarture points
        BS = args[0]
        c = args[1]
        reflection_points = self.curbartureTransform(UE, meas, *args)
        projected_points = self._projectReflectionOnLine(state_pred, reflection_points)
        state_pred_temp = copy.deepcopy(state_pred)
        state_pred_temp.x[:2,:] = projected_points
        #TODO: Compute also the angle of the new line
        # Assumes that the arrays are prepared such that each second element will correspond to a scatter evolving into a line
        nx, n = state_pred.x.shape
        nz, _ = meas.shape
        z_hat = np.zeros((3, n))
        K = np.zeros((n, 3, nz))
        S = np.zeros((n, 3, 3))
        S_inv = np.zeros((n, 3, 3))
        # Linearize 
        z_hat, K, S, S_inv = \
            self.curbarturePredictedParameters(state_pred_temp, UE, BS, c)
        return z_hat, K, S, S_inv

    
    def linearizesc(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.hsc, self.hsc(x, u, *args), x, u, np.array([False, True],dtype=bool), *args)
        return H, D
    
    # def linearizescInit(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
    #     """ Computes evaluation of the Jacobian of the motion model at specific point in state space

    #     Args:
    #         x (np.ndarray): The state information
    #         u (np.ndarray): The input information

    #     Returns:
    #         np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
    #     """
    #     nx, n = x.shape
    #     H, D = JacobianFD(self.hscInit, self.hscInit(x, u, *args), x, u, np.array([False],dtype=bool), *args)
    #     return H, D
    
    def hsc(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'
        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        _, n = x.shape
        z = x[3:,:]
        x = x[:3,:]
        xneg_end = args[2]
        xpos_end = args[3]
        r = np.array([np.cos(x[2,:]), np.sin(x[2,:])])
        tneg = np.sum((xneg_end-x[:2,:]) * r, axis=0)
        tpos = np.sum((xpos_end-x[:2,:]) * r, axis=0)
        tsc = np.sum((z[:2,:]-x[:2,:]) * r, axis=0)
        tsc[tsc>tpos] = tpos[tsc>tpos]
        tsc[tsc<tneg] = tneg[tsc<tneg] 
        p_return = np.zeros((2,n))
        p_proj = x[:2,:] + tsc * r
        p_return[0,:] = np.linalg.norm(p_proj-z[:2,:], axis=0, keepdims=True)
        p_return[1,:] = z[2,:]
        return p_return
    
    
    # def computePredictedPriorParameters(self, state_pred: GaussianParam, meas: np.ndarray, s: np.ndarray, P: np.ndarray, neg_end: np.ndarray, pos_end: np.ndarray, *args: List) \
    #             -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    #     """ Computes the predicted prior parameters, z_hat and S

    #     Args:
    #         state_pred (State): The prior state information
    #         meas_model (MeasModel): The measurement model

    #     Returns:
    #         Tuple[np.ndarray, np.ndarray, np.ndarray]: z_hat, S, H 
    #     """
    #     _, n = state_pred.x.shape
    #     x = np.concatenate((meas, s))
    #     # Line init = True
    #     z_hat_likelihood = np.zeros((2,n))
    #     H_likelihood = np.zeros((n,2,6))
    #     S_likelihood = np.zeros((n,2,2))
    #     S_likelihood_inv = np.zeros((n,2,2))
    #     H, _ = self.linearize(x, np.zeros((0, 0)), *args)
    #     Rp_temp = np.zeros((n, 3, 3))
    #     for i in range(n):
    #         Rp_temp[i,:,:] = H[i,:,:] @ block_diag(state_pred.P[i,:,:], self.R, P[i,:,:]) @ H[i,:,:].T
    #     S = state_pred.P + Rp_temp
    #     S_inv = np.linalg.inv(S)
    #     # S = (S + S.T)/2
    #     z_hat = self.h(x, np.zeros((0,0)), *args)
    #     ### POST INIT ###
    #     args1 = list(args)
    #     args1.append(neg_end)
    #     args1.append(pos_end)
    #     z_temp = np.concatenate((state_pred.x, z_hat))
    #     z_hat_likelihood = self.hsc(z_temp, np.zeros((0,0)), *tuple(args1))
    #     H_likelihood, _ = self.linearizesc(z_temp, np.zeros((0,0)), *tuple(args1))
    #     S_likelihood_temp = np.zeros((n, 2, 2))
    #     H_temp = H_likelihood
    #     stateP_temp = state_pred.P
    #     Rp_temp_temp = Rp_temp
    #     for i in range(n):
    #         S_likelihood_temp[i,:,:] = H_temp[i,:,:] @ block_diag(stateP_temp[i,:,:], Rp_temp_temp[i,:,:])  @ H_temp[i,:,:].T
    #     S_likelihood = S_likelihood_temp
    #     S_likelihood_inv = np.linalg.inv(S_likelihood)
    #     return z_hat, S, S_inv, H, z_hat_likelihood, S_likelihood, S_likelihood_inv, H_likelihood
    
    
    def ellipsoidalGating(self, meas: np.ndarray, gating_size: float, z_pred: np.ndarray,
                          S_inv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # All an effort to convert z_diff to have the correct dimensions according to S_inv \in [n, nz, nz], where z_diff \in [nz, n]
        d_squared = (np.transpose(z_pred.T[:,:,None], axes=(0,2,1)) @ (S_inv @ z_pred.T[:,:,None])).flatten()
        meas_in_gate = d_squared <= gating_size
        z_in_gate = meas[:, meas_in_gate]
        return z_in_gate, meas_in_gate
    
    
    def predictedLikelihood(self, z:np.ndarray, z_pred: np.ndarray, S: np.ndarray, idx: np.ndarray, rad_sel: np.ndarray, *args):
        nz, n = z_pred.shape
        _, u_idx, cnt = np.unique(idx, return_index=True, return_counts=True)
        pred_likeli = np.zeros(n)
        for i in range(len(u_idx)):
            z_diff = subtractState(z[:,u_idx[i]:u_idx[i]+cnt[i]], z_pred[:,u_idx[i],None], rad_sel)
            pred_likeli[u_idx[i]:u_idx[i]+cnt[i]] = np.log(multivariate_normal.pdf(x=z_diff.T, mean=np.zeros(nz), cov=S[u_idx[i],:,:])) 
        return pred_likeli
    
    def update(self, state: GaussianParam, z_pred: np.ndarray, S_inv: np.ndarray, line_init: bool) -> Tuple[GaussianParam, bool, np.ndarray, np.ndarray]:
        nx, n = state.x.shape
        state_upd = GaussianParam(np.zeros((nx,n)), np.zeros((n,nx,nx)))
        pos_end_upd = np.zeros((2,n))
        neg_end_upd = np.zeros((2,n))
        if n:
            pos_end_upd[:,line_init] = z_pred[:2,line_init]
            neg_end_upd[:,line_init] = state.x[:2,line_init]
            state_upd.P[line_init,:,:] = state.P[line_init,:,:]
            state_upd.x[2,line_init] = np.arctan2(z_pred[1,line_init]-state.x[1,line_init], z_pred[0,line_init]-state.x[0,line_init])
            state_upd.x[:2,line_init] = 1/2*(z_pred[:2,line_init] + state.x[:2,line_init])
            K = state.P @ S_inv
            state_upd.P = state.P - K @ state.P
            state_upd.x = state.x + K @ (z_pred - state.x)
            # Proj ends
            dir_new = np.array([cos(state_upd.x), sin(state_upd.x)])
            tau_neg = np.sum((neg_end-state_upd.x)*dir_new, axis=0)
            tau_pos = np.sum((pos_end-state_upd.x)*dir_new, axis=0)
            tau_new = np.sum((z_pred-state_upd.x)*dir_new, axis=0)
            if tau_new > 0:
                if tau_new > tau_pos:
                    pos_end_upd = z_pred
            else:
                if tau_new < tau_neg:
                    neg_end_upd = z_pred
            return state_upd, np.zeros(n, dtype=bool), neg_end_upd, pos_end_upd 
        else:
            return state_upd, False, np.zeros((2,1)), np.zeros((2,1))
        
    
    
    def merge(self, w: np.ndarray, states: GaussianParam, threshold: float, rad_sel: np.ndarray, density, normalizeLogWeights, no_birth_model: int=None) \
            -> Tuple[np.ndarray, List[GaussianParam], int]:
        
        w_len = len(w)
        if w_len == 1:
            return w[0], states[0], None
        
        nx, n = states.x.shape
        birth_model_used = 0
        eps = np.finfo(float).eps
        states_hat: GaussianParam = GaussianParam(np.zeros((states.nx, 0)), np.zeros((0, states.nx, states.nx)))
        w_hat = np.array([])
        
        I = np.arange(0, w_len)
        el = 1
        
        while I.size != 0:
            j = np.argmax(w)
            state_x_j = np.zeros((2*nx, I.size))
            state_x_j[:nx,:] = states.x[:,j,None]
            state_x_j[nx:,:] = states.x[:,I]
            state_P_j = np.zeros((I.size, 2*nx, 2*nx))
            state_P_j[:,:nx,:nx] = states.P[j,:,:]
            state_P_j[:,nx:,nx:] = states[I].P
            dist = self.hMerge(state_x_j, np.zeros((0,0)))
            dist_H, _ = self.linearizeMerge(state_x_j, np.zeros((0,0)))
            dist_P = dist_H @ state_P_j @ np.transpose(dist_H, axes=[0,2,1])
            val = (np.transpose(dist.T[:,:,None], axes=(0,2,1)) @ (np.linalg.inv(dist_P) @ dist.T[:,:,None])).flatten()
            sel_idx = val < threshold
            I_subset = I[sel_idx]
            if no_birth_model:
                criteria = (I_subset != j) & (I_subset < no_birth_model)
                birth_model_used += np.sum(criteria)
            
            temp, w_hat_temp = normalizeLogWeights(w[I_subset])
            states_hat_temp = density.momentMatching(temp, states[I_subset])
            
            if w_hat_temp > 0:
                w_hat_temp = 0
                
            w_hat = np.append(w_hat, w_hat_temp)
            states_hat.extend(states_hat_temp)
            
            I = np.setdiff1d(I, I_subset)
            
            w[I_subset] = np.log(eps)
            el = el + 1
        return w_hat, states_hat, birth_model_used
        
    
    # def h(self, x: np.ndarray, BS: np.ndarray, VA: np.ndarray, c: float):
    #     toa = self._getTOA(x, VA, c)
    #     aod = self._getAOD(x, VA, BS)
    #     aoa = self._getAOA(x, VA)
    #     return toa, aod, aoa
    
    # def _getAOA(self, x: np.ndarray, VA: np.ndarray) -> float:
    #     return np.arctan2(VA[1]-x[0], VA[0]-x[1])#-self.heading
    
    # def _getAOD(self, x: np.ndarray, VA: np.ndarray, BS: np.ndarray) -> Tuple[np.ndarray, float]:
    #     """_summary_

    #     Args:
    #         VA (np.ndarray): _description_
    #         BS (np.ndarray): _description_
    #         l (np.ndarray): _description_

    #     Returns:
    #         _type_: _description_
    #     """
    #     u = (BS-VA)/np.linalg.norm(BS-VA, axis=0)
    #     f = (BS+VA)/2
    #     incidence_point = VA + np.dot(f-VA,u)/np.dot(VA-x[0:2], u)*(VA-x[0:2])
    #     AOD = np.arctan2(incidence_point[1]-BS[1],incidence_point[0]-BS[0])
    #     return AOD

    # def _getTOA_GT(self, x: np.ndarray, VA: np.ndarray, c: float) -> float:
    #     return np.linalg.norm(VA-x[0:2])/c
    
    
   
    def JacobianFD(self, f, f_eval, x, rad_sel, BS, sc, c):
        """ Determines the Jacobians given a function [f] with respect to both [x] and [u]. Examples:
        
                x_dot = f(x, u)
                
                y = h(x, u)
                
            Results in i.e.
            
                x_dot = A * x + B * u
                
                y = H * x + D * u
        
        Args:
            f (callable): The callable function 
            f_eval (np.ndarray): The function evaluated at [x], and [u]
            x (np.ndarray): The state information
            u (np.ndarray): The input
            rad_sel: The elements with unit radian (used to wrap the values between -np.pi to np.pi)

        Returns:
            Tuple[np.ndarray, np.ndarray]: The two Jacobians 
        """
        # Prepare smallest step, determine sizes and initialize Jacobians
        # pert = np.sqrt(np.finfo(np.float64).eps)
        pert = 1e-3
        nx, n = sc.shape
        nf, _ = f_eval.shape
        A = np.zeros((n, nf, nx))
        # Determine entries of A
        for i in range(nx):
            temp = np.ones((n, 2))
            temp[:,1] = np.abs(x[i,:])
            h = pert*np.max(temp, axis=1)
            sch = np.copy(sc)
            sch[i,:] = sch[i,:] + h
            h = sch[i,:] - sc[i,:]
            f_h_x = f(x, BS, sch, c)
            f_diff = subtractState(f_h_x, f_eval, rad_sel).T
            A[:, :, i] = f_diff/h[:,None]
        # Return values
        return A

    
    
    
    
    
    
    
class mmWaveLineSimple(mmWaveScatter):
    """ Base measurement model class
    """
    def __init__(self, BS_pos: np.ndarray, sigma_tau: float, sigma_phi: float, sigma_theta: float, state_signature: np.ndarray):
        # Store noise info
        self.sigma_t = sigma_tau
        self.sigma_p = sigma_phi
        self.sigma_th = sigma_theta
        self._R = np.diag([self.sigma_t, self.sigma_p, self.sigma_th])**2
        # Store base-station position
        self.BS_pos = BS_pos
        # Define output unit
        self._output_unit = LINE_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        state_info: np.ndarray = state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constants
        self._nx = len(state_signature)
        self._nz = 2
    
    @property
    def R(self) -> np.ndarray:
        """ Measurement covariance matrix
        """
        return self._R
    
    @property
    def nx(self) -> int:
        """ The size of measurement space
        """
        return self._nx
    
    @property
    def nz(self) -> int:
        """ The size of output space
        """
        return self._nz
    
    @property
    def state_signature(self) -> int:
        """ The state signature of the system
        """
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        """ The output units. Applicable when the dealing with radians.
        """
        return self._output_unit
    
    @property
    def radian_sel(self) -> np.array:
        """ Selects the outputs with radians as units.
        """
        return self._radian_sel
    
    @property
    def invertOrder(self) -> bool:
        """ Returns whether the order should be reversed, such as for the pin-hole model

        Returns:
            bool: True if it should be inverted
        """
        return False
        
    @property
    def under_determined(self) -> bool:
        """ Returns True if the measurement model is under determined
        """
        return False
    
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'
        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        _, n = x.shape
        p = np.zeros((3,n))
        z = x[:3,:]
        s = x[3:,:]
        BS = args[0]
        xVA = np.zeros((2,n))
        xVA[0,:] = s[0,:] + z[0,:]*np.cos(z[2,:])
        xVA[1,:] = s[1,:] + z[0,:]*np.sin(z[2,:])
        u = (BS[:,None]-xVA)/np.linalg.norm(BS[:,None]-xVA,axis=0)
        f = 1/2*(BS[:,None]+xVA)
        temp = s[:2,:] - xVA
        p[:2,:] = xVA + np.sum((f - xVA)*u, axis=0)/np.sum(temp*u, axis=0)*temp
        p[2,:] = 1/2*(z[1,:] + z[2,:] - np.pi) 
        return p
    
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.h, self.h(x, u, *args), x, u, self.radian_sel, *args)
        return H, D
    
    def linearizesc(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.hsc, self.hsc(x, u, *args), x, u, np.array([False, True],dtype=bool), *args)
        return H, D
    
    def hsc(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        """ Computes the measurement of state x at time 'k'
        Args:
            x (np.ndarray): The information of the state at time 'k'
            u (np.ndarray): The input at time 'k'
            
        Returns:
            (np.ndarray): The measurement of state x 
        """
        _, n = x.shape
        z = x[3:,:]
        x = x[:3,:]
        r = np.array([np.cos(x[2,:]), np.sin(x[2,:])])
        tsc = np.sum((z[:2,:]-x[:2,:]) * r, axis=0) 
        p_return = np.zeros((2,n))
        p_proj = x[:2,:] + tsc * r
        p_return[0,:] = np.linalg.norm(p_proj-z[:2,:], axis=0, keepdims=True)
        p_return[1,:] = x[2,:] - z[2,:]
        return p_return
    
    def hMerge(self, x: np.ndarray, u:np.ndarray, *args: List):
        xa = x[:3,:]
        xb = x[3:,:]
        pr = xb[:2,:] - xa[:2,:]
        ra = np.array([np.cos(xa[2,:]), np.sin(xa[2,:])])
        tau = np.sum(pr*ra, axis=0)
        return np.linalg.norm(xb[:2,:] - (xa[:2,:] + tau*ra), axis=0, keepdims=True)
    
    def linearizeMerge(self, x: np.ndarray, u: np.ndarray, *args: List) -> Tuple[np.ndarray, np.ndarray]:
        """ Computes evaluation of the Jacobian of the motion model at specific point in state space

        Args:
            x (np.ndarray): The state information
            u (np.ndarray): The input information

        Returns:
            np.ndarray: Returns the system matrix and input matrix in both continuous and discrete time
        """
        nx, n = x.shape
        H, D = JacobianFD(self.hMerge, self.hMerge(x, u, *args), x, u, np.array([False],dtype=bool), *args)
        return H, D
    
    
    def merge(self, w: np.ndarray, states: GaussianParam, threshold: float, rad_sel: np.ndarray, density, normalizeLogWeights, no_birth_model: int=None) \
            -> Tuple[np.ndarray, List[GaussianParam], int]:
        
        w_len = len(w)
        if w_len == 1:
            return w[0], states[0], None
        
        nx, n = states.x.shape
        birth_model_used = 0
        eps = np.finfo(float).eps
        states_hat: GaussianParam = GaussianParam(np.zeros((states.nx, 0)), np.zeros((0, states.nx, states.nx)))
        w_hat = np.array([])
        
        I = np.arange(0, w_len)
        el = 1
        
        while I.size != 0:
            j = np.argmax(w)
            state_x_j = np.zeros((2*nx, I.size))
            state_x_j[:nx,:] = states.x[:,j,None]
            state_x_j[nx:,:] = states.x[:,I]
            state_P_j = np.zeros((I.size, 2*nx, 2*nx))
            state_P_j[:,:nx,:nx] = states.P[j,:,:]
            state_P_j[:,nx:,nx:] = states[I].P
            dist = self.hMerge(state_x_j, np.zeros((0,0)))
            dist_H, _ = self.linearizeMerge(state_x_j, np.zeros((0,0)))
            dist_P = dist_H @ state_P_j @ np.transpose(dist_H, axes=[0,2,1])
            val = (np.transpose(dist.T[:,:,None], axes=(0,2,1)) @ (np.linalg.inv(dist_P) @ dist.T[:,:,None])).flatten()
            sel_idx = val < threshold
            I_subset = I[sel_idx]
            if no_birth_model:
                criteria = (I_subset != j) & (I_subset < no_birth_model)
                birth_model_used += np.sum(criteria)
            
            temp, w_hat_temp = normalizeLogWeights(w[I_subset])
            states_hat_temp = density.momentMatching(temp, states[I_subset])
            
            if w_hat_temp > 0:
                w_hat_temp = 0
                
            w_hat = np.append(w_hat, w_hat_temp)
            states_hat.extend(states_hat_temp)
            
            I = np.setdiff1d(I, I_subset)
            
            w[I_subset] = np.log(eps)
            el = el + 1
        return w_hat, states_hat, birth_model_used
    
    
    def computePredictedPriorParameters(self, state_pred: GaussianParam, meas: np.ndarray, s: np.ndarray, P: np.ndarray, UE: np.ndarray, *args: List) \
                -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ Computes the predicted prior parameters, z_hat and S

        Args:
            state_pred (State): The prior state information
            meas_model (MeasModel): The measurement model

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: z_hat, S, H 
        """
        # 1. Determine the value of tau, that extends the line to where the reflection occurs
        # 2. Use this value of tau in the computation of the curbarture points
        _, n = state_pred.x.shape
        x = np.concatenate((meas, s))
        # Line init = True
        z_hat_likelihood = np.zeros((2,n))
        H_likelihood = np.zeros((n,2,6))
        S_likelihood = np.zeros((n,2,2))
        S_likelihood_inv = np.zeros((n,2,2))
        H, _ = self.linearize(x, np.zeros((0, 0)), *args)
        Rp_temp = np.zeros((n, 3, 3))
        for i in range(n):
            Rp_temp[i,:,:] = H[i,:,:] @ block_diag(self.R, P[i,:,:]) @ H[i,:,:].T
        S = state_pred.P + Rp_temp
        S_inv = np.linalg.inv(S)
        # S = (S + S.T)/2
        z_hat = self.h(x, np.zeros((0,0)), *args)
        ### POST INIT ###
        z_temp = np.concatenate((state_pred.x, z_hat))
        z_hat_likelihood = self.hsc(z_temp, np.zeros((0,0)), *args)
        H_likelihood, _ = self.linearizesc(z_temp, np.zeros((0,0)), *args)
        S_likelihood_temp = np.zeros((n, 2, 2))
        stateP_temp = state_pred.P
        Rp_temp_temp = Rp_temp
        for i in range(n):
            S_likelihood_temp[i,:,:] = H_likelihood[i,:,:] @ block_diag(stateP_temp[i,:,:], Rp_temp_temp[i,:,:])  @ H_likelihood[i,:,:].T
        S_likelihood = S_likelihood_temp
        S_likelihood_inv = np.linalg.inv(S_likelihood)
        return z_hat, S, S_inv, H, z_hat_likelihood, S_likelihood, S_likelihood_inv, H_likelihood
    
    
    def ellipsoidalGating(self, meas: np.ndarray, gating_size: float, z_pred: np.ndarray,
                          S_inv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # All an effort to convert z_diff to have the correct dimensions according to S_inv \in [n, nz, nz], where z_diff \in [nz, n]
        d_squared = (np.transpose(z_pred.T[:,:,None], axes=(0,2,1)) @ (S_inv @ z_pred.T[:,:,None])).flatten()
        meas_in_gate = d_squared <= gating_size
        z_in_gate = meas[:, meas_in_gate]
        return z_in_gate, meas_in_gate
    
    def predictedLikelihood(self, z_pred: np.ndarray, S: np.ndarray, idx: np.ndarray,*args):
        nz, n = z_pred.shape
        _, u_idx, cnt = np.unique(idx, return_index=True, return_counts=True)
        pred_likeli = np.zeros(n)
        for i in range(len(u_idx)):
            pred_likeli[u_idx[i]:u_idx[i]+cnt[i]] = np.log(multivariate_normal.pdf(x=z_pred[None,:,u_idx[i]], mean=np.zeros(nz), cov=S[u_idx[i],:,:])) 
        return pred_likeli
    
    def update(self, state: GaussianParam, z_pred: np.ndarray, S_inv: np.ndarray) -> GaussianParam:
        nx, n = state.x.shape
        state_upd = GaussianParam(np.zeros((nx,n)), np.zeros((n,nx,nx)))
        if n:
            K = state.P @ S_inv
            state_upd.P = state.P - K @ state.P
            state_upd.x[:2,:] = state.x[:2,:] + np.squeeze(K[:,:2,:2] @ np.transpose((z_pred[:2,:] - state.x[:2,:]).T[:,None], axes=[0,2,1]),2).T
            state_upd.x[2,:] = state.x[2,:] + K[:,2,2] * (z_pred[2,:] - state.x[2,:])
            # state_upd.x = state.x + np.squeeze(K @ np.transpose((z_pred - state.x).T[:,None], axes=[0,2,1]),2).T
            return state_upd
        else:
            return state_upd
        
    
    def h(self, x: np.ndarray, BS: np.ndarray, VA: np.ndarray, C: float):
        toa = self._getTOA(x, VA, C)
        i_point, aod = self._getAOD(x, VA, BS)
        aoa = self._getAOA(x, VA)
        return i_point, toa, aod, aoa
    
    def _getAOA(self, x: np.ndarray, VA: np.ndarray) -> float:
        return np.arctan2(VA[1]-x[1], VA[0]-x[0])#-self.heading
    
    def _getAOD(self, x: np.ndarray, VA: np.ndarray, BS: np.ndarray) -> Tuple[np.ndarray, float]:
        """_summary_

        Args:
            VA (np.ndarray): _description_
            BS (np.ndarray): _description_

        Returns:
            _type_: _description_
        """
        u = (BS-VA)/np.linalg.norm(BS-VA, axis=0)
        f = (BS+VA)/2
        incidence_point = VA + np.dot(f-VA,u)/np.dot(VA-x[0:2], u)*(VA-x[0:2])
        AOD = np.arctan2(incidence_point[1]-BS[1],incidence_point[0]-BS[0])
        return incidence_point, AOD

    def _getTOA(self, x: np.ndarray, VA: np.ndarray, C: float) -> float:
        return np.linalg.norm(VA-x[0:2])/C


    
    
    
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### ------------------------------------------------------- EGO MEASUREMENT -------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###
### -------------------------------------------------------------------------------------------------------------------------------- ###

class EgoRange_AOA_DOA_UAV(MeasModel):
    def __init__(self, sigma_r: float, sigma_AOA: float, sigma_DOA: float, state_signature: np.ndarray):
        # Store noise info
        self._sigma_r = sigma_r
        self._sigma_AOA = sigma_AOA
        self._sigma_DOA = sigma_DOA
        # Define unit of output
        self._output_unit = RANGE_AOA_DOA_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        self._get_heading = self._state_signature == "theta"
        state_info: np.ndarray = self._state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constanst
        self._nx = len(state_signature)
        self._nz = 3
        self._R: np.ndarray = np.array([[np.power(self._sigma_r, 2),   0, 0],
                                        [0, np.power(self._sigma_AOA, 2), 0],
                                        [0, 0, np.power(self._sigma_DOA, 2)]])
        self._under_determined = False
        
    @property
    def nx(self) -> int:
        return self._nx
    
    @property
    def nz(self) -> int:
        return self._nz

    @property
    def invertOrder(self) -> bool:
        return False
    
    @property
    def R(self) -> np.ndarray:
        return self._R
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit    
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
    
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        actual_meas = args[0]
        if actual_meas is True:
            xj = args[1]
        else:
            xj = x[:,self.nx:]
        xi = x[:,:self._nx]
        pi = xi[:,self._get_coordinates]
        thetai = xi[:,self._get_heading]
        pj = xj[:,:2]
        thetaj = xj[:,4]
        ret_val = np.zeros((x.shape[0], self.nz, 1))
        ret_val[:,0,:] = self.rangeMeas(pi, pj)
        ret_val[:,1,:] = self.aoaMeas(pi, pj, thetai)
        ret_val[:,2,:] = self.aodMeas(pi, pj, thetaj[:,None,:])
        return ret_val
        
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List ) -> Tuple[np.ndarray, np.ndarray]:
        return super().linearize(x, u, *args)

    def rangeMeas(self, x: np.ndarray, pj: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x - pj, axis=1)
    
    def aoaMeas(self, pi: np.ndarray, pj: np.ndarray, thetai: float) -> np.ndarray:
        n, _, _ = pi.shape
        diff = pj - pi
        ang = np.arctan2(diff[:,1,None], diff[:,0,None])
        return np.squeeze(wrappingPi(np.pi + ang, thetai), axis=2)
    
    def aodMeas(self, pi: np.ndarray, pj: np.ndarray, thetaj: np.ndarray) -> np.ndarray:
        n, _, _ = pi.shape
        diff = pj - pi
        return np.squeeze(wrappingPi(np.arctan2(diff[:,1,None], diff[:,0,None]), thetaj), axis=2)
        
    
    def bearingMeas(self, pi: np.ndarray, thetai: float, pj: np.ndarray) -> np.ndarray:
        n, _, _ = pi.shape
        diff = pj - pi
        ang = np.arctan2(diff[:,1,None], diff[:,0,None])
        AOA_DOA = np.zeros((n, 2, 1))
        AOA_DOA[:,0,:] = np.squeeze(wrappingPi(np.pi + ang, thetai), axis=2)
        AOA_DOA[:,1,:] = np.squeeze(ang, axis=2)
        return AOA_DOA


class EgoRange_AOA_DOA(MeasModel):
    def __init__(self, sigma_r: float, sigma_AOA: float, sigma_DOA: float, state_signature: np.ndarray):
        # Store noise info
        self._sigma_r = sigma_r
        self._sigma_AOA = sigma_AOA
        self._sigma_DOA = sigma_DOA
        # Define unit of output
        self._output_unit = RANGE_AOA_DOA_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        self._get_heading = self._state_signature == "theta"
        state_info: np.ndarray = self._state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constanst
        self._nx = len(state_signature)
        self._nz = 3
        self._R: np.ndarray = np.array([[np.power(self._sigma_r, 2),   0, 0],
                                        [0, np.power(self._sigma_AOA, 2), 0],
                                        [0, 0, np.power(self._sigma_DOA, 2)]])
        self._under_determined = False
        
    @property
    def nx(self) -> int:
        return self._nx
    
    @property
    def nz(self) -> int:
        return self._nz

    @property
    def invertOrder(self) -> bool:
        return False
    
    @property
    def R(self) -> np.ndarray:
        return self._R
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit    
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
    
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        lm = args[0]
        x_coord = x[:,self._get_coordinates]
        x_head = x[:,self._get_heading]
        ret_val = np.zeros((x.shape[0], self.nz, 1))
        ret_val[:,0,:] = self.rangeMeas(x_coord, lm)
        ret_val[:,1,:] = self.aoaMeas(x_coord, lm, x_head)
        ret_val[:,2,:] = self.aodMeas(x_coord, lm)
        return ret_val
        
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List ) -> Tuple[np.ndarray, np.ndarray]:
        lm = args[0]
        return super().linearize(x, u, lm)

    def rangeMeas(self, x: np.ndarray, lm: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x - lm, axis=1)
    
    def aoaMeas(self, x_pos: np.ndarray, lm: np.ndarray, x_head: float) -> np.ndarray:
        n, _, _ = x_pos.shape
        diff = lm - x_pos
        ang = np.arctan2(diff[:,1,None], diff[:,0,None])
        return np.squeeze(wrappingPi(np.pi + ang, x_head), axis=2)
    
    def aodMeas(self, x_pos: np.ndarray, lm: np.ndarray) -> np.ndarray:
        n, _, _ = x_pos.shape
        diff = lm - x_pos
        return np.arctan2(diff[:,1], diff[:,0])
        
    
    def bearingMeas(self, x_pos: np.ndarray, x_head: float, lm: np.ndarray) -> np.ndarray:
        n, _, _ = x_pos.shape
        diff = lm - x_pos
        ang = np.arctan2(diff[:,1,None], diff[:,0,None])
        AOA_DOA = np.zeros((n, 2, 1))
        AOA_DOA[:,0,:] = np.squeeze(wrappingPi(np.pi + ang, x_head), axis=2)
        AOA_DOA[:,1,:] = np.squeeze(ang, axis=2)
        return AOA_DOA


class EgoRangeBearing(MeasModel):
    def __init__(self, sigma_r: float, sigma_b: float, state_signature: np.ndarray):
        # Store noise info
        self._sigma_r = sigma_r
        self._sigma_b = sigma_b
        # Define unit of output
        self._output_unit = RANGE_BEARING_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        self._get_heading = self._state_signature == "theta"
        state_info: np.ndarray = self._state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constanst
        self._nx = len(state_signature)
        self._nz = 2
        self._R: np.ndarray = np.array([[np.power(self._sigma_r, 2), 0],
                                        [0, np.power(self._sigma_b, 2)]])
        self._under_determined = False
        
    @property
    def nx(self) -> int:
        return self._nx
    
    @property
    def nz(self) -> int:
        return self._nz

    @property
    def invertOrder(self) -> bool:
        return False
    
    @property
    def R(self) -> np.ndarray:
        return self._R
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit    
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
    
    def h(self, x: np.ndarray, u: np.ndarray, *args: List) -> np.ndarray:
        lm = args[0]
        x_coord = x[:,self._get_coordinates]
        x_head = x[:,self._get_heading]
        ret_val = np.zeros((x.shape[0], self.nz, 1))
        ret_val[:,0,:] = self.rangeMeas(x_coord, lm)
        ret_val[:,1,:] = self.aoaMeas(x_coord, x_head, lm)
        return ret_val
        
    def linearize(self, x: np.ndarray, u: np.ndarray, *args: List ) -> Tuple[np.ndarray, np.ndarray]:
        lm = args[0]
        return super().linearize(x, u, lm)

    def rangeMeas(self, x: np.ndarray, lm: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x - lm, axis=1)
    
    def aoaMeas(self, x_pos: np.ndarray, x_head: float, lm: np.ndarray) -> np.ndarray:
        diff = lm - x_pos
        ang = np.arctan2(diff[:,1,None], diff[:,0,None])
        return np.squeeze(wrappingPi(np.pi + ang, x_head), axis=2)
    
    
class EgoRange(MeasModel):
    def __init__(self, sigma_r: float, state_signature: np.ndarray):
        # Store noise info
        self._sigma_r = sigma_r
        # Define unit of output
        self._output_unit = RANGE_OUTPUT_UNIT
        # Define selector vector for radians
        self._radian_sel = self._output_unit == "rad"
        # Get indices of where x and y are in the state-vector
        self._state_signature = state_signature
        state_info: np.ndarray = self._state_signature == CONSTANT_VELOCITY_MEAS_3D_SIGNATURE
        self._get_coordinates = state_info.any(axis=0)
        # Define constanst
        self._nx = len(state_signature)
        self._nz = 1
        self._R: np.ndarray = np.array([[np.power(self._sigma_r, 2)]])
        self._under_determined = True
        
    @property
    def nx(self) -> int:
        return self._nx
    
    @property
    def nz(self) -> int:
        return self._nz

    @property
    def invertOrder(self) -> bool:
        return False
    
    @property
    def R(self) -> np.ndarray:
        return self._R
    
    @property
    def state_signature(self) -> int:
        return self._state_signature
    
    @property
    def output_unit(self) -> np.array:
        return self._output_unit    
    
    @property
    def radian_sel(self) -> np.array:
        return self._radian_sel
    
    @property
    def under_determined(self) -> bool:
        return self._under_determined
    
    def h(self, x: np.ndarray, u: np.ndarray, lm: np.ndarray) -> np.ndarray:
        x_coord = x[:,self._get_coordinates]
        return self.rangeMeas(x_coord, lm)
    
    def H(self, x: np.ndarray, lm: np.ndarray) -> np.ndarray:
        x_temp = x[:,self._get_coordinates]
        n, _, _ = x_temp.shape
        H = np.zeros((n, self._nz, self._nx))
        H[:, 0, 0] = (x_temp[:,0,0] - lm[:,0])/(self.rangeMeas(x_temp, lm).flatten())
        H[:, 0, 1] = (x_temp[:,1,0] - lm[:,1])/(self.rangeMeas(x_temp, lm).flatten())
        return H
        
    def D(self, x: np.ndarray, u: np.ndarray, lm: np.ndarray):
        x_temp = x[:,self._get_coordinates]
        n, _, _ = x_temp.shape
        return np.zeros((n, self._nz, u.shape[1]))
    
    def linearize(self, x: np.ndarray, u: np.ndarray, lm: np.ndarray ) -> Tuple[np.ndarray, np.ndarray]:
        return self.H(x, lm), self.D(x, u, lm)

    def rangeMeas(self, x: np.ndarray, lm: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x - lm, axis=1, keepdims=True)
    

MeasZ = "z"
MeasOrigin = "o"
MeasModelEntry = "m"
MeasModelSize = "s"
MeasDataClass = np.dtype([(MeasZ, np.ndarray),
                          (MeasOrigin, str),
                          (MeasModelEntry, MeasModel),
                          (MeasModelSize, int)])
    
        
@dataclass
class Measurement:
    z: np.ndarray[float]
    origin: np.ndarray[str]
    measurement_model: np.ndarray[MeasModel]
    chi2_ppf: np.ndarray = None
    
    def __post_init__(self):
        self.chi2_ppf = np.zeros(self.origin.size)
        for idx in range(self.origin.size):
            self.chi2_ppf[idx] = chi2.ppf(TWO_SIGMA, self.measurement_model[idx].nz)
    
    @property
    def size(self):
        return self.origin.size
    
    def add(self, origin: str, measurement_model: MeasModel, meas: np.ndarray):
        self.origin = np.append(self.origin, origin)
        self.measurement_model = np.append(self.measurement_model, measurement_model)
        self.z = np.concatenate((self.z, meas), axis=1)
        
    def addMeasurement(self, other: "Measurement") -> "Measurement":
        self.origin = np.append(self.origin, other.origin)
        self.measurement_model = np.append(self.measurement_model, other.measurement_model)
        self.z = np.concatenate((self.z, other.z), axis=1)
        
    def __get_item__(self, _slice) -> "Measurement":
        return Measurement(self.z[:,_slice], self.origin[_slice], self.measurement_model[_slice])
    
    def __add__(self, other: "Measurement") -> "Measurement":
        return Measurement(np.concatenate((self.z, other.z), axis=1), np.append(self.origin, other.origin), np.append(self.measurement_model, other.measurement_model))
        
    def returnByOrigin(self, origins: np.ndarray[str]) -> "Measurement":
        origin_present = np.isin(self.origin, origins)
        return Measurement(self.z[:, origin_present], self.origin[origin_present], self.measurement_model[origin_present])