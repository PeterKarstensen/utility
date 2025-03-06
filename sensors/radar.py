from abc import ABC, abstractmethod
from typing import List, Dict, Tuple

import numpy as np
from numpy import matlib

from utility.utility.Structs import GaussianParam, PPP, ObjectData
from utility.models.measModels import RangeBearing
from utility.utility.geometry import insidePie

class RadarRangeBearing(ABC):
    
    def __init__(self, intrinsics: np.ndarray, init_state: GaussianParam, noise_covariance: float, P_D: float, lambda_c: float,
                 state_signature: np.ndarray, scaling: float=None, noisy: bool=True):
        #TODO: Make more general: look at the state signature and expect to supply constant covariance information on states except "x"
        # and "y" which are computed here. Maybe determine at each time instant
        # Compute radi of the sides. Depending on number of Gaussian Components in the birth intensity, the radi will change
        self._intrinsics = intrinsics
        self._angles, self._range = np.array_split(intrinsics, 2)
        self._range = float(self._range)
        self._angle_start, self._angle_end = self._angles
        self._state = init_state
        self._P_D = P_D
        self._lambda_c = lambda_c
        self._scaling_r, self._scaling_a = scaling
        self._sigma_r, self._sigma_b = noise_covariance
        # Variables
        self._sensor_plane = np.array([0, 0, 0, 0], dtype=np.dtype(GaussianParam))
        self._scaled_sensor_plane = np.array([0, 0, 0, 0], dtype=np.dtype(GaussianParam))
        self._W = 0
        self._H = 0
        self._meas_model = RangeBearing(self._state.x[0:2], self._state.x[3], self._sigma_r, self._sigma_b, state_signature) #TODO: Fix this to be more general
        self._complete_observation: bool = np.abs(self._angle_end - self._angle_start) == 0 or np.abs(self._angle_end - self._angle_start) == 2*np.pi
        self._intensity_c = lambda_c/(self._range**2 * np.abs(self._angle_start - self._angle_end)/2)
        # self._computeSensorPlane(self._horizontal_FOV, self._vertical_FOV, self._lambda_c)
        
        # self._noisy = noisy
        # self._intrinsics = intrinsics
        # self._angle, self._range = intrinsics
        # self._state = init_state 
        # self._P_D = P_D
        # self._lambda_c = lambda_c
        # self._scaling = scaling
        # self._noisy = noisy
        
        # # Compute image plane
        # self._computeImagePlane(self._horizontal_FOV, self._vertical_FOV, self._focal, self._lambda_c)
        # # Determine the initial camera matrix
        # self._determineK(self._focal)
        # self._determineCameraMatrix(self._state)
        # # Initialize and compute projected FOV into 0 z-coordinate plane
        # self._FOV_p = np.array([0, 0, 0, 0], dtype=np.dtype(State))
        # self._scaled_FOV_p = np.array([0, 0, 0, 0], dtype=np.dtype(State))
        # self.computeProjectedFOV() 
        # # Create measurement model
        # self._meas_model = CameraPlanarGround(self._K, self._R, self._state.x[0:3], sigma_r_cam, state_signature)
        # self._meas_model_opt = ConstantVelocityObs(0.1, state_signature)
        
    
    @property
    def meas_model(self):
        """Returns the sensors measurement model
        """
        return self._meas_model
    
    def determineBirthIntensity(self, n_birthModel_sides: int, P_G: float) -> List[PPP]:
        """Computes the birth intensities along the perimeters of the sensors FOV

        Args:
            n_birthModel_sides (int): The number of intensities along one side
            P_G (float): The containment probability

        Returns:
            List[PPP]: List of birth intensities
        """
        nx = self._meas_model.nx
        angle_width = np.abs(self._angle_end - self._angle_start)
        # Figure how many sections are (a section is 45 degrees)
        sections = np.ceil(angle_width/(np.pi/4))
        remainder = angle_width
        if sections > 1:
            remainder = angle_width % np.pi/4
        birth_model_angles = (np.pi/4)/(n_birthModel_sides + 1)
        # Determine number of birth models along the edges
        n_birthModel_sides_temp = int(n_birthModel_sides*sections)
        n_birthModel_sides_temp += int(np.ceil(remainder/birth_model_angles))
        birth_model_angles = (2*np.pi)/(n_birthModel_sides_temp)
        
        states = GaussianParam(np.zeros((nx, n_birthModel_sides_temp)), np.zeros((n_birthModel_sides_temp, nx, nx)))
        birth_model = PPP(np.ones(n_birthModel_sides_temp)*np.log(0.02), states)
        a = 1
        b = 0.5
        b_m_a_cusum = birth_model_angles
        for i in range(n_birthModel_sides_temp):
            A = (np.cos(b_m_a_cusum)**2)/(a**2) + np.sin(b_m_a_cusum)**2/(b**2)
            C = (np.sin(b_m_a_cusum)**2)/(a**2) + np.cos(b_m_a_cusum)**2/(b**2)
            B = 1/2*(np.sin(2*(b_m_a_cusum))/(a**2) - np.sin(2*(b_m_a_cusum))/(b**2))
            birth_model.density.P[i] = np.array([
                [A, B, 0, 0],
                [B, C, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
            # birth_model.states.x[:,i] = np.array([self._range * np.cos(b_m_a_cusum) + self._state.x[0],
            #                          self._range * np.sin(b_m_a_cusum) + self._state.x[1],
            #                          -2e-2*np.cos(b_m_a_cusum),
            #                          -2e-2*np.sin(b_m_a_cusum)])
            birth_model.density.x[:,i] = np.array([self._range * np.cos(b_m_a_cusum) + self._state.x[0,0],
                                     self._range * np.sin(b_m_a_cusum) + self._state.x[1,0],
                                     0,
                                     0])
            b_m_a_cusum += birth_model_angles
        if not self._complete_observation:
            a = 2
            b = 2
            distance_side = self._range/(n_birthModel_sides + 1)
            d_s_cusum = distance_side
            for i in range(n_birthModel_sides):
                for value, angle in enumerate(self._angles):
                    birth_state = GaussianParam(np.zeros((nx,1)), np.zeros((1, nx, nx)))
                    A = (np.cos(angle - np.pi/4)**2)/(a**2) + np.sin(angle - np.pi/4)**2/(b**2)
                    C = (np.sin(angle - np.pi/4)**2)/(a**2) + np.cos(angle - np.pi/4)**2/(b**2)
                    B = np.cos(angle - np.pi/4)*np.sin(angle - np.pi/4)*(1/a**2 - 1/b**2)
                    birth_state.P[0] = np.array([
                        [A, B, 0, 0],
                        [B, C, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1]
                    ])
                    birth_state.x[:,0] = np.array([d_s_cusum * np.cos(angle) + self._state.x[0],
                                            d_s_cusum * np.sin(angle) + self._state.x[1],
                                            (-value)**2 * 2e-2 * np.sin(angle),
                                            (-value)**2 * (-2e-2) * np.cos(angle)])
                    birth_model.addComponents(np.log(0.02), birth_state)
        return birth_model
        
    def projectBirthIntensity(self, n_birthModel_sides: int, birth_model: List[PPP]) -> List[PPP]:
        """Projects birth intensity of sensors FOV to world frame (assuming 2D measurements)

        Args:
            n_birthModel_sides (int): Number of birth intensities along one side
            birth_model (List[PPP]): Birth model in sensors FOV

        Returns:
            List[PPP]: _description_
        """
        return birth_model

    def inFOVRepeat(self, self_state: np.ndarray, detection: np.ndarray) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        n,_,_ = self_state.shape
        self_state_repeat = np.repeat(self_state, detection.shape[1], axis=2)
        detection_repeat = np.repeat(detection[None,:], n, axis=0)
        return insidePie(self._angles, self._range, self_state_repeat, detection_repeat)
    
    def inFOV(self, self_state: np.ndarray, detection: np.ndarray) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        return insidePie(self._angles, self._range, self_state, detection)
    
    def inScaledFOV(self, detection: GaussianParam) -> np.ndarray:
        """ Checks whether an object is inside the scaled projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        if self._complete_observation:
            return insidePie(self._angles, self._range * self._scaling_r, self._state.x[None,None,:2], detection[None,:,0:2,:])
        else:
            return insidePie(self._angles * self._scaling_a, self._range * self._scaling_r, self._state.x[None,None,:2], detection[None,:,:2,:])
    
    def generateDetection(self, object_Data: ObjectData, k: int, RNG: np.random.Generator) -> np.ndarray[float, float]:
        """ Provided the object data, this function will draw a random sample from a uniform distributio, if this is smaller than the 
            detection probability provided at the initialization of the camera object, it will create a measurement pixel that is 
            perturbed according to a Gaussian distribution whose covariance is that which is provide at the initialization. 
            Additionally it will generate clutter according to the intensity provided at the initialization. 

        Args:
            objectData (ObjectData): The total object data
            k (int): The current time instant indexing objectData
            RNG (np.random.Generator): The random number generator used for the complete simulation

        Returns:
            np.ndarray[float, float]: A [d x N] array containing all the measurements. N is the sum of true object detection and 
            clutter
        """
        meas_gen = np.zeros(object_Data.N[k], dtype=bool)
        if object_Data.N[k] > 0:
            for i in range(object_Data.N[k]):
                _, in_fov = self.inFOV(self._state.x[None,None,:2], object_Data.states[None,None,i,:2,k,None])
                if in_fov.flatten():
                    meas_gen[i] = RNG.uniform() <= self._P_D
                    if not meas_gen[i]:
                        print("YO")
        meas_gen_no = np.sum(meas_gen)
        N_c = RNG.poisson(self._lambda_c)
        meas = np.zeros((meas_gen_no+N_c, self._meas_model.nz, 1))
        if meas_gen_no:
            noise = RNG.multivariate_normal(np.zeros(self._meas_model.nz), self._meas_model.R, meas_gen_no)[:,:,None]
            meas[:meas_gen_no,:] = self._meas_model.h(object_Data.states[meas_gen,:,k,None], np.array([])) + noise
        r_clutter = np.sqrt(RNG.uniform(low=0, high=1, size=[1, N_c]))*self._range
        a_clutter = RNG.uniform(low=self._angle_start, high=self._angle_end, size=[1, N_c])
        meas[meas_gen_no:,:,0] = np.vstack((r_clutter, a_clutter)).T
        return meas
    
    def returnProjectedFOV(self) -> Tuple[str, np.ndarray]:
        """Returns the projected FOV

        Returns:
            np.ndarray: The projected FOV
        """
        return "Spherical", self._angles, self._range, self._state.x[None,None,0:2]