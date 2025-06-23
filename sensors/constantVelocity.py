from typing import List, Tuple
import copy

import numpy as np
from numpy import matlib
from scipy.stats.distributions import chi2

from utility.utility.Structs import GaussianParam, ObjectData, PPP
from utility.utility.geometry import ROTM, insidePolygon, FOURPOLYGON
from utility.models.measModels import MeasModel
from utility.models.measModels import ConstantVelocityObs

from utility.sensors.base import Sensor

TRAPEZOID_SIDES = 4

class RectangleConstantVelocity(Sensor):
    
    def __init__(self, intrinsics: np.ndarray[float, float], init_state: GaussianParam, noise_covariance: float, P_D: float, lambda_c: float,
                 state_signature: np.ndarray, scaling: float=None, noisy: bool=False):
        self._intrinsics = intrinsics
        self._horizontal_FOV, self._vertical_FOV = intrinsics
        self._P_D = P_D
        self._lambda_c = lambda_c
        self._scaling = scaling
        # Variables
        self._sensor_plane = np.zeros((2, 4))
        self._scaled_sensor_plane = np.zeros((2, 4))
        self._W = 0
        self._H = 0
        self._meas_model = ConstantVelocityObs(noise_covariance, state_signature)
        self._computeSensorPlane(init_state, self._horizontal_FOV, self._vertical_FOV, self._lambda_c)
        self._noisy = noisy
        
        
        
    @property
    def meas_model(self):
        return self._meas_model
    
    
    def determineBirthIntensity(self, n_birthModel_sides: int, P_G: float) -> List[PPP]:
        """Computes the birth intensities along the perimeters of the sensors FOV

        Args:
            n_birthModel_sides (int): The number of intensities along one side
            P_G (float): The containment probability

        Returns:
            List[PPP]: List of birth intensities
        """
        #TODO: Make more general: look at the state signature and expect to supply constant covariance information on states except "x"
        # and "y" which are computed here. Maybe determine at each time instant
        # Compute radi of the sides. Depending on number of Gaussian Components in the birth intensity, the radi will change
        nx = self._meas_model.nx
        x_side, y_side = self.sensorPlaneSize()
        x_radi = x_side/(n_birthModel_sides*2)
        y_radi = y_side/(n_birthModel_sides*2)
        x_P = x_radi**2/chi2.ppf(P_G, self._meas_model.nz)
        y_P = y_radi**2/chi2.ppf(P_G, self._meas_model.nz)
        n_birthModel_sides_temp = (n_birthModel_sides * FOURPOLYGON)
        states = GaussianParam(np.zeros((nx, n_birthModel_sides_temp)), np.zeros((n_birthModel_sides_temp, nx, nx)))
        birth_model = PPP(np.ones(n_birthModel_sides_temp)*np.log(0.02), states)
        x_P = np.array([[x_P[0], 0, 0, 0],
                        [0, x_P[0]/2, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1]])
        y_P = np.array([
            [y_P[0]/2, 0, 0, 0],
            [0, y_P[0], 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        for j in range(n_birthModel_sides):
            birth_model.density.x[:,j] = np.array([(self._sensor_plane[0,0] + (1 + 2*j)*x_radi[0]),
                                                  (self._sensor_plane[1,0]),
                                                   0,
                                                   -2e-2])
        for j in range(n_birthModel_sides):
            birth_model.density.x[:,j+2*n_birthModel_sides] = np.array([(self._sensor_plane[0,3] + (1 + 2*j)*x_radi[0]),
                                                                         (self._sensor_plane[1,3]),
                                                                         0,
                                                                         2e-2])
        for j in range(n_birthModel_sides):
            birth_model.density.x[:,j+n_birthModel_sides] = np.array([(self._sensor_plane[0,0]),
                                                                    (self._sensor_plane[1,0] - (1 + 2*j)*y_radi[0]),
                                                                    2e-2,
                                                                    0])
        for j in range(n_birthModel_sides):
            birth_model.density.x[:,j+3*n_birthModel_sides] = np.array([(self._sensor_plane[0,1]),
                                                                         (self._sensor_plane[1,1] - (1 + 2*j)*y_radi[0]),
                                                                         -2e-2,
                                                                         0])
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


    def inFOV(self, detection: GaussianParam) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        return insidePolygon(self._sensor_plane, detection)
    
    
    def inScaledFOV(self, detection: GaussianParam) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        return insidePolygon(self._scaled_sensor_plane, detection)
    
    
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
        meas_Data = np.array([[],[]])
        if object_Data.N[k] > 0:
            for i in range(object_Data.N[k]):
                if self.inFOV(object_Data.states[i,:,k]):
                    if RNG.uniform() <= self._P_D:
                        meas = RNG.multivariate_normal(self._meas_model.h(object_Data.states[i,:,k], np.array([])), self._meas_model.R)
                        meas_Data = np.append(meas_Data, np.expand_dims(meas, axis=1), axis=1)
                    # else:
                    #     print("Missed Detection")
        N_c = RNG.poisson(self._lambda_c)
        C = matlib.repmat(np.expand_dims(self._sensor_plane[:,0], axis=1), 1, N_c) + \
            np.diag(np.append(self._W, -self._H)) @ RNG.uniform(size=[self._meas_model.nz, N_c])
        return np.append(meas_Data, C, axis=1)
    
    def returnProjectedFOV(self) -> Tuple[str, np.ndarray]:
        return "Cartesian", self._sensor_plane
    
    
    def sensorPlaneSize(self) -> Tuple[float, float]:
        """ Returns the sizes of the sensor plane

        Returns:
            Tuple[float, float]: The width and height
        """
        return self._W, self._H


    def _computeSensorPlane(self, state: GaussianParam, h_FOV: float, v_FOV: float, lambda_c: float) -> None:
        """ Computes the sensor plane. Will be used to determine whether a projected point in world frame is in the FOV.
        It is also in the sensor plane, that the clutter is sampled. Hence it is necessary to determine the intensity.

        Args:
            h_FOV (float): The horizontal FOV
            v_FOV (float): The vertical FOV
        """
        # Corresponds to the corners of the sensor plane
        self._W = np.tan(h_FOV/2)*state.x[0,2]
        self._H = np.tan(v_FOV/2)*state.x[0,2]
        self._sensor_plane[:,0] = np.array([-self._W/2,  self._H/2]).flatten() + state.x[0,0:2].flatten()
        self._sensor_plane[:,1] = np.array([ self._W/2,  self._H/2]).flatten() + state.x[0,0:2].flatten()
        self._sensor_plane[:,2] = np.array([ self._W/2, -self._H/2]).flatten() + state.x[0,0:2].flatten()
        self._sensor_plane[:,3] = np.array([-self._W/2, -self._H/2]).flatten() + state.x[0,0:2].flatten()
        V = np.linalg.norm(self._sensor_plane[:,0]-self._sensor_plane[:,1]) * np.linalg.norm(self._sensor_plane[:,0]-self._sensor_plane[:,3])
        self._pdf_c = 1/V
        self._intensity_c = lambda_c/V
        # Compute the scaled version
        scaled_W = self._W*self._scaling
        scaled_H = self._H*self._scaling
        self._scaled_sensor_plane[:,0] = np.array([-scaled_W/2,  scaled_H/2]).flatten()
        self._scaled_sensor_plane[:,1] = np.array([ scaled_W/2,  scaled_H/2]).flatten()
        self._scaled_sensor_plane[:,2] = np.array([ scaled_W/2, -scaled_H/2]).flatten()
        self._scaled_sensor_plane[:,3] = np.array([-scaled_W/2, -scaled_H/2]).flatten()
        