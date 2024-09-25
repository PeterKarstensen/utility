from typing import List, Tuple
import copy

import numpy as np
from numpy import matlib
from scipy.stats.distributions import chi2

from utility.Structs import GaussianParam, ObjectData, PPP
from utility.geometry import ROTM, insidePolygon, FOURPOLYGON
from models.measModels import MeasModel
from models.measModels import CameraPlanarGround
from models.measModels import ConstantVelocityObs

from agent.sensors.base import Sensor

TRAPEZOID_SIDES = 4

class Camera(Sensor):
    
    def __init__(self, intrinsics: np.ndarray[float, float], init_state: GaussianParam, sigma_r_cam: float, P_D: float, lambda_c: float,
                 state_signature: np.ndarray, scaling: float=None, noisy: bool=True):
        # Vertical first, then horizontal
        self._intrinsics = intrinsics
        self._horizontal_FOV, self._vertical_FOV, self._focal = intrinsics
        self._state = init_state 
        self._P_D = P_D
        self._lambda_c = lambda_c
        self._scaling = scaling
        
        self._noisy = noisy
        
        # Compute image plane
        self._computeImagePlane(self._horizontal_FOV, self._vertical_FOV, self._focal, self._lambda_c)
        # Determine the initial camera matrix
        self._determineK(self._focal)
        self._determineCameraMatrix(self._state)
        # Initialize and compute projected FOV into 0 z-coordinate plane
        self._FOV_p = np.zeros((3,4))
        self._scaled_FOV_p = np.zeros((3,4))
        self.computeProjectedFOV() 
        # Create measurement model
        self._meas_model = CameraPlanarGround(self._K, self._R, self._state.x[0:3], sigma_r_cam, state_signature)
        self._meas_model_opt = ConstantVelocityObs(0.1, state_signature)
        
    @property
    def meas_model(self) -> MeasModel:
        return self._meas_model
        
    def _computeImagePlane(self, h_FOV: float, v_FOV: float, focal: float, lambda_c) -> None:
        """ Computes the image plane. Will be used to determine whether a projected point in world frame is in the FOV.
        It is also in the image plane, that the clutter is sampled. Hence it is necessary to determine the intensity.

        Args:
            h_FOV (float): The horizontal FOV
            v_FOV (float): The vertical FOV
            focal (float): The focal length of the camera
        """
        # Corresponds to the corners of the image plane
        self._image_plane = np.zeros((2, 4))
        self._image_plane_world = np.zeros((2, 4))
        self._W = np.tan(h_FOV/2)*focal*2
        self._H = np.tan(v_FOV/2)*focal*2
        self._image_plane[:,0] = np.array([-self._W/2,  self._H/2])
        self._image_plane[:,1] = np.array([ self._W/2,  self._H/2])
        self._image_plane[:,2] = np.array([ self._W/2, -self._H/2])
        self._image_plane[:,3] = np.array([-self._W/2, -self._H/2])
        V = np.linalg.norm(self._image_plane[:,0]-self._image_plane[:,1]) * np.linalg.norm(self._image_plane[:,0]-self._image_plane[:,3])
        self._pdf_c = 1/V
        self._intensity_c = lambda_c/V
        
    def _determineK(self, focal: float):
        """ Determines the intrinsic camera values. Call once at initialization.

        Args:
            focal (float): _description_
        """
        self._K = np.array([[focal, 0,     0],
                             [0,     focal, 0],
                             [0,     0,     1]])
        self._Ktilde = np.block([[self._K,        np.zeros((3, 1))],
                                 [np.zeros((1, 3)), 1             ]])
        
    def _determineROTM(self, orientation: np.ndarray[float, float]) -> None:
        """ Determines the current rotation array. To be called each time

        Args:
            orientation (np.ndarray[float, float]): The current rotation of the camera
        """
        self._R = ROTM(orientation)
    
    def _determineCameraMatrix(self, state: GaussianParam) -> None:
        """ Determines the camera array P. It will first determine the rotation array and then compute the camera array

        Args:
            state (State): The pose of the camera
        """
        self._determineROTM(state.x[3:6,:])
        self._P = self._Ktilde @ np.block([[self._R,       -self._R@state.x[0:3,:]],
                                           [np.zeros((1, 3)), 1                   ]])
        # self._P = self._Ktilde * np.block([[self._R,       state.x[0:3]],
        #                                    [np.zeros((1, 3)), 1                   ]])
    
        
    def determineBirthIntensity(self, n_birthModel_sides: int, P_G: float) -> List[np.ndarray]:
        #TODO: Make more general: look at the state signature and expect to supply constant covariance information on states except "x"
        # and "y" which are computed here. Maybe determine at each time instant
        # Compute radi of the sides. Depending on number of Gaussian Components in the birth intensity, the radi will change
        x_side, y_side = self.imagePlaneSize()
        x_radi = x_side/(n_birthModel_sides*2)
        y_radi = y_side/(n_birthModel_sides*2)
        x_P = x_radi**2/chi2.ppf(P_G, self._meas_model.nz)
        y_P = y_radi**2/chi2.ppf(P_G, self._meas_model.nz)
        birth_x_P = np.array([
            [x_P, 0, 0, 0],
            [0, x_P/2, 0, 0],
            [0, 0, 1e-6, 0],
            [0, 0, 0, 1e-6]
        ])
        birth_y_P = np.array([
            [y_P/2, 0, 0, 0],
            [0, y_P, 0, 0],
            [0, 0, 1e-6, 0],
            [0, 0, 0, 1e-6]
        ])
        num_birth = int((n_birthModel_sides * FOURPOLYGON))
        nx = self._meas_model.nx
        states = GaussianParam(nx, num_birth, np.zeros((nx, num_birth)), np.zeros((num_birth, nx, nx)))
        birth_model = PPP(np.ones(num_birth)*np.log(0.02), states)
        # birthModel_single_x = PPP(np.array([np.log(0.02)]), np.array([birthState_x], dtype=np.dtype(State)))
        # birthModel_x: List[PPP] = [copy.deepcopy(birthModel_single_x) for _ in range(int((n_birthModel_sides * FOURPOLYGON)/2))]
        entry = 0
        for j in range(n_birthModel_sides):
            # birthModel_x[j].states[0].x = np.array([(self._FOV_p[0,0].x[0] + (1 + 2*j)*x_radi).A1,
            #                                          (self._FOV_p[0,0].x[1]).A1,
            #                                          [3],
            #                                          [0],
            #                                          [0]])
            birth_model.density.x[:,entry] = np.array([(self._image_plane[0,0] + (1 + 2*j)*x_radi),
                                                    (self._image_plane[1,0]),
                                                     0,
                                                     0])
            birth_model.density.P[entry] = birth_x_P.copy()
            entry += 1
        for j in range(n_birthModel_sides):
            # birthModel_x[j + n_birthModel_sides].states[0].x = np.array([(self._FOV_p[1,0].x[0] + (1 + 2*j)*x_radi).A1,
            #                                                                     (self._FOV_p[1,0].x[1]).A1,
            #                                                                     [3],
            #                                                                     [np.pi],
            #                                                                     [0]])
            birth_model.density.x[:,entry] = np.array([(self._image_plane[0,3] + (1 + 2*j)*x_radi),
                                                                         (self._image_plane[1,3]),
                                                                         0,
                                                                         0])
            birth_model.density.P[entry] = birth_x_P.copy()
            entry += 1
            
        # birthModel_single_y = PPP(np.array([np.log(0.02)]), np.array([birthState_y], dtype=np.dtype(State)))
        # birthModel_y: List[PPP] = [copy.deepcopy(birthModel_single_y) for _ in range(int((n_birthModel_sides * FOURPOLYGON)/2))]
        for j in range(n_birthModel_sides):
            # birthModel_y[j].states[0].x = np.array([(self._FOV_p[0,0].x[0]).A1,
            #                                          (self._FOV_p[0,0].x[1] - (1 + 2*j)*y_radi).A1,
            #                                          [3],
            #                                          [np.pi/2],
            #                                          [0]])
            birth_model.density.x[:,entry] = np.array([(self._image_plane[0,0]),
                                                    (self._image_plane[1,0] - (1 + 2*j)*y_radi),
                                                    0,
                                                    0])
            birth_model.density.P[entry] = birth_y_P.copy()
            entry += 1
        for j in range(n_birthModel_sides):
            # birthModel_y[j + n_birthModel_sides].states[0].x = np.array([(self._FOV_p[0,1].x[0]).A1,
            #                                                                     (self._FOV_p[0,1].x[1] - (1 + 2*j)*y_radi).A1,
            #                                                                     [3],
            #                                                                     [3*np.pi/2],
            #                                                                     [0]])
            birth_model.density.x[:,entry] = np.array([(self._image_plane[0,1]),
                                                                         (self._image_plane[1,1] - (1 + 2*j)*y_radi),
                                                                         0,
                                                                         0])
            birth_model.density.P[entry] = birth_y_P.copy()
            entry += 1
        return birth_model
        
    def projectBirthIntensity(self, n_birthModel_sides: int, birth_model: PPP) -> PPP:
        n = n_birthModel_sides * FOURPOLYGON
        birth_model_projected: List[PPP] = copy.deepcopy(birth_model) 
        H_coordinates = self._meas_model.Hinv(birth_model.density.x[0:2,:], birth_model.density.n)
        H_velo = self._meas_model.Hinv(birth_model.density.x[2:4,:], birth_model.density.n)
        birth_proj = GaussianParam(birth_model.density.nx, birth_model.density.n,
                           np.zeros((birth_model.density.nx, birth_model.density.n)),
                           np.zeros((birth_model.density.n, birth_model.density.nx, birth_model.density.nx)))
        birth_proj.x[0:2,:] = self.projectPointCamera2World(birth_model.density.x[0:2,:], birth_model.density.n)[0:2,:]
        # birth_proj.x[2:4,:] = self.projectPointCamera2World(birth_model.states.x[2:4,:], birth_model.states.n)[0:2,:]
        birth_proj.P[:,0:2,0:2] = H_coordinates @ birth_model.density.P[:,0:2,0:2] @ np.transpose(H_coordinates, axes=(0,2,1))
        birth_proj.P[:,2:4,2:4] = H_velo @ birth_model.density.P[:,2:4,2:4] @ np.transpose(H_velo, axes=(0,2,1))
        return PPP(birth_model.w.copy(), birth_proj)
        
        
    
    def projectPointCamera2World(self, pixel: np.ndarray, n: int) -> np.ndarray:
        """ Projects a pixel coordinate onto the 0-z plane in the world reference frame. I.e. it will return a constant 0 z-coordinate
        as this camera assumes only to surveil a plane at 0 z-plane

        Args:
            pixel (np.ndarray): The pixel coordinates
            imagePlaneWorld (bool): Computes the coordinates of the image plane in the world frame

        Returns:
            np.array: The coordinates in the world reference frame. 
        """
        pixel_homo = np.concatenate((pixel, np.ones((1,n))))
        P_inv = np.linalg.inv(self._K@self._R)
        l = -self._state.x[2]/(P_inv[0,2,:]@pixel_homo)
        return np.concatenate((np.tile(self._state.x[0:2,:], n) + l[None,:]*(P_inv[0,0:2,:]@pixel_homo), np.zeros((1,n))))
        
    def projectVelocityCamera2World(self, pixel: np.array, pixel_velocity: np.array) -> np.array:
        """ Projects a pixel velocity onto the 0-z plane in the world reference frame. I.e. it will return a constant 0 z-velocity
        as this camera assumes only to surveil a plane at 0 z-plane

        Args:
            pixel (np.array): The pixel coordinates
            pixel_velocity (np.array): The pixel velocity
            imagePlaneWorld (bool): Computes the coordinates of the image plane in the world frame

        Returns:
            np.array: The coordinates in the world reference frame. 
        """
        pixel_homo = np.concatenate((pixel, np.array([1])))
        pixel_velocity = np.concatenate((pixel_velocity, np.array([0])))
        P_inv = np.linalg.inv(self._K@self._R)
        l = -self._state.x[2]/(P_inv[2,:]@pixel_homo)
        scaling = l*(P_inv[2,:]@pixel_velocity/(P_inv[2,:]@pixel_homo)*pixel_homo + pixel_velocity)
        # scaling = float(self._state.x[2]*P_inv[2,:]*pixel_velocity/((P_inv[2,:]*pixel_homo)**2))*pixel_homo + l*pixel_velocity
        x_dot = P_inv[0:2,:]@scaling
        return x_dot
    
    def projectPointWorld2Camera(self, point: np.array) -> np.array:
        """ Project a point in the world frame to the image plane

        Args:
            point (np.array): Point in 3D world frame

        Returns:
            np.array: A point in the image plane
        """
        xs = self._P * np.concatenate((point, np.array([[1]])))
        xs = xs/xs[2]
        return xs[0:2]
    
    def computeProjectedFOV(self):
        """Projects the image plane onto the 0 z-coordinate plane in the world reference frame.
        
        Args:
            imageplaneWorld (bool): Computes the coordinates of the image plane in the world frame
        """
        self._FOV_p = self.projectPointCamera2World(self._image_plane, 4)
        if self._scaling != None:
            self._scaled_FOV_p = self.projectPointCamera2World(self._image_plane*self._scaling,4)
        # if imageplaneWorld:
        #     self._image_plane_world[0, 0] = self.projectPointCamera2World(self._image_plane[0, 0].x, True)
        #     self._image_plane_world[1, 0] = self.projectPointCamera2World(self._image_plane[0, 1].x, True)
        #     self._image_plane_world[0, 1] = self.projectPointCamera2World(self._image_plane[1, 0].x, True)
        #     self._image_plane_world[1, 1] = self.projectPointCamera2World(self._image_plane[1, 1].x, True)
        
    def imagePlaneSize(self) -> Tuple[float, float]:
        """ Returns the sizes of the image plane

        Returns:
            Tuple[float, float]: The width and height
        """
        return self._W, self._H
    
    
    def inFOV(self, detection: GaussianParam) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        return insidePolygon(self._FOV_p, detection)
    
    
    def inScaledFOV(self, detection: GaussianParam) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        return insidePolygon(self._scaled_FOV_p, detection)
    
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
                if self.inFOV(object_Data.states[k,:,i]):
                    meas_gen[i] = RNG.uniform() <= self._P_D
        meas_gen_no = np.sum(meas_gen)
        N_c = RNG.poisson(self._lambda_c)
        meas = np.zeros((self._meas_model.nz, meas_gen_no+N_c))
        if meas_gen_no:
            noise = RNG.multivariate_normal(np.zeros(self._meas_model.nz), self._meas_model.R, meas_gen_no).T
            meas[:,:meas_gen_no] = self._meas_model.h(object_Data.states[k,:,meas_gen].T, np.array([])) + noise
        meas[:,meas_gen_no:] = matlib.repmat(np.expand_dims(self._image_plane[:,0], axis=1), 1, N_c) + \
                                np.diag(np.append(self._W, -self._H)) @ RNG.uniform(size=[self._meas_model.nz, N_c])
        return meas
        
    def returnProjectedFOV(self) -> Tuple[str, np.ndarray]:
        """Return the projected FOV

        Returns:
            np.ndarray: The projected FOV
        """
        return "Cartesian", self._FOV_p
    
    
        
        
        
        
        
        
    
    def updatePosition(self, parentState: GaussianParam):
        self._state = parentState
        x_offset = np.tan(self._intrinsics[0]/2) * self._state.x[2]
        y_offset = np.tan(self._intrinsics[1]/2) * self._state.x[2]
        # Upper left corner
        self._FOV_p[0, 0] = GaussianParam(2, np.array([(self._state.x[0] - x_offset).A1, (self._state.x[1] + y_offset).A1]))
        # Upper right corner
        self._FOV_p[0, 1] = GaussianParam(2, np.array([(self._state.x[0] + x_offset).A1, (self._state.x[1] + y_offset).A1]))
        # Lower left corner
        self._FOV_p[1, 0] = GaussianParam(2, np.array([(self._state.x[0] - x_offset).A1, (self._state.x[1] - y_offset).A1]))
        # Lower right corner
        self._FOV_p[1, 1] = GaussianParam(2, np.array([(self._state.x[0] + x_offset).A1, (self._state.x[1] - y_offset).A1]))
        # Update camera properties
        V = np.sqrt((self._FOV_p[0, 1].x[0] - self._FOV_p[0, 0].x[0])**2 + (self._FOV_p[0, 1].x[1] - self._FOV_p[0, 0].x[1])**2) \
            * np.sqrt((self._FOV_p[1, 0].x[0] - self._FOV_p[1, 1].x[0])**2 + (self._FOV_p[1, 0].x[1] - self._FOV_p[1, 1].x[1])**2)
        self._pdf_c = 1/V
        self._intensity_c = self._lambda_c/V
        
    
    def update(self, parentState: GaussianParam, objectData: ObjectData, measModel: MeasModel, k: int) \
                -> np.ndarray[float, float]:
        self.updatePosition(parentState)
        return self.generateDetection(objectData, measModel, k)
    
    def FOV_projected_size(self):
        x_side = self._FOV_p[0, 0].dist(self._FOV_p[0, 1])
        y_side = self._FOV_p[0, 0].dist(self._FOV_p[1, 0])
        return x_side, y_side