from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np

from utility.utility.Structs import GaussianParam, PPP, ObjectData

class Sensor(ABC):
    
    @abstractmethod
    def __init__(self, intrinsics: np.ndarray, init_state: GaussianParam, noise_covariance: float, P_D: float, lambda_c: float,
                 state_signature: np.ndarray, scaling: float=None, noisy: bool=True):
        pass
    
    @property
    @abstractmethod
    def meas_model(self):
        """Returns the sensors measurement model
        """
        pass
    
    @abstractmethod
    def determineBirthIntensity(self, n_birthModel_sides: int, P_G: float) -> List[PPP]:
        """Computes the birth intensities along the perimeters of the sensors FOV

        Args:
            n_birthModel_sides (int): The number of intensities along one side
            P_G (float): The containment probability

        Returns:
            List[PPP]: List of birth intensities
        """
        pass
        
    @abstractmethod
    def projectBirthIntensity(self, n_birthModel_sides: int, birth_model: List[PPP]) -> List[PPP]:
        """Projects birth intensity of sensors FOV to world frame (assuming 2D measurements)

        Args:
            n_birthModel_sides (int): Number of birth intensities along one side
            birth_model (List[PPP]): Birth model in sensors FOV

        Returns:
            List[PPP]: _description_
        """
        pass

    @abstractmethod
    def inFOV(self, detection: GaussianParam) -> bool:
        """ Checks whether an object is inside the projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        pass
    
    @abstractmethod 
    def inScaledFOV(self, detection: GaussianParam) -> np.ndarray:
        """ Checks whether an object is inside the scaled projected FOV 

        Args:
            detection (State): The object information

        Returns:
            bool: True if inside the projected FOV
        """
        pass
    
    @abstractmethod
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
        pass
    
    @abstractmethod
    def returnProjectedFOV(self) -> Tuple[str, np.ndarray]:
        """Returns the projected FOV

        Returns:
            np.ndarray: The projected FOV
        """
        pass