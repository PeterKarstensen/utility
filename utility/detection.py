from typing import Tuple

import numpy as np
from scipy.stats import norm

def weightedAvgAndStd(values: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    """
    Return the weighted average and standard deviation.

    values, weights -- Numpy ndarrays with the same shape.
    """
    average = np.average(values, weights=weights)
    # Fast and numerically precise:
    variance = np.average((values-average)**2, weights=weights)
    return average, np.sqrt(variance)


class GLRTMVGaussian:
    def __init__(self, d: int, M: int, h: float, Q: np.ndarray, V: np.array=None):
        self._d = d
        self._M = M
        self._h = h
        self._Q = Q
        self._Q_inv = np.linalg.inv(self._Q)
        self._V = V
        self._g = 0
        self._mu = 0
        self._z = np.zeros((self._d, M))
        self._alarm = False
        
    
    def test(self, z: float):
        self._z = np.roll(self._z, -1)
        if type(self._V) == np.ndarray:
            self._z[:,-1] = self._V@z
        else:
            self._z[:,-1] = z
        self._mu = np.sum(self._z, axis=1)
        self._g = 1/(2*self._M)*self._mu @ self._Q_inv @ self._mu
        if self._g > self._h:
            self._alarm = True
        else:
            self._alarm = False
        return self._g, self._alarm
    
    def checkAlarm(self):
        return self._alarm
            

            
            
class GLRTUVGaussian:
    def __init__(self, q_0: float, M_H1: int, h: float):
        self._q_0 = q_0
        self._M_H1 = M_H1
        self._h = h
        # self._q = q
        self._g = 0
        self._mu = 0
        self._z_ctr = 0
        self._z_H1 = np.zeros(M_H1)
        self._entr_H1 = np.zeros(M_H1, dtype=bool)
        self._q_array = np.zeros(M_H1)
        self._alarm = False
        
    
    def test(self, z: float, dist_sel: bool):
        # Load new values
        self._z_H1 = np.roll(self._z_H1, -1)
        self._z_H1[-1] = z
        self._entr_H1 = np.roll(self._entr_H1, -1)
        self._entr_H1[-1] = True
        self._q_array = np.roll(self._q_array, -1)
        # Choose whether object is FAR or CLOSE to the sensor
        if dist_sel:
            self._q_array[-1] = self._q_0[1]
        else: 
            self._q_array[-1] = self._q_0[0]
        # Maximum Likelihood Estimation of the signals mean
        self._mu_H1 = 1/np.sum(self._entr_H1)*np.sum(self._z_H1[self._entr_H1]/np.sqrt(self._q_array[self._entr_H1]))
        # Decision statistics
        self._g = 1/2 *  np.sum(self._entr_H1) * np.power(self._mu_H1, 2)
        # Determine if there is an alarm
        if self._g > self._h: 
            self._alarm = True
        else:
            self._alarm = False
        return self._g, self._alarm
    
    def checkAlarm(self):
        return self._alarm
                        

        
        
    