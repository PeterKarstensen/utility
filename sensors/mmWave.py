from abc import ABC, abstractmethod
from typing import List, Dict, Tuple

import numpy as np
from numpy import matlib
from scipy.stats import chi2
from scipy.linalg import sqrtm

from utility.Structs import GaussianParam, PPP, ObjectData, Reduction
from models.measModels import mmWaveLine, mmWaveScatter, mmWaveLineSimple
from utility.geometry import insidePie, subtractState
from utility.hypothesisReduction import HypothesisReduction
from utility.density import GaussianDensity, normalizeLogWeights
from utility.finiteDifference import JacobianFD

# class mmWave:
    
#     def __init__(self, BS_pos: np.ndarray, sigma_tau: float, sigma_aod: float, sigma_aoa: float, P_D: float, lambda_c: float,
#                  state_signature: np.ndarray):
#         #TODO: Make more general: look at the state signature and expect to supply constant covariance information on states except "x"
#         # and "y" which are computed here. Maybe determine at each time instant
#         # Compute radi of the sides. Depending on number of Gaussian Components in the birth intensity, the radi will change
#         self.meas_model_line = mmWaveLine(BS_pos, sigma_tau, sigma_aod, sigma_aoa, state_signature)
#         self.meas_model_scatter = mmWaveScatter(BS_pos, sigma_tau, sigma_aod, sigma_aoa, state_signature)
#         self.P_D = P_D
#         self.lambda_c = lambda_c
        
        
#     def predict(self, state: GaussianParam, cl: np.ndarray):
#         pass
        
#     def computePredictedPriorParameters(self, idx: np.ndarray, c: np.ndarray, state: GaussianParam, z: np.ndarray, s: GaussianParam, line_init: np.ndarray, neg_end: np.ndarray, pos_end: np.ndarray, *args: List):
#         nx, n = state.x.shape
#         nz, nZ = z.shape
#         ns = s.size
#         # Create repeated values for scatter points (they may need to spawn into lines)
#         repeat_vector = np.ones(n, dtype=int)
#         repeat_vector[c == 0] = 2
#         n_new = np.sum(repeat_vector)
#         # Now repeat the scatter points
#         c_temp_repeated = np.repeat(c, repeat_vector)
#         negend_temp_repeat = np.repeat(neg_end, repeat_vector, axis=1)
#         posend_temp_repeat = np.repeat(pos_end, repeat_vector, axis=1)
#         idx_repeat_temp = np.repeat(idx, repeat_vector)
#         # Indices of the new repeated class vector (to be used after computation of predicted values)
#         c_new_line = np.cumsum(repeat_vector)[c==2] - 1
#         # Now repeat according to the number of measurements
#         c_repeat = np.repeat(c_temp_repeated, nZ)
#         negend_repeat = np.repeat(negend_temp_repeat, nZ, axis=1)
#         posend_repeat = np.repeat(posend_temp_repeat, nZ, axis=1)
#         idx_repeat = np.repeat(idx_repeat_temp, nZ)
#         state_repeat = state[idx_repeat]
#         # Tile measurements
#         z_tile = np.tile(z, n_new)
#         # Simply repeat the vehicle measurements for easier array handling
#         idx_new = np.arange(n_new*nZ)
#         s_repeat = np.repeat(s[:,None], n_new*nZ, axis=1)
#         z_hat = np.zeros((3, n_new*nZ))
#         S = np.zeros((n_new*nZ, 3, 3))
#         S_inv = np.zeros((n_new*nZ, 3, 3))
#         H = np.zeros((n_new*nZ, 3, nx+nz+s.size))
#         z_hat_likelihood = np.zeros((2, n_new*nZ))
#         S_likelihood = np.zeros((n_new*nZ, 2, 2))
#         S_likelihood_inv = np.zeros((n_new*nZ, 2, 2))
#         H_likelihood = np.zeros((n_new*nZ, 2, nx+2+ns))
#         if n_new:
#             for i in range(2):
#                 indices = c_repeat == i
#                 if i == 0 and np.sum(indices):
#                     z_hat[:2,indices], S[indices,:2,:2], S_inv[indices,:2,:2], H[indices,:2,:], z_hat_likelihood[:,indices], S_likelihood[indices,:,:], S_likelihood_inv[indices,:,:], H_likelihood[indices,:,:] \
#                         = self.meas_model_scatter.computePredictedPriorParameters(state_repeat[indices], z_tile[:,indices], s_repeat[:,indices], np.zeros((n*nZ,6,6)), *args)
#                     # Load negend and posend for scatter to line transitions
#                     n0 = np.sum(indices)
#                     idx_c0 = idx_new[indices]
#                     idx_remain_sc = np.arange(1, n0, 2)
#                     negend_repeat[:,idx_c0[idx_remain_sc]] = state_repeat.x[:2,idx_c0[idx_remain_sc]]
#                     posend_repeat[:,idx_c0[idx_remain_sc]] = z_hat[:2,idx_c0[idx_remain_sc]]
#                 if i == 1 and np.sum(indices):
#                     z_hat[:,indices], S[indices,:,:], S_inv[indices,:,:], H[indices,:,:], z_hat_likelihood[:,indices], S_likelihood[indices,:,:], S_likelihood_inv[indices,:,:], H_likelihood[indices,:,:] \
#                         = self.meas_model_line.computePredictedPriorParameters(state_repeat[indices], z_tile[:,indices], s_repeat[:,indices], np.zeros((n*nZ,6,6)), negend_repeat[:,indices], posend_repeat[:,indices], *args)
#         # Finally, load the currect new class labels
#         c_repeat[c_new_line] = 1
#         return n_new, state_repeat, z_hat, S, S_inv, H, z_hat_likelihood, S_likelihood, S_likelihood_inv, H_likelihood, c_repeat, negend_repeat, posend_repeat
        
#     def ellipsoidalGating(self, c: np.ndarray, z: np.ndarray, z_pred: np.ndarray, S_inv: np.ndarray, gating_prob: float, *args: List):
#         _, n_repeat = z_pred.shape
#         meas_in_gate = np.zeros(n_repeat, dtype=bool)
#         for i in range(2):
#             indices = c == i
#             d_squared = (np.transpose(z_pred[:,indices].T[:,:,None], axes=(0,2,1)) @ (S_inv[indices,:,:] @ z_pred[:,indices].T[:,:,None])).flatten()
#             if i == 0:
#                 gating_size = chi2.ppf(gating_prob, 1)
#             if i == 1:
#                 gating_size = chi2.ppf(gating_prob, 2)
#             meas_in_gate[indices] = d_squared <= gating_size
#         z_in_gate = z[:,meas_in_gate]
#         return z_in_gate, meas_in_gate
    
#     def predictedLikelihood(self, c: np.ndarray, z_pred: np.ndarray, S_inv: np.ndarray, idx: np.ndarray, line_init: np.ndarray, *args):
#         _, n = z_pred.shape
#         pred_likelihood = np.zeros(n)
#         for i in range(2):
#             indices = c == i
#             if i == 0:
#                 pred_likelihood[indices] = self.meas_model_scatter.predictedLikelihood(z_pred[:1,indices], S_inv[indices,:1,:1], idx[indices])
#             elif i == 1:
#                 pred_likelihood[indices] = self.meas_model_line.predictedLikelihood(z_pred[:,indices], S_inv[indices,:,:], idx[indices], line_init[indices])
#         return pred_likelihood
    
#     def update(self, c: np.ndarray, state: GaussianParam, z_pred: np.ndarray, S_inv: np.ndarray, line_init: np.ndarray, neg_end: np.ndarray, pos_end: np.ndarray, *args: List) -> GaussianParam:
#         nx, n = state.x.shape
#         state_upd = GaussianParam(np.zeros((nx,n)), np.zeros((n,nx,nx)))
#         init = np.ones(n, dtype=bool)
#         new_neg_end = np.zeros((2,n))
#         new_pos_end = np.zeros((2,n))
#         for i in range(2):
#             indices = c == i
#             if i == 0:
#                 state_upd[indices] = self.meas_model_scatter.update(state[indices], z_pred[:2,indices], S_inv[indices,:2,:2])
#             if i == 1:
#                 state_upd[indices], init[indices], new_neg_end[:,indices], new_pos_end[:,indices] = self.meas_model_line.update(state[indices], z_pred[:,indices], S_inv[indices,:,:], line_init[indices], neg_end[:,indices], pos_end[:,indices])
#         return state_upd, init, new_neg_end, new_pos_end
    
    
#     def curbartureEval(self, z: np.ndarray, s: np.ndarray, *args: List):
#         BS = args[0]
#         xVA = np.array([s[0] + z[0]*np.cos(z[2]),
#                         s[1] + z[0]*np.sin(z[2])])
#         u = (BS-xVA)/np.linalg.norm(BS-xVA)
#         f = 1/2*(BS+xVA)
#         return  xVA + np.dot(f - xVA, u)/np.dot(s - xVA, u)*(s - xVA)
    
#     def curbartureTransform(self, z: np.ndarray, s: np.ndarray, *args: List):
#         n_D = 3
#         zeta = np.sqrt(n_D)*np.concatenate((np.eye(n_D), -np.eye(n_D)), axis=1)
#         factor_R = sqrtm(self.meas_model_scatter.R)
#         xx = np.zeros((3, 2*n_D))
#         Z = factor_R @ zeta + z[:,None]
#         XX = np.zeros((3,3))
#         for i in range(2*n_D):
#             xx[:2,i] = self.curbartureEval(Z[:,i], s, *args)
#             XX[:2,:2] += xx[:2,i,None] @ xx[:2,i,None].T
#         x_return = np.mean(xx, axis=1)
#         P = (XX/(2*n_D) - x_return[:,None] @ x_return[:,None].T)*10
#         return GaussianParam(x_return[:,None], P)
    
#     def createBirthIntensity(self, z: np.ndarray, s: np.ndarray, wp: float, *args: List):
#         _, n = z.shape
#         density = GaussianParam(np.zeros((3, n)), np.zeros((n, 3, 3)))
#         for i in range(n):
#             density[i] = self.curbartureTransform(z[:,i], s, *args)
#         return PPP(wp*np.ones(n), density)
    
    
#     def determineBirthIntensity(self, n_birthModel_sides: int, P_G: float) -> List[PPP]:
#         """Computes the birth intensities along the perimeters of the sensors FOV

#         Args:
#             n_birthModel_sides (int): The number of intensities along one side
#             P_G (float): The containment probability

#         Returns:
#             List[PPP]: List of birth intensities
#         """
#         nx = self._meas_model.nx
#         angle_width = np.abs(self._angle_end - self._angle_start)
#         # Figure how many sections are (a section is 45 degrees)
#         sections = np.ceil(angle_width/(np.pi/4))
#         remainder = angle_width
#         if sections > 1:
#             remainder = angle_width % np.pi/4
#         birth_model_angles = (np.pi/4)/(n_birthModel_sides + 1)
#         # Determine number of birth models along the edges
#         n_birthModel_sides_temp = int(n_birthModel_sides*sections)
#         n_birthModel_sides_temp += int(np.ceil(remainder/birth_model_angles))
#         birth_model_angles = (2*np.pi)/(n_birthModel_sides_temp)
        
#         states = GaussianParam(np.zeros((nx, n_birthModel_sides_temp)), np.zeros((n_birthModel_sides_temp, nx, nx)))
#         birth_model = PPP(np.ones(n_birthModel_sides_temp)*np.log(0.02), states)
#         a = 1
#         b = 0.5
#         b_m_a_cusum = birth_model_angles
#         for i in range(n_birthModel_sides_temp):
#             A = (np.cos(b_m_a_cusum)**2)/(a**2) + np.sin(b_m_a_cusum)**2/(b**2)
#             C = (np.sin(b_m_a_cusum)**2)/(a**2) + np.cos(b_m_a_cusum)**2/(b**2)
#             B = 1/2*(np.sin(2*(b_m_a_cusum))/(a**2) - np.sin(2*(b_m_a_cusum))/(b**2))
#             birth_model.density.P[i] = np.array([
#                 [A, B, 0, 0],
#                 [B, C, 0, 0],
#                 [0, 0, 1, 0],
#                 [0, 0, 0, 1]
#             ])
#             # birth_model.states.x[:,i] = np.array([self._range * np.cos(b_m_a_cusum) + self._state.x[0],
#             #                          self._range * np.sin(b_m_a_cusum) + self._state.x[1],
#             #                          -2e-2*np.cos(b_m_a_cusum),
#             #                          -2e-2*np.sin(b_m_a_cusum)])
#             birth_model.density.x[:,i] = np.array([self._range * np.cos(b_m_a_cusum) + self._state.x[0,0],
#                                      self._range * np.sin(b_m_a_cusum) + self._state.x[1,0],
#                                      0,
#                                      0])
#             b_m_a_cusum += birth_model_angles
#         if not self._complete_observation:
#             a = 2
#             b = 2
#             distance_side = self._range/(n_birthModel_sides + 1)
#             d_s_cusum = distance_side
#             for i in range(n_birthModel_sides):
#                 for value, angle in enumerate(self._angles):
#                     birth_state = GaussianParam(np.zeros((nx,1)), np.zeros((1, nx, nx)))
#                     A = (np.cos(angle - np.pi/4)**2)/(a**2) + np.sin(angle - np.pi/4)**2/(b**2)
#                     C = (np.sin(angle - np.pi/4)**2)/(a**2) + np.cos(angle - np.pi/4)**2/(b**2)
#                     B = np.cos(angle - np.pi/4)*np.sin(angle - np.pi/4)*(1/a**2 - 1/b**2)
#                     birth_state.P[0] = np.array([
#                         [A, B, 0, 0],
#                         [B, C, 0, 0],
#                         [0, 0, 1, 0],
#                         [0, 0, 0, 1]
#                     ])
#                     birth_state.x[:,0] = np.array([d_s_cusum * np.cos(angle) + self._state.x[0],
#                                             d_s_cusum * np.sin(angle) + self._state.x[1],
#                                             (-value)**2 * 2e-2 * np.sin(angle),
#                                             (-value)**2 * (-2e-2) * np.cos(angle)])
#                     birth_model.addComponents(np.log(0.02), birth_state)
#         return birth_model
        
#     def projectBirthIntensity(self, n_birthModel_sides: int, birth_model: List[PPP]) -> List[PPP]:
#         """Projects birth intensity of sensors FOV to world frame (assuming 2D measurements)

#         Args:
#             n_birthModel_sides (int): Number of birth intensities along one side
#             birth_model (List[PPP]): Birth model in sensors FOV

#         Returns:
#             List[PPP]: _description_
#         """
#         return birth_model

#     def inFOV(self, detection: GaussianParam) -> bool:
#         """ Checks whether an object is inside the projected FOV 

#         Args:
#             detection (State): The object information

#         Returns:
#             bool: True if inside the projected FOV
#         """
#         return insidePie(self._angles, self._range, self._state.x[0:2], detection[0:2,:])
    
#     def inScaledFOV(self, detection: GaussianParam) -> np.ndarray:
#         """ Checks whether an object is inside the scaled projected FOV 

#         Args:
#             detection (State): The object information

#         Returns:
#             bool: True if inside the projected FOV
#         """
#         if self._complete_observation:
#             return insidePie(self._angles, self._range * self._scaling_r, self._state.x[0:2], detection[0:2,:])
#         else:
#             return insidePie(self._angles * self._scaling_a, self._range * self._scaling_r, self._state.x[0:2], detection[0:2,:])
    
#     def generateDetection(self, object_Data: ObjectData, k: int, RNG: np.random.Generator) -> np.ndarray[float, float]:
#         """ Provided the object data, this function will draw a random sample from a uniform distributio, if this is smaller than the 
#             detection probability provided at the initialization of the camera object, it will create a measurement pixel that is 
#             perturbed according to a Gaussian distribution whose covariance is that which is provide at the initialization. 
#             Additionally it will generate clutter according to the intensity provided at the initialization. 

#         Args:
#             objectData (ObjectData): The total object data
#             k (int): The current time instant indexing objectData
#             RNG (np.random.Generator): The random number generator used for the complete simulation

#         Returns:
#             np.ndarray[float, float]: A [d x N] array containing all the measurements. N is the sum of true object detection and 
#             clutter
#         """
#         meas_gen = np.zeros(object_Data.N[k], dtype=bool)
#         if object_Data.N[k] > 0:
#             for i in range(object_Data.N[k]):
#                 if self.inFOV(object_Data.states[k,:,i,None]):
#                     meas_gen[i] = RNG.uniform() <= self._P_D
#         meas_gen_no = np.sum(meas_gen)
#         N_c = RNG.poisson(self._lambda_c)
#         meas = np.zeros((self._meas_model.nz, meas_gen_no+N_c))
#         if meas_gen_no:
#             noise = RNG.multivariate_normal(np.zeros(self._meas_model.nz), self._meas_model.R, meas_gen_no).T
#             meas[:,:meas_gen_no] = self._meas_model.h(object_Data.states[k,:,meas_gen].T, np.array([])) + noise
#         r_clutter = RNG.uniform(low=0, high=self._range, size=[1, N_c])
#         a_clutter = RNG.uniform(low=self._angle_end, high=self._angle_start, size=[1, N_c])
#         meas[:,meas_gen_no:] = np.vstack((r_clutter, a_clutter))
#         return meas
    
#     def returnProjectedFOV(self) -> Tuple[str, np.ndarray]:
#         """Returns the projected FOV

#         Returns:
#             np.ndarray: The projected FOV
#         """
#         return "Spherical", self._angles, self._range, self._state.x[0:2]
    
    
    
    
    
    
    

class mmWaveSimple:
    
    def __init__(self, BS_pos: np.ndarray, sigma_tau: float, sigma_aod: float, sigma_aoa: float, P_D: float, lambda_c: float,
                 state_signature: np.ndarray):
        #TODO: Make more general: look at the state signature and expect to supply constant covariance information on states except "x"
        # and "y" which are computed here. Maybe determine at each time instant
        # Compute radi of the sides. Depending on number of Gaussian Components in the birth intensity, the radi will change
        self.meas_model_line = mmWaveLine(BS_pos, sigma_tau, sigma_aod, sigma_aoa, state_signature)
        self.meas_model_scatter = mmWaveScatter(BS_pos, sigma_tau, sigma_aod, sigma_aoa, state_signature)
        self.P_D = P_D
        self.lambda_c = lambda_c
        
        
    def predict(self, state: GaussianParam, cl: np.ndarray):
        pass
        
    def computePredictedPriorParameters(self, idx: np.ndarray, c: np.ndarray, w: np.ndarray, state: GaussianParam,
                                        z: np.ndarray, UE: np.ndarray, *args: List):
        nx, n = state.x.shape
        nz, nZ = z.shape
        ns = UE.size
        # Create repeated values for scatter points (they may need to spawn into lines)
        repeat_vector = np.ones(n, dtype=int)
        repeat_vector[c == 0] = 2
        n_new = np.sum(repeat_vector)
        # Now repeat the scatter points
        c_temp_repeated = np.repeat(c, repeat_vector)
        idx_repeat_temp = np.repeat(idx, repeat_vector)
        # Indices of the new repeated class vector (to be used after computation of predicted values)
        c_new_line = np.cumsum(repeat_vector)[repeat_vector==2] - 1
        c_new_line_bool = np.zeros(n_new, dtype=bool)
        c_new_line_bool[c_new_line] = True
        # Now repeat according to the number of measurements
        c_repeat = np.repeat(c_temp_repeated, nZ)
        idx_repeat = np.repeat(idx_repeat_temp, nZ)
        state_repeat = state[idx_repeat]
        w_repeat = w[idx_repeat]
        # Tile measurements
        z_tile = np.tile(z, n_new)
        # Simply repeat the vehicle measurements for easier array handling
        z_hat = np.zeros((nz, n_new*nZ))
        S = np.zeros((n_new*nZ, nx, nx))
        K = np.zeros((n_new*nZ, nx, nz ))
        S_inv = np.zeros((n_new*nZ, nx, nx))
        if n_new:
            for i in range(2):
                indices = c_repeat == i
                if i == 0 and np.sum(indices):
                    z_hat[:,indices], K[indices, :, :], S[indices,:,:], S_inv[indices,:,:] \
                        = self.meas_model_scatter.computePredictedPriorParameters(state_repeat[indices], z_tile[:,indices], UE, *args)
                if i == 1 and np.sum(indices):
                    z_hat[:,indices], K[indices, :, :], S[indices,:,:], S_inv[indices,:,:] \
                        = self.meas_model_line.computePredictedPriorParameters(state_repeat[indices], z_tile[:,indices], UE, *args)
        # # Finally, load the currect new class labels
        # c_repeat[c_new_line] = 1
        return n_new, w_repeat, state_repeat, z_hat, K, S, S_inv, z_tile, c_repeat, c_new_line_bool
        
    def ellipsoidalGating(self, c: np.ndarray, z: np.ndarray, z_pred: np.ndarray, S_inv: np.ndarray, gating_prob: float, *args: List):
        _, n_repeat = z_pred.shape
        meas_in_gate = np.zeros(n_repeat, dtype=bool)
        for i in range(2):
            indices = c == i
            d_squared = (np.transpose(z_pred[:,indices].T[:,:,None], axes=(0,2,1)) @ (S_inv[indices,:,:] @ z_pred[:,indices].T[:,:,None])).flatten()
            if i == 0:
                gating_size = chi2.ppf(gating_prob, 1)
            elif i == 1:
                gating_size = chi2.ppf(gating_prob, 2)
            meas_in_gate[indices] = d_squared <= gating_size
        z_in_gate = z[:,meas_in_gate]
        return z_in_gate, meas_in_gate
    
    def predictedLikelihood(self, c: np.ndarray, z: np.ndarray, z_pred: np.ndarray, S: np.ndarray, idx: np.ndarray, *args):
        _, n = z_pred.shape
        pred_likelihood = np.zeros(n)
        for i in range(2):
            indices = c == i
            if i == 0:
                pred_likelihood[indices] = self.meas_model_scatter.predictedLikelihood(z[:,indices], z_pred[:,indices], S[indices,:,:], idx[indices], np.array([0,1,1],dtype=bool))
            elif i == 1:
                pred_likelihood[indices] = self.meas_model_line.predictedLikelihood(z[:,indices], z_pred[:,indices], S[indices,:,:], idx[indices], np.array([0,1,1],dtype=bool))
        return pred_likelihood
    
    def update(self, c: np.ndarray, state: GaussianParam, z: np.ndarray, z_pred: np.ndarray, K:np.ndarray, S:np.ndarray, *args: List) -> GaussianParam:
        nx, n = state.x.shape
        state_upd = GaussianParam(np.zeros((nx,n)), np.zeros((n,nx,nx)))
        for i in range(2):
            indices = c == i
            if i == 0:
                state_upd[indices] = self.meas_model_scatter.curbartureUpdate(state[indices], z[:,indices], z_pred[:,indices], K[indices,:,:], S[indices,:,:])
            elif i == 1:
                state_upd[indices] = self.meas_model_line.curbartureUpdate(state[indices], z[:,indices], z_pred[:,indices], K[indices,:,:], S[indices,:,:])
        return state_upd
    
    def merge(self, c: np.ndarray, w: np.ndarray, state: GaussianParam, reduction: Reduction, rad_sel: np.ndarray, no_birth_model: int=0):
        nx, n = state.x.shape
        if len(w) > 1:
            new_w = np.zeros(0)
            new_density = GaussianParam(np.zeros((nx,0)), np.zeros((0,nx,nx)))
            new_c = np.zeros(0, dtype=int)
            for i in range(2):
                indices = c == i
                if i == 0:
                    temp = state[indices]
                    temp = GaussianParam(temp.x[:2,:], temp.P[:,:2,:2])
                    temp_w, temp_density, _ = HypothesisReduction.merge(w[indices], temp, 
                                                                                reduction.merging_threshold, GaussianDensity, np.array([False, False]), no_birth_model)
                    n_new = temp_density.x.shape[1]
                    temp_x = np.zeros((3, n_new))
                    temp_P = np.zeros((n_new,3,3))
                    temp_x[:2,:] = temp_density.x
                    temp_P[:,:2,:2] = temp_density.P
                    temp_density = GaussianParam(temp_x, temp_P)
                elif i == 1:
                    temp_w, temp_density, _ = HypothesisReduction.merge(w[indices], state[indices], 
                                                                                reduction.merging_threshold, GaussianDensity, rad_sel, no_birth_model)
                    # temp_w, temp_density, _ = self.meas_model_line.merge(w[indices], state[indices], reduction.merging_threshold, rad_sel, GaussianDensity, normalizeLogWeights)
                new_w = np.append(new_w, temp_w)
                new_density.extend(temp_density)
                new_c = np.append(new_c, np.ones(np.sum(temp_w.size), dtype=int)*i)
                # birth_model_used += birth_model_used_temp
            return new_w, new_density, new_c
        else:
            return w, state, c
    
    def curbartureEval(self, UE: np.ndarray, z: np.ndarray, s: np.ndarray, *args: List):
        BS = args[0]
        xVA = np.array([UE[0] + z[0]*np.cos(z[2]),
                        UE[1] + z[0]*np.sin(z[2])])
        u = (BS-xVA)/np.linalg.norm(BS-xVA)
        f = 1/2*(BS+xVA)
        return  xVA + np.vdot(f - xVA, u)/np.vdot(UE[0:2] - xVA, u)*(UE[0:2] - xVA)
    
    def curbartureTransform(self, UE: np.ndarray, z: np.ndarray, *args: List):
        n_D = 3
        BS = args[0]
        c = args[1]
        zeta = np.sqrt(n_D)*np.concatenate((np.eye(n_D), -np.eye(n_D)), axis=1)
        C = np.linalg.inv(self.meas_model_scatter.R)
        factor_R = sqrtm(self.meas_model_scatter.R)
        xx = np.zeros((2, 2*n_D))
        Z = factor_R @ zeta + z[:,None]
        XX = np.zeros((3,3))
        rad_sel = np.array([0, 1, 1], dtype=bool)
        for i in range(2*n_D):
            x_0 = self.curbartureEval(UE, Z[:,i], *args)
            f_eval = self.meas_model_scatter.h(UE, BS, x_0, c)
            A = self.JacobianFD(self.meas_model_scatter.h, f_eval, UE, np.array([0, 1, 1], dtype=bool), BS, x_0, c)[0]
            Gx = np.zeros((0))
            Gx = np.append(Gx, subtractState(f_eval, Z[:,i,None], rad_sel).T @ C @ subtractState(f_eval, Z[:,i,None], rad_sel))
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
                B = - A @ x_0 + f_eval - Z[:,i,None]
                BM_hat = K @ (-A.T @ C @ B - A.T @ C.T @ B)
                x_stack = np.concatenate((x_stack, ((1-alpha)*x_0 + alpha*BM_hat)), axis=1)
                x_0 = x_stack[:, iter, None]
                f_eval = self.meas_model_scatter.h(UE, BS, x_0, c)
                A = self.JacobianFD(self.meas_model_scatter.h, f_eval, UE, np.array([0, 1, 1], dtype=bool), BS, x_0, c)[0]
                Gx = np.append(Gx, subtractState(f_eval, Z[:,i,None], rad_sel).T @ C @ subtractState(f_eval, Z[:,i,None], rad_sel))
            xx[:,i] = x_stack[:, iter-1]
        x_return = np.mean(xx, axis=1)
        XX = xx @ xx.T
        P = (XX/(2*n_D) - x_return[:,None] @ x_return[:,None].T)
        P = np.diag(np.diag(P))
        P_temp = np.zeros((1,3,3))
        P_temp[0,:2,:2] = P
        return GaussianParam(np.concatenate((x_return[:,None], np.zeros((1,1))), axis=0), P_temp)
    
    
    def createBirthIntensity(self, UE: np.ndarray, z: np.ndarray, wp: float, *args: List):
        _, n = z.shape
        density = GaussianParam(np.zeros((3, n)), np.zeros((n, 3, 3)))
        for i in range(n):
            density[i] = self.curbartureTransform(UE, z[:,i], *args)
        return PPP(wp*np.ones(n), density)
    
    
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


        