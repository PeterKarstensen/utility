from typing import List, Tuple, Dict, Union
import numpy as np
from numpy import linalg
from numpy.fft import fft
from scipy.stats import multivariate_normal
from scipy.linalg import block_diag
import scipy.special as sc
import scipy.linalg as scp_l

from utility.utility.Structs import GaussianParam, PPP, FUSION, ORIGIN, GGIWParam
from utility.utility.normalizeLogWeights import normalizeLogWeights
from utility.utility.geometry import wrappingPi, subtractState
from utility.models.motionModels import MotionModel
from utility.models.measModels import MeasModel, Measurement


class GaussianDensity:
    
    
    @staticmethod
    def expected_value(state: GaussianParam) -> np.array:
        return state.x
    
    @staticmethod
    def covariance(state: GaussianParam) -> np.array:
        return state.P
    
    @staticmethod
    def predict(state: GaussianParam, u: np.ndarray, motion_model: MotionModel) -> GaussianParam:
        """Kalman prediction

        Args:
            state (State): State structure containing information about posterior from previous time step
            u (np.ndarray): Input information
            d (np.ndarray): Disturbance information 
            motionmodel (ConstantVelocity): Motionmodel describing transition density

        Returns:
            State: Prior in update step
        """
        _, _, _, F, G, G_d = motion_model.linearize(state.x, u)
        P_kkm1 = F @ state.P @ np.transpose(F, axes=(0,2,1))
        state_pred = GaussianParam(
                           motion_model.f(state.x, u),
                           P_kkm1 + motion_model.Q
                          )
        state_pred.resetPInv()
        state_pred.resetDet()
        
        return state_pred, P_kkm1
    
    @staticmethod
    def computePredictedPriorParameters(state_pred: GaussianParam, meas_model: Union[Dict[MeasModel, MeasModel], MeasModel],
                                        meas: Union[np.ndarray, Measurement], *args) \
                -> Tuple[Union[Dict[MeasModel, np.ndarray], np.ndarray],
                         Union[Dict[MeasModel, np.ndarray], np.ndarray],
                         Union[Dict[MeasModel, np.ndarray], np.ndarray],
                         Union[Dict[MeasModel, np.ndarray], np.ndarray]]:
        """ Computes the predicted prior parameters, z_hat and S

        Args:
            state_pred (State): The prior state information
            meas_model (MeasModel): The measurement model

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: z_hat, S, H 
        """
        if isinstance(meas_model, dict):
            z_hat = dict()
            H = dict()
            S = dict()
            S_inv = dict()
            for origin, meas_model_type in zip(meas.origin, meas.measurement_model):
                if "R" in origin:
                    environment = args[0]
                    H[origin], _ = meas_model[meas_model_type].linearize(state_pred.x, np.array([]), environment[origin].x)
                    z_hat[origin] = meas_model[meas_model_type].h(state_pred.x, np.array([]), environment[origin].x)
                else:
                    H[origin], _ = meas_model[meas_model_type].linearize(state_pred.x, np.array([]))
                    z_hat[origin] = meas_model[meas_model_type].h(state_pred.x, np.array([]))
                S[origin] = H[origin] @ state_pred.P @ H[origin].T + meas_model[meas_model_type].R
                S[origin] = (S[origin] + S[origin].T)/2
                S_inv[origin] = np.linalg.inv(S[origin])
        else:
            H, _ = meas_model.linearize(state_pred.x, np.zeros((0, 0)), *args)
            S = (H @ state_pred.P @ np.transpose(H, axes=(0,2,1))) + meas_model.R
            # S = (S + S.T)/2
            z_hat = meas_model.h(state_pred.x, np.array([]), *args)
            S_inv = np.linalg.inv(S)
        return z_hat, S, S_inv, H
        
        
    @staticmethod
    def predictParticle(state: np.ndarray, u: np.ndarray, motion_model: MotionModel) -> np.ndarray:
        nx, n = state.shape
        return motion_model.f(state, u) + np.random.multivariate_normal(np.zeros(nx), motion_model.Q, n).T
    
    @staticmethod
    def update(state_pred: GaussianParam, meas: np.ndarray, meas_model: MeasModel,
               z_pred: np.ndarray, S_inv: np.ndarray, H: np.ndarray, *args) -> GaussianParam:
        """Kalman update. Checks only z_pred to be None, if so, also assumes that S is None. 

        Args:
            state_pred (State): State structure with prior information
            meas (np.array): Measurements with dimensions [nz x 1]
            measmodel (MeasModel): A measurement model with measurement density
            z_pred (np.ndarray): The predicted prior. Defaults to None.
            S (np.ndarray): The predicted prior covariance. Defaults to None.

        Returns:
            State: State structure with posterior information
        """
        K = (state_pred.P @ np.transpose(H, axes=(0,2,1))) @ S_inv
        # Handle states with radians as units
        r_sel = meas_model.radian_sel
        z_diff = subtractState(meas, z_pred, r_sel)
        x_upd = state_pred.x + K @ z_diff
        P_upd = (np.eye(state_pred.nx) - K @ H) @ state_pred.P
        # P_upd = (P_upd + P_upd.T)/2
        
        state_upd = GaussianParam(x_upd, P_upd)
        return state_upd
    
    
    @staticmethod
    def updateLoop(state_pred: GaussianParam, meas: np.ndarray, meas_model: MeasModel,
                   z_pred: np.ndarray, S_inv: np.ndarray, H: np.ndarray, *args) -> GaussianParam:
        """Kalman update. Checks only z_pred to be None, if so, also assumes that S is None. 

        Args:
            state_pred (State): State structure with prior information
            meas (np.array): Measurements with dimensions [nz x 1]
            measmodel (MeasModel): A measurement model with measurement density
            z_pred (np.ndarray): The predicted prior. Defaults to None.
            S (np.ndarray): The predicted prior covariance. Defaults to None.

        Returns:
            State: State structure with posterior information
        """
        n, _, _ = meas.shape
        K = (state_pred.P @ np.transpose(H, axes=(0,2,1))) @ S_inv
        # Handle states with radians as units
        r_sel = meas_model.radian_sel
        z_diff = subtractState(meas, z_pred, r_sel)
        P_upd = (np.eye(state_pred.nx) - K @ H) @ state_pred.P
        P_upd = np.repeat(P_upd, n, axis=0)
        x_upd = state_pred.x + K @ z_diff
        # P_upd = (P_upd + P_upd.T)/2
        
        state_upd = GaussianParam(x_upd, P_upd)
        return state_upd
    
    
    @staticmethod 
    def updateParticle(state: np.ndarray, w: float, meas: Measurement, args) -> float:
        nx, n = state.shape
        z_pred = np.zeros((len(meas.z),n))
        RS = list()
        tail = 0
        for origin, meas_model in zip(meas.origin, meas.measurement_model):
            head = tail + meas_model.d
            z_pred[tail:head,:] = meas_model.h(state, np.array([]), args.get(origin, None))
            RS.append(meas_model.R)
            tail = head
        R = block_diag(*RS)
        return w * multivariate_normal.pdf(x=z_pred.T, mean=meas.z, cov=R)

    @staticmethod
    def normalizeParticleWeight(w: np.ndarray) -> np.ndarray:
        return w/np.sum(w)
    
    @staticmethod
    def predictedLikelihood(meas: Measurement, z_pred: Dict[MeasModel, np.ndarray], S: Dict[MeasModel, np.ndarray], idx: np.ndarray, rad_sel: np.ndarray, *args):
        if isinstance(meas, Measurement):
            pred_likeli = np.zeros(meas.size)
            for idx, origin in enumerate(meas.origin):
                pred_likeli[idx] = np.log(multivariate_normal.pdf(x=meas.z[:,idx].T, mean=z_pred[origin], cov=S[origin])) 
        else:
            n,nz,_ = z_pred.shape
            _, u_idx, cnt = np.unique(idx, return_index=True, return_counts=True)
            pred_likeli = np.zeros(n)
            for i in range(len(u_idx)):
                z_diff = np.zeros((cnt[i], nz, 1))
                z_diff[:,rad_sel] = wrappingPi(meas[u_idx[i]:u_idx[i]+cnt[i],rad_sel], z_pred[u_idx[i],rad_sel])
                # Other states; normal subtraction
                z_diff[:,~rad_sel] = meas[u_idx[i]:u_idx[i]+cnt[i],~rad_sel] - z_pred[u_idx[i],~rad_sel]
                pred_likeli[u_idx[i]:u_idx[i]+cnt[i]] = np.log(multivariate_normal.pdf(x=z_diff.squeeze(), mean=np.zeros(nz), cov=S[u_idx[i],:,:])) 
        return pred_likeli
    
    @staticmethod
    def predictedLikelihoodSimple(z: np.ndarray, z_pred: np.ndarray, S: np.ndarray, rad_sel: np.ndarray, *args):
        n, nz, _ = z.shape
        z_diff = np.zeros((n, nz, 1))
        z_diff[:,rad_sel] = wrappingPi(z[:,rad_sel], z_pred[:,rad_sel])
        # Other states; normal subtraction
        z_diff[:,~rad_sel] = z[:,~rad_sel] - z_pred[:,~rad_sel]
        return np.log(multivariate_normal.pdf(x=z_diff.squeeze(), mean=np.zeros(nz), cov=S)) 
        
    @staticmethod
    def ellipsoidalGating(state_pred: GaussianParam, meas: Union[Measurement, np.ndarray], 
                          meas_model: MeasModel,
                          gating_size: float,
                          z_pred: Union[Dict[MeasModel, np.ndarray], np.ndarray],
                          S_inv: Union[Dict[MeasModel, np.ndarray], np.ndarray],
                          *args) -> Tuple[Measurement, np.ndarray]:
        if isinstance(meas, Measurement):
            n_z = meas.size
            # _, n_meas = np.shape(meas)
            meas_in_gate = np.full(n_z, False)
            
            for i in range(n_z):
                origin = meas.origin[i]
                key, _ = origin
                # Handle states with radians as units
                r_sel = meas_model[key].radian_sel
                z_diff = subtractState(meas.z[:,i], z_pred[origin], r_sel)
                d_squared = z_diff.T @ S_inv[origin] @ z_diff
                meas_in_gate[i] = float(d_squared) <= gating_size
            z_in_gate = meas.z[:, meas_in_gate]
            origin = meas.origin[meas_in_gate]
            z_in_gate = Measurement(z_in_gate, origin)
        else:
            n_meas,_, _ = meas.shape
            r_sel = meas_model.radian_sel
            z_diff = subtractState(meas, z_pred, r_sel)
            # All an effort to convert z_diff to have the correct dimensions according to S_inv \in [n, nz, nz], where z_diff \in [nz, n]
            d_squared = (np.transpose(z_diff, axes=(0,2,1)) @ (S_inv @ z_diff)).flatten()
            meas_in_gate = d_squared <= gating_size
            z_in_gate = meas[meas_in_gate,:]
            # for i in range(n_meas):
            #     # Handle states with radians as units
            #     r_sel = meas_model.radian_sel
            #     z_diff = subtractState(meas[:,i], z_pred, r_sel)
            #     d_squared = z_diff.T @ S_inv @ z_diff
            #     meas_in_gate[i] = float(d_squared) <= gating_size
            # z_in_gate = meas[:, meas_in_gate]
            
        return z_in_gate, meas_in_gate
    
    
    @staticmethod
    def momentMatching(w: np.ndarray, states: GaussianParam) -> GaussianParam:
        w_len = len(w)
        if w_len == 1:
            return states
        
        w_dec = np.exp(w)
        w_dec_sum = np.sum(w_dec)
        # Compute x
        x = np.sum(w_dec[:,None,None]*states.x, axis=0,keepdims=True)/w_dec_sum
        # Compute spread
        temp = x - states.x
        # Compute covariance
        P = np.sum(w_dec[:,None,None]*(states.P + temp @ np.transpose(temp, axes=[0,2,1])),axis=0, keepdims=True)/w_dec_sum
        state = GaussianParam(x, P)
        return state
    
    
    @staticmethod
    def momentMatchingDirect(w: np.ndarray, x: np.ndarray, P: np.ndarray) -> GaussianParam:
        w_len = len(w)
        if w_len == 1:
            return x, P
        
        w_dec = np.exp(w)
        w_dec_sum = np.sum(w_dec)
        # Compute x
        x_new = np.sum(w_dec[:,None,None]*x, axis=0,keepdims=True)/w_dec_sum
        # Compute spread
        temp = x_new - x
        # Compute covariance
        P_new = np.sum(w_dec[:,None,None]*(P + temp @ np.transpose(temp, axes=[0,2,1])),axis=0, keepdims=True)/w_dec_sum
        return x_new, P_new
    
    
    @staticmethod
    def mixtureReduction(w: np.ndarray, states: List[GaussianParam], unmatched_vec: np.ndarray, threshold: float, rad_sel: np.ndarray, no_birth_model: int=None) \
            -> Tuple[np.ndarray, List[GaussianParam], int]:
        
        w_len = len(w)
        if w_len <= 1:
            return w, states, unmatched_vec, 0
        
        birth_model_used = 0
        eps = np.finfo(float).eps
        states_hat: GaussianParam = GaussianParam(np.zeros((0,states.nx, 1)), np.zeros((0, states.nx, states.nx)))
        w_hat = np.array([])
        unmatched_hat = np.array([], dtype=bool)
        
        I = np.arange(0, w_len)
        el = 1
        
        while I.size != 0:
            j = np.argmax(w)
            val, _, _ = GaussianDensity.mahalanobisDistance(states[I], states[j], rad_sel, True)
            sel_idx = val < threshold
            I_subset = I[sel_idx]
            if no_birth_model:
                criteria = (I_subset != j) & (I_subset < no_birth_model)
                birth_model_used += np.sum(criteria)
            
            temp, w_hat_temp = normalizeLogWeights(w[I_subset])
            states_hat_temp = GaussianDensity.momentMatching(temp, states[I_subset])
            
            if w_hat_temp > 0:
                w_hat_temp = 0
                
            w_hat = np.append(w_hat, w_hat_temp)
            states_hat.extend(states_hat_temp)
            unmatched_hat = np.append(unmatched_hat, np.sum(unmatched_vec[I_subset], dtype=bool))
            
            I = np.setdiff1d(I, I_subset)
            
            w[I_subset] = np.log(eps)
            el = el + 1
        return w_hat, states_hat, unmatched_hat, birth_model_used
            
            
    @staticmethod
    def relativeEntropy(idx: np.ndarray, s0: GaussianParam, s1: GaussianParam, rad_sel: np.ndarray) -> float:
        s1_P = s1.P[np.ix_(np.arange(s1.n),idx,idx)]
        s0_P = s0.P[np.ix_(np.arange(s0.n),idx,idx)]
        s1_P_inv = np.linalg.inv(s1_P)
        x_diff = subtractState(s1.x[:,idx], s0.x[:,idx], rad_sel)
        return 1/2 * (np.trace(s1_P_inv @ s0_P, axis1=1, axis2=2) - idx.size + (np.transpose(x_diff, axes=[0,2,1]) @ s1_P_inv @ x_diff).flatten() + \
                            np.log(np.linalg.det(s1_P)/np.linalg.det(s0_P)))
    
    @staticmethod
    def relativeEntropySymmetrised(idx: np.ndarray, s0: GaussianParam, s1: GaussianParam, rad_sel: np.ndarray) -> float:
        KL12 = GaussianDensity.relativeEntropy(idx, s0, s1, rad_sel)
        KL21 = GaussianDensity.relativeEntropy(idx, s1, s0, rad_sel)
        return (KL12 + KL21)/2
    
    @staticmethod
    def mahalanobisDistance(idx: np.ndarray, s0: GaussianParam, s1: GaussianParam, rad_sel: np.ndarray, correct: bool = False) -> float:
        # Handle states with radians as units
        n_s0 = s0.n
        n_s1 = s1.n
        if correct:
            x_diff = subtractState(s0.x[:,idx], s1.x[:,idx], rad_sel)
            temp_P = s0.P[np.ix_(np.arange(n_s0),idx,idx)] + s1.P[np.ix_(np.arange(n_s1),idx,idx)]
            val = (np.transpose(x_diff, axes=(0,2,1)) @ np.linalg.inv(temp_P) @ x_diff).flatten()
            return val, x_diff, temp_P
        else:
            x_diff = subtractState(s0.x[:,idx], s1.x[:,idx], rad_sel)
            # val = (np.transpose(x_diff.T[:,:,None], axes=(0,2,1)) @ (np.linalg.inv(s0.P) @ x_diff.T[:,:,None])).flatten()
            val = (np.transpose(x_diff, axes=(0,2,1)) @ np.linalg.inv(s0.P[np.ix_(np.arange(n_s0),idx,idx)]) @ x_diff).flatten()
            return val, x_diff, None

        
    @staticmethod
    def bhattacharyyaDistance(s0: GaussianParam, s1: GaussianParam, rad_sel: np.ndarray) -> float:
        # Handle states with radians as units
        x_diff = subtractState(s0.x, s1.x, rad_sel)
        P_tot = (s0.P + s1.P)/2
        return float(1/8 * x_diff.T @ np.linalg.inv(P_tot) @ x_diff + 1/2*np.log(np.linalg.det(P_tot)/np.sqrt(np.linalg.det(s0.P)*np.linalg.det(s1.P))))
    
    @staticmethod
    def hellingerDistance(s0: GaussianParam, s1: GaussianParam, rad_sel: np.ndarray) -> float:
        x_diff = subtractState(s0.x, s1.x, rad_sel)
        P_tot = (s0.P + s1.P)/2
        return 1 - np.power(linalg.det(s0.P), 1/4)*np.power(linalg.det(s1.P), 1/4)/np.sqrt(linalg.det(P_tot)) * np.exp(-1/8*x_diff@linalg.inv(P_tot)@x_diff)
        
    
    @staticmethod
    def geometricAverage(omega: np.ndarray[float, float], s: List[GaussianParam], w: np.ndarray[float, float] = None) -> PPP:
        """ Also known as the Covariance Intersection """
        
        def kappa(omega, P):
            return np.linalg.det(2*np.pi*P/omega)**(1/2)/(np.linalg.det(2*np.pi*P)**(omega/2))
        
        s_fused = GaussianParam(
                        np.zeros((1, s[0].nx, 1)),
                        np.zeros((1, s[0].nx, s[0].nx))
                       )
        n = s.n
        for i in range(n):
            temp = omega[i] * s[i].PInv()
            s_fused.P += temp
            s_fused.x += (temp @ s[i].x)
            # s_fused.appendOptionalInfo(s[i])
        s_fused.P = np.linalg.inv(s_fused.P)
        s_fused.x = (s_fused.P @ s_fused.x)
        w_fused = None
        if type(w) == np.ndarray:
            w = np.exp(w)
            w_fused = 1
            for i in range(n):
                w_fused *= w[i]**omega[i] * kappa(omega[i], s[i].P)
                for j in range(i+1, n, 1):
                    w_fused *= multivariate_normal.pdf(x=(s[i].x - s[j].x).T.flatten(), mean=np.zeros(s[0].nx), cov=(s[i].P/omega[i] + s[j].P/omega[j])[0]) 
            w_fused = np.log(w_fused)
        return PPP(w_fused, s_fused)
           
    @staticmethod
    def GJSDivergence(s0: GaussianParam, s1: GaussianParam, w0: float, w1: float, a: float):
        ppp = GaussianDensity.geometricAverage([1-a, a], [s0, s1], [w0, w1])
        sa = ppp.density[0]
        return (1-a) * GaussianDensity.relativeEntropy(s0, sa) + a * GaussianDensity.relativeEntropy(s1, sa) 
    
    @staticmethod
    def AJSDivergence(s0: GaussianParam, s1: GaussianParam, w0: float, w1: float, a: float):
        sa = GaussianDensity.momentMatching(np.array([np.log(1-a), np.log(a)]), [s0, s1], None)
        # sa_x = s0.x*(1-a) + s1.x*a
        # tmp = np.expand_dims(sa_x, 1)
        # sa = State(s0.n, 
        #            sa_x,
        #            s0.P*(1-a) + s1.P*a + tmp @ tmp.T)
        return (1-a) * GaussianDensity.relativeEntropy(s0, sa) + a * GaussianDensity.relativeEntropy(s1, sa) 



### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###


class GaussianDensity5GmmWave:
    
    
    @staticmethod
    def expected_value(state: GaussianParam) -> np.array:
        return state.x
    
    @staticmethod
    def covariance(state: GaussianParam) -> np.array:
        return state.P
    
    @staticmethod
    def predict(state: GaussianParam, u: np.ndarray, motion_model: MotionModel) -> GaussianParam:
        """Kalman prediction

        Args:
            state (State): State structure containing information about posterior from previous time step
            u (np.ndarray): Input information
            d (np.ndarray): Disturbance information 
            motionmodel (ConstantVelocity): Motionmodel describing transition density

        Returns:
            State: Prior in update step
        """
        #TODO: Check first state, which determines the class {BS, SCATTER, SURFACE}
        # Should for SCATTER generate a possiblity of generating a SURFACE class when log of determinant is above a threshold
        # 
        _, _, _, F, G, G_d = motion_model.linearize(state.x, u)
        state_pred = GaussianParam(
                           motion_model.f(state.x, u),
                           F @ state.P @ np.transpose(F, axes=(0,2,1)) + motion_model.Q
                          )
        state_pred.resetPInv()
        state_pred.resetDet()
        return state_pred
    
    @staticmethod
    def computePredictedPriorParameters(state_pred: GaussianParam, meas_model: MeasModel,
                                        meas: np.ndarray, *args) \
                -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ Computes the predicted prior parameters, z_hat and S

        Args:
            state_pred (State): The prior state information
            meas_model (MeasModel): The measurement model

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: z_hat, S, H 
        """
        H, _ = meas_model.linearize(state_pred.x, np.zeros((0, 0)))
        S = (H @ state_pred.P @ np.transpose(H, axes=(0,2,1))) + meas_model.R
        # S = (S + S.T)/2
        z_hat = meas_model.h(state_pred.x, np.array([]))
        S_inv = np.linalg.inv(S)
        return z_hat, S, S_inv, H
        
        
    @staticmethod
    def predictParticle(state: np.ndarray, u: np.ndarray, motion_model: MotionModel) -> np.ndarray:
        nx, n = state.shape
        return motion_model.f(state, u) + np.random.multivariate_normal(np.zeros(nx), motion_model.Q, n).T
    
    @staticmethod
    def update(state_pred: GaussianParam, meas: np.ndarray, meas_model: MeasModel,
               z_pred: np.ndarray, S_inv: np.ndarray, H: np.ndarray, *args) -> GaussianParam:
        """Kalman update. Checks only z_pred to be None, if so, also assumes that S is None. 

        Args:
            state_pred (State): State structure with prior information
            meas (np.array): Measurements with dimensions [nz x 1]
            measmodel (MeasModel): A measurement model with measurement density
            z_pred (np.ndarray): The predicted prior. Defaults to None.
            S (np.ndarray): The predicted prior covariance. Defaults to None.

        Returns:
            State: State structure with posterior information
        """
        K = (state_pred.P @ np.transpose(H, axes=(0,2,1))) @ S_inv
        # Handle states with radians as units
        r_sel = meas_model.radian_sel
        z_diff = subtractState(meas, z_pred, r_sel)
        x_upd = state_pred.x + (K @ z_diff.T[:,:,None])[:,:,0].T
        P_upd = (np.eye(state_pred.nx) - K @ H) @ state_pred.P
        # P_upd = (P_upd + P_upd.T)/2
        
        state_upd = GaussianParam(x_upd, P_upd)
        return state_upd
    
    @staticmethod 
    def updateParticle(state: np.ndarray, w: float, meas: Measurement, args) -> float:
        nx, n = state.shape
        z_pred = np.zeros((len(meas.z),n))
        RS = list()
        tail = 0
        for origin, meas_model in zip(meas.origin, meas.measurement_model):
            head = tail + meas_model.d
            z_pred[tail:head,:] = meas_model.h(state, np.array([]), args.get(origin, None))
            RS.append(meas_model.R)
            tail = head
        R = block_diag(*RS)
        return w * multivariate_normal.pdf(x=z_pred.T, mean=meas.z, cov=R)

    @staticmethod
    def normalizeParticleWeight(w: np.ndarray) -> np.ndarray:
        return w/np.sum(w)
    
    @staticmethod
    def predictedLikelihood(meas: Measurement, z_pred: Dict[MeasModel, np.ndarray], S: Dict[MeasModel, np.ndarray], idx: np.ndarray, rad_sel: np.ndarray, *args):
        if isinstance(meas, Measurement):
            pred_likeli = np.zeros(meas.size)
            for idx, origin in enumerate(meas.origin):
                pred_likeli[idx] = np.log(multivariate_normal.pdf(x=meas.z[:,idx].T, mean=z_pred[origin], cov=S[origin])) 
        else:
            nz, n = z_pred.shape
            _, u_idx, cnt = np.unique(idx, return_index=True, return_counts=True)
            pred_likeli = np.zeros(n)
            for i in range(len(u_idx)):
                z_diff = np.zeros((nz, cnt[i]))
                z_diff[rad_sel,:] = wrappingPi(meas[rad_sel,u_idx[i]:u_idx[i]+cnt[i]], z_pred[None,rad_sel,u_idx[i]])
                # Other states; normal subtraction
                z_diff[~rad_sel] = meas[~rad_sel,u_idx[i]:u_idx[i]+cnt[i]] - z_pred[~rad_sel,u_idx[i],None]
                pred_likeli[u_idx[i]:u_idx[i]+cnt[i]] = np.log(multivariate_normal.pdf(x=z_diff.T, mean=np.zeros(nz), cov=S[u_idx[i],:,:])) 
        return pred_likeli
        
    @staticmethod
    def ellipsoidalGating(state_pred: GaussianParam, meas: Union[Measurement, np.ndarray], 
                          meas_model: MeasModel,
                          gating_size: float,
                          z_pred: Union[Dict[MeasModel, np.ndarray], np.ndarray],
                          S_inv: Union[Dict[MeasModel, np.ndarray], np.ndarray],
                          *args) -> Tuple[Measurement, np.ndarray]:
        if isinstance(meas, Measurement):
            n_z = meas.size
            # _, n_meas = np.shape(meas)
            meas_in_gate = np.full(n_z, False)
            
            for i in range(n_z):
                origin = meas.origin[i]
                key, _ = origin
                # Handle states with radians as units
                r_sel = meas_model[key].radian_sel
                z_diff = subtractState(meas.z[:,i], z_pred[origin], r_sel)
                d_squared = z_diff.T @ S_inv[origin] @ z_diff
                meas_in_gate[i] = float(d_squared) <= gating_size
            z_in_gate = meas.z[:, meas_in_gate]
            origin = meas.origin[meas_in_gate]
            z_in_gate = Measurement(z_in_gate, origin)
        else:
            _, n_meas = meas.shape
            r_sel = meas_model.radian_sel
            z_diff = subtractState(meas, z_pred, r_sel)
            # All an effort to convert z_diff to have the correct dimensions according to S_inv \in [n, nz, nz], where z_diff \in [nz, n]
            d_squared = (np.transpose(z_diff.T[:,:,None], axes=(0,2,1)) @ (S_inv @ z_diff.T[:,:,None])).flatten()
            meas_in_gate = d_squared <= gating_size
            z_in_gate = meas[:, meas_in_gate]
            # for i in range(n_meas):
            #     # Handle states with radians as units
            #     r_sel = meas_model.radian_sel
            #     z_diff = subtractState(meas[:,i], z_pred, r_sel)
            #     d_squared = z_diff.T @ S_inv @ z_diff
            #     meas_in_gate[i] = float(d_squared) <= gating_size
            # z_in_gate = meas[:, meas_in_gate]
            
        return z_in_gate, meas_in_gate
    
    
    @staticmethod
    def momentMatching(w: np.ndarray, states: GaussianParam) -> GaussianParam:
        nx = states.nx
        w_len = len(w)
        if w_len == 1:
            return states
        
        w_dec = np.exp(w)
        w_dec_sum = np.sum(w_dec)
        x = (np.sum(w_dec*states.x, axis=1)/w_dec_sum)[:,None]
        temp = x - states.x
        P = (np.sum(w_dec[:,None,None]*(states.P + temp @ temp.T), axis=0)/w_dec_sum)[None,:,:]
        state = GaussianParam(x, P)
        return state
    
    
    @staticmethod
    def mixtureReduction(w: np.ndarray, states: List[GaussianParam], threshold: float, rad_sel: np.ndarray, no_birth_model: int=None) \
            -> Tuple[np.ndarray, List[GaussianParam], int]:
        
        w_len = len(w)
        if w_len == 1:
            return w[0], states[0], None
        
        birth_model_used = 0
        eps = np.finfo(float).eps
        states_hat: GaussianParam = GaussianParam(np.zeros((states.nx, 0)), np.zeros((0, states.nx, states.nx)))
        w_hat = np.array([])
        
        I = np.arange(0, w_len)
        el = 1
        
        while I.size != 0:
            j = np.argmax(w)
            val, _, _ = GaussianDensity.mahalanobisDistance(states[I], states[j], rad_sel, True)
            sel_idx = val < threshold
            I_subset = I[sel_idx]
            if no_birth_model:
                criteria = (I_subset != j) & (I_subset < no_birth_model)
                birth_model_used += np.sum(criteria)
            
            temp, w_hat_temp = normalizeLogWeights(w[I_subset])
            states_hat_temp = GaussianDensity.momentMatching(temp, states[I_subset])
            
            if w_hat_temp > 0:
                w_hat_temp = 0
                
            w_hat = np.append(w_hat, w_hat_temp)
            states_hat.extend(states_hat_temp)
            
            I = np.setdiff1d(I, I_subset)
            
            w[I_subset] = np.log(eps)
            el = el + 1
        return w_hat, states_hat, birth_model_used
            
            
    @staticmethod
    def relativeEntropy(s0: GaussianParam, s1: GaussianParam) -> float:
        s1_P_inv = np.linalg.inv(s1.P)
        temp = s1.x - s0.x
        return float(1/2 * (np.trace(s1_P_inv @ s0.P) - s1.nx + temp.T @ s1_P_inv @ temp + \
                            np.log(np.linalg.det(s1.P)/np.linalg.det(s0.P))))
    
    @staticmethod
    def relativeEntropySymmetrised(s0: GaussianParam, s1: GaussianParam) -> float:
        KL12 = GaussianDensity.relativeEntropy(s0, s1)
        KL21 = GaussianDensity.relativeEntropy(s1, s0)
        return (KL12 + KL21)/2
    
    @staticmethod
    def mahalanobisDistance(s0: GaussianParam, s1: GaussianParam, rad_sel: np.ndarray, correct: bool = False) -> float:
        # Handle states with radians as units
        if correct:
            x_diff = subtractState(s0.x, s1.x, rad_sel)
            temp_P = (s0.P + s1.P)/2
            val = (np.transpose(x_diff.T[:,:,None], axes=(0,2,1)) @ (np.linalg.inv(temp_P) @ x_diff.T[:,:,None])).flatten()
            return val, x_diff, temp_P
        else:
            x_diff = subtractState(s0.x, s1, rad_sel)
            val = (np.transpose(x_diff.T[:,:,None], axes=(0,2,1)) @ (np.linalg.inv(s0.P) @ x_diff.T[:,:,None])).flatten()
            return val, x_diff, None



### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###
### ---------------------------------------------------------------------------------------------------------- ###

class GGIWDensity:
    
    @staticmethod
    def predict(state: GGIWParam, u: np.ndarray, motion_model: MotionModel, Ts: float, tau: float, eta: float,
                M: np.ndarray) -> GGIWParam:
        """ Prediction step of the GGIW, see [1]

        Args:
            state (GGIWParameters): The posterior parameters of the GGIW from the previous time step
            u (np.ndarray): The input to the model
            motion_model (MotionModel): The motion model used to describe the transition density of the object
            Ts (float): The sampling period
            tau (float): The maneuvering correlation constant
            eta (float): The measurement rate parameter
            M (np.ndarray): The transformation matrix of the shape

        Returns:
            GGIWParameters: Update parameters
        """
        # Fetch size and initialize predicted parameters
        n = state.size
        nx = state.gaussian.nx
        d = state.shape_size
        state_pred = GGIWParam(np.zeros(n), np.zeros(n),
                                    GaussianParam(nx, n, np.zeros((nx,n)), np.zeros((n, nx, nx))),
                                    np.zeros(n), np.zeros((n, d, d)))
        # Update Gamma parameters
        state_pred.a = state.a/eta
        state_pred.b = state.b/eta
        # Update the Gaussian parameters
        state_pred.gaussian = GaussianDensity.predict(state.gaussian, u, motion_model)
        # Update the Inverse-Wishart parameters
        state_pred.nu = 2*d + 2 + np.exp(-Ts/tau)*(state.nu - 2*d - 2)
        state_pred.V = np.exp(-Ts/tau) * M @ state.V @ M.T
        return state_pred
    
    
    @staticmethod
    def computePredictedPriorParameters(state_pred: GGIWParam, meas_model: MeasModel, nnC: np.ndarray,
                                        *args) \
                -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ Computes the predicted prior parameters, z_hat, H, S, S^-1, sqrt(S^-1), sqrt(X_hat)

        Args:
            state_pred (State): The prior state information
            meas_model (MeasModel): The measurement model
            nnC: The number of measurement in each cluster

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: z_hat, H, S, S^-1, sqrt(S^-1), sqrt(X_hat)
        """
        d = state_pred.V.shape[1]
        H, _ = meas_model.linearize(state_pred.gaussian.x, np.zeros((0, 0)))
        X_hat = state_pred.V*1/(state_pred.nu[:,np.newaxis,np.newaxis] - 2*d - 2)
        # Utilize the number of measurement in each cluster to account in the extent when determining the innovation matrix
        S = (H @ state_pred.gaussian.P @ np.transpose(H, axes=(0,2,1))) + np.repeat(X_hat[np.newaxis,:], len(nnC), axis=0)/nnC[:,np.newaxis, np.newaxis, np.newaxis]
        z_hat = meas_model.h(state_pred.gaussian.x, np.array([]))
        S_inv = np.linalg.inv(S)
        S_sqrt_inv = np.zeros(S.shape)
        e, V = np.linalg.eig(S)
        #TODO: See how this may be vectorized
        for i in range(S.shape[0]):
            for j in range(S.shape[1]):
                S_sqrt_inv[i,j] = V[i,j] @ np.sqrt(np.diag(e[i,j])) @ V[i,j].T
        S_sqrt_inv = np.linalg.inv(S_sqrt_inv)
        X_hat_sqrt = np.zeros(X_hat.shape)
        e, V = np.linalg.eig(X_hat)
        for i in range(X_hat.shape[0]):
            X_hat_sqrt[i] = V[i] @ np.sqrt(np.diag(e[i])) @ V[i].T
        return z_hat, H, S, S_inv, S_sqrt_inv, X_hat, X_hat_sqrt
    
    @staticmethod
    def updateSingle(meas_model: MeasModel, state_pred: GGIWParam, z: np.ndarray, z_pred, H, S, S_inv, S_sqrt_inv, X_hat, X_hat_sqrt):
        # Get size
        _, nZ = z.shape
        _, d, _ = state_pred.V.shape
        # Compute mean of measurement (approximates the center of the ellipsoid)
        z_bar = np.mean(z, axis=1)[:,None]
        # Determine the spread of the measurement (covariance of measurement set)
        temp = subtractState(z, z_bar, meas_model.radian_sel)
        Z = temp @ temp.T
        # The innovation
        eps = subtractState(z_bar, z_pred, meas_model.radian_sel)
        # Update Inverse-Wishart parameters
        N = X_hat_sqrt @ S_sqrt_inv @ (eps @ eps.T) @ S_sqrt_inv.T @ X_hat_sqrt.T
        corr_V = state_pred.V + N + Z                   # shape
        corr_nu = state_pred.nu + nZ                    # DOF
        # Update Gamma parameters according to single measurement in set
        corr_a = state_pred.a + nZ                      # shape         
        corr_b = state_pred.b + 1                       # rate
        # Update Gaussian parameters
        K = state_pred.gaussian.P @ H.T @ S_inv         # Kalman gain
        corr_m = state_pred.gaussian.x + K @ eps        # mean
        corr_P = state_pred.gaussian.P - K @ H @ state_pred.gaussian.P  # covariance
        # Compute loglikelihood
        pred_nu_corr = (state_pred.nu - d - 1)/2
        corr_nu_corr = (corr_nu - d - 1)/2    
        num   = pred_nu_corr*np.log(np.linalg.det(state_pred.V)) + sc.multigammaln(corr_nu_corr, d) + 1/2*np.log(np.linalg.det(X_hat)) + np.log(sc.gamma(corr_a))       + state_pred.a*np.log(state_pred.b)
        denom = corr_nu_corr*np.log(np.linalg.det(corr_V))       + sc.multigammaln(pred_nu_corr, d) + 1/2*np.log(np.linalg.det(S))     + np.log(sc.gamma(state_pred.a)) + corr_a*np.log(corr_b)
        likelihood = -d/2*(nZ*np.log(np.pi) + np.log(nZ)) + num - denom
        state_upd = GGIWParam(corr_a, corr_b,
                                    GaussianParam(corr_m, corr_P),
                                    corr_nu, corr_V)
        return state_upd, likelihood
    
    @staticmethod
    def updateMulti(meas_model: MeasModel, state_pred: GGIWParam, nZ: np.ndarray, Z: np.ndarray, z_pred, H, S, S_inv, S_sqrt_inv, X_hat, X_hat_sqrt):
        # Same as Single above, however, where everything is grouped, i.e. measurements have been copied into Z
        # Get size
        _, d, _ = state_pred.V
        # Compute difference
        z_bar = np.nanmean(Z, axis=0)
        temp = np.nan_to_num(Z) - z_bar
        Z = temp @ np.transpose(temp, axes=[0, 2, 1])
        eps = subtractState(z_bar, z_pred, meas_model.radian_sel)
        # Update Inverse-Wishart parameters
        N = X_hat_sqrt @ S_sqrt_inv @ (eps @ eps.T) @ np.transpose(S_sqrt_inv, axes=[0,2,1]) @ np.transpose(X_hat_sqrt, axes=[0,2,1])
        corr_V = state_pred.V + N + Z            
        corr_nu = state_pred.nu + nZ
        # Update Gamma parameters according to single measurement in set
        corr_a = state_pred.a + nZ                  
        corr_b = state_pred.b + 1
        # Update Gaussian parameters
        K = state_pred.gaussian.P @ np.transpose(H, axes=[0,2,1]) @ S_inv
        corr_m = state_pred.gaussian.x + K @ eps
        corr_P = state_pred.gaussian.P - K @ H @ state_pred.gaussian.P
        # Compute loglikelihood
        pred_nu_corr = (state_pred.nu - d - 1)/2
        corr_nu_corr = (corr_nu - d - 1)/2    
        num   = pred_nu_corr*np.log(np.linalg.det(state_pred.V)) + sc.gammaln(corr_nu_corr, d) + 1/2*np.log(np.linalg.det(X_hat)) + sc.gamma(corr_a)   + state_pred.a*state_pred.b
        denom = corr_nu_corr*np.log(np.linalg.det(corr_V))       + sc.gammaln(pred_nu_corr, d) + 1/2*np.log(np.linalg.det(S))     + sc.gamma(state_pred.a) + corr_a*corr_b
        likelihood = -d/2*(nZ*np.log(np.pi) + np.log(nZ)) + num - denom
        state_upd = GGIWParam(corr_a, corr_b,
                                    GaussianParam(corr_m, corr_P),
                                    corr_nu, corr_V)
        return state_upd, likelihood
        
    
    
    @staticmethod
    def ellipsoidalGating(Z: np.ndarray, meas_model: MeasModel, gating_size: float,
                          z_pred: np.ndarray, S_inv: np.ndarray, *args) -> Tuple[np.ndarray, np.ndarray]:
        """_summary_

        Args:
            Z (np.ndarray): Measurements
            meas_model (MeasModel): The measurement model
            gating_size (float): The gating size determined by a chi-square inverse distribution
            z_pred (np.ndarray): The predicted measurements
            S_inv (np.ndarray): The innovation matrix

        Returns:
            Tuple[Measurement, np.ndarray]: Measurements in gate; boolean selecting measurements in gate
        """
        r_sel = meas_model.radian_sel
        z_diff = subtractState(Z, z_pred, r_sel)
        # All an effort to convert z_diff to have the correct dimensions according to S_inv \in [n, nz, nz], where z_diff \in [nz, n]
        d_squared = (np.transpose(z_diff.T[:,:,None], axes=(0,2,1)) @ (S_inv @ z_diff.T[:,:,None])).flatten()
        meas_in_gate = d_squared <= gating_size
        z_in_gate = Z[:, meas_in_gate]
        return z_in_gate, meas_in_gate


class PoissonBinomial:
    
    def __init__(self, Z_MAX: int, N: int, support_max: int, n_P: int, support_P: np.ndarray):
        self.N = N
        self.Z_MAX = Z_MAX
        self.support_max = support_max
        self.summand_factor, self.prod_factor = self.createFactors(N)
        self.cdf_values = np.zeros((N+1, n_P, support_max, Z_MAX))*np.nan
        self.entr = np.zeros(n_P)
        self.support_P = support_P
        self.product = np.ones((N, n_P, support_max, Z_MAX), dtype=complex)
        
    
    def initialize(self, n_P, support_P: np.ndarray):
        self.cdf_values = np.zeros((self.N+1, n_P, self.support_max, self.Z_MAX))*np.nan
        self.entr = np.zeros(n_P, dtype=int)
        self.support_P = support_P
        self.product = np.ones((self.N, n_P, self.support_max, self.Z_MAX), dtype=complex)
        
        
        
    def add(self, n_P: int, support_P: np.ndarray):
        self.cdf_values = np.concatenate((self.cdf_values, np.zeros((self.N+1, n_P, self.support_max, self.Z_MAX))*np.nan), axis=1)
        self.entr = np.append(self.entr, np.zeros(n_P, dtype=int), dtype=int)
        self.support_P = np.append(self.support_P, support_P)
        self.product = np.concatenate((self.product, np.ones((self.N, n_P, self.support_max, self.Z_MAX), dtype=complex)), axis=1)
        
        
    def remove(self, keep_indices: np.ndarray):
        self.cdf_values = self.cdf_values[:,keep_indices,:,:]
        self.entr = self.entr[keep_indices]
        self.support_P = self.support_P[keep_indices]
        self.product = self.product[:,keep_indices,:,:]
        
        
    def computeCDF(self, n_P_idx: int, p_new: np.ndarray, p_old: np.ndarray):
        # Had the hypothesis reached the maximum count?
        reached_N = self.entr[n_P_idx] >= self.N
        supp_size = self.support_P[n_P_idx]
        if not reached_N:
            self.entr[n_P_idx] += 1
            curr_entr = self.entr[n_P_idx]
            # Simply multiply the product with the new probabilities, 
            self.product[:curr_entr,n_P_idx,:supp_size,:] *= (self.prod_factor[:curr_entr,None,None] * p_new + (1 - p_new))
        else:
            curr_entr = self.entr[n_P_idx]
            # Multiply the product with the new probabilities and divide the old entries 
            self.product[:curr_entr,n_P_idx,:supp_size,:] /= (self.prod_factor[:curr_entr,None,None] * p_old + (1 - p_old))
            self.product[:curr_entr,n_P_idx,:supp_size,:] *= (self.prod_factor[:curr_entr,None,None] * p_new + (1 - p_new))
        # Compute the cdf values (1:curr_entr+2 because there is some offset in the factor computations TODO: Fix this so no offset is present)
        self.cdf_values[:curr_entr,n_P_idx,:supp_size,:] = np.sum(self.summand_factor[1:curr_entr+1,:,None,None] * self.product[:curr_entr,n_P_idx,None,:supp_size,:], axis=0)
        return self.cdf_values[:curr_entr,n_P_idx,:supp_size,:]
        
        
    def cdf(self, n_P_idx: int):
        curr_entr = self.entr[n_P_idx]
        supp_size = self.support_P[n_P_idx]
        return self.cdf_values[:curr_entr,n_P_idx,:supp_size,:]
    
    
    def ppf(self, n_P_idx: int, percentile: float):
        curr_entr = self.entr[n_P_idx]
        supp_size = self.support_P[n_P_idx]
        cdf_values = self.cdf_values[:curr_entr,n_P_idx,:supp_size,:]
        indices = np.zeros((supp_size, self.Z_MAX), dtype=int)
        for i in range(supp_size):
            indices[i,:] = np.searchsorted(cdf_values[:,i,:], percentile)
        return indices
    
    
    @staticmethod
    def createFactors(N: int):
        n_idx = np.arange(1,N+1)
        m_idx = np.arange(0, N+1+1)
        n_idx_field = n_idx[None,:] * m_idx[:,None]
        prod_factor = np.exp(1j*2*np.pi*n_idx/(N+1))
        emj2pin = np.exp(-1j*2*np.pi*n_idx/(N+1))
        emj2pinn = np.exp(-1j*2*np.pi*n_idx_field/(N+1))
        summand_factor = (1 - emj2pinn)/(1 - emj2pin)
        return summand_factor, prod_factor
        
    
    @staticmethod
    def cdfOnce(p: np.ndarray, m: int, summand_factor: np.ndarray, prod_factor: np.ndarray):
        n_P, N = p.shape
        m_sel = m + 1
        cdf = np.ones((n_P), dtype=complex)*m_sel
        summand_factor_sel = summand_factor[m_sel,:]
        for n in range(0,N):
            cdf_temp = summand_factor_sel[n]
            for k in range(N):
                cdf_temp *= (p[:,k]*prod_factor[n] + (1-p[:,k]))
            cdf += cdf_temp
        cdf = cdf/(N+1)
        return np.abs(cdf)
            



class PoissonBinomial:
    
    def __init__(self, Z_MAX: int, N: int, support_max: int, n_P: int, support_P: np.ndarray):
        self.N = N
        self.Z_MAX = Z_MAX
        self.support_max = support_max
        # self.summand_factor, self.prod_factor = self.createFactors(N)
        self.cdf_values = np.zeros((N+1, n_P, support_max, Z_MAX))*np.nan
        self.entr = np.zeros(n_P)
        self.support_P = support_P
        # self.product = np.ones((N, n_P, support_max, Z_MAX), dtype=complex)
        
    
    def initialize(self, n_P, support_P: np.ndarray):
        self.cdf_values = np.zeros((self.N+1, n_P, self.support_max, self.Z_MAX))*np.nan
        self.entr = np.zeros(n_P, dtype=int)
        self.support_P = support_P
        # self.product = np.ones((self.N, n_P, self.support_max, self.Z_MAX), dtype=complex)
        
        
        
    def add(self, n_P: int, support_P: np.ndarray):
        self.cdf_values = np.concatenate((self.cdf_values, np.zeros((self.N+1, n_P, self.support_max, self.Z_MAX))*np.nan), axis=1)
        self.entr = np.append(self.entr, np.zeros(n_P, dtype=int), dtype=int)
        self.support_P = np.append(self.support_P, support_P)
        # self.product = np.concatenate((self.product, np.ones((self.N, n_P, self.support_max, self.Z_MAX), dtype=complex)), axis=1)
        
        
    def remove(self, keep_indices: np.ndarray):
        self.cdf_values = self.cdf_values[:,keep_indices,:,:]
        self.entr = self.entr[keep_indices]
        self.support_P = self.support_P[keep_indices]
        
    @staticmethod    
    def cdf(prob: np.ndarray):
        # Compute z_l
        n_k, n_supp, n_meas = prob.shape
        prob_reshape = prob[None,:,:,:]
        omega = 2*np.pi/(n_k + 1)
        cdf_entries = np.arange(1, n_k+1)[:,None,None,None]
        real_part = 1 - prob_reshape + prob_reshape*np.cos(omega*cdf_entries)
        imag_part = prob_reshape*np.sin(omega*cdf_entries)
        absz_l = np.linalg.norm(np.concatenate((real_part[None], imag_part[None]), axis=0), axis=0)
        argz_l = np.arctan2(imag_part, real_part)
        d_l = np.exp(np.sum(np.log(absz_l), axis=1))
        argz_l_sum = np.sum(argz_l,axis = 1)
        a_l = np.concatenate((np.zeros((1,n_supp,n_meas)),d_l*np.cos(argz_l_sum)), axis=0)
        b_l = np.concatenate((np.zeros((1,n_supp,n_meas)),d_l*np.sin(argz_l_sum)), axis=0)
        x = np.ones((n_k+1, n_supp, n_meas), dtype=complex)
        n_k_ceil = int(np.ceil(n_k/2))
        for l in range(1, n_k_ceil):
            x[l] = a_l[l] + 1j*b_l[l]
        for l in range(n_k_ceil, n_k+1):
            x[l] = a_l[n_k+1-(l)] - 1j*b_l[n_k+1-(l)]
        pmf = np.real(fft(1/(n_k+1)*x, axis=0))
        return np.cumsum(pmf, axis=0)
    
    @staticmethod    
    def cdf_length(prob: np.ndarray, n_supp_cnt: np.ndarray):
        # Compute z_l
        n_k, n_supp, n_meas = prob.shape
        prob_reshape = prob[None,:,:,:]
        cdf_length = np.ones((n_supp), dtype=int)
        cdf = np.ones((n_k+1, n_supp, n_meas), dtype=float)*np.nan
        for i in range(n_supp):
            n_k_supp = n_supp_cnt[i]
            n_k_i = np.minimum(n_k,n_k_supp)
            if n_k_i == 0:
                continue
            cdf_length[i] = n_k_i + 1
            omega = 2*np.pi/(n_k_i + 1)
            cdf_entries = np.arange(1, n_k_i+1)[:,None,None]
            real_part = 1 - prob_reshape[:,-n_k_i:,i,:] + prob_reshape[:,-n_k_i:,i,:]*np.cos(omega*cdf_entries)
            imag_part = prob_reshape[:,-n_k_i:,i,:]*np.sin(omega*cdf_entries)
            absz_l = np.linalg.norm(np.concatenate((real_part[None], imag_part[None]), axis=0), axis=0)
            argz_l = np.arctan2(imag_part, real_part)
            d_l = np.exp(np.sum(np.log(absz_l), axis=1))
            argz_l_sum = np.sum(argz_l,axis = 1)
            a_l = np.concatenate((np.zeros((1, n_meas)),d_l*np.cos(argz_l_sum)), axis=0)
            b_l = np.concatenate((np.zeros((1, n_meas)),d_l*np.sin(argz_l_sum)), axis=0)
            n_k_ceil = int(np.ceil(n_k_i/2))
            x = np.ones((n_k_i+1, n_meas), dtype=complex)
            for l in range(1, n_k_ceil):
                x[l] = a_l[l] + 1j*b_l[l]
            for l in range(n_k_ceil, n_k_i+1):
                x[l] = a_l[n_k_i+1-(l)] - 1j*b_l[n_k_i+1-(l)]
            pmf = np.real(fft(1/(n_k_i+1)*x, axis=0))
            cdf[:cdf_length[i],i,:] = np.cumsum(pmf, axis=0)
        return cdf, cdf_length
    
    
    def ppf(percentile: float, cdf: np.ndarray):
        _, n_supp, n_meas = cdf.shape
        indices = np.zeros((n_supp, n_meas), dtype=int)
        for i in range(n_supp):
            for j in range(n_meas):
                indices[i,j] = np.searchsorted(cdf[:,i,j], percentile)
        return indices


    def ppf_length(percentile: float, cdf: np.ndarray, cdf_length: np.ndarray):
        _, n_supp, n_meas = cdf.shape
        indices = np.zeros((n_supp, n_meas), dtype=int)
        for i in range(n_supp):
            for j in range(n_meas):
                indices[i,j] = np.searchsorted(cdf[:cdf_length[i],i,j], percentile)
        return indices






def stratifiedResampling(particles: np.ndarray, w: np.ndarray, N: int) -> np.ndarray:
    u = (np.arange(N) + np.random.rand(N))/N
    wc = np.cumsum(w)
    label = np.empty(N, dtype=int)
    k = 0
    for i in range(N):
        while wc[k] < u[i]:
            k += 1
        label[i] = k
    # Resample particles
    particles = particles[:,label]
    w = np.ones(N)/N
    return particles, w

def closest_argmin(A, B):
    L = B.size
    sidx_B = B.argsort()
    sorted_B = B[sidx_B]
    sorted_idx = np.searchsorted(sorted_B, A)
    sorted_idx[sorted_idx==L] = L-1
    mask = (sorted_idx > 0) & \
    ((np.abs(A - sorted_B[sorted_idx-1]) < np.abs(A - sorted_B[sorted_idx])) )
    return sidx_B[sorted_idx-mask]

def kernelSampleGeneration(states: np.ndarray, D: np.ndarray, h: float, N_old: int, N_new: int) -> np.ndarray:
    nx, _ = states.shape
    # Create the arrays used for resampling
    u = np.random.rand(N_new)
    q = np.arange(N_old)/(N_old-1)
    # Compute the index set based on the resampling
    idx_set = closest_argmin(u, q)
    # Compute the resampled set
    c = np.random.multivariate_normal(np.zeros(nx), cov=np.eye(nx), size=N_new).T
    return states[:,idx_set] + D @ c * h






def binomApproxPoissonBinom(pi):
    # Use the total variation to determine whether the approximation is good
    # Compute the probability of the Binomial distribution
    n, _, _ = pi.shape
    p = np.mean(pi, axis=0)
    q = 1 - p
    return 1 - 1/(n*p*q)*np.sum((pi - p)**2, axis=0)
    

"""
[1] Poisson Multi-Bernoulli Mixture Conjugate Prior for Multiple Extended Target Filtering, Granström et al., 
    IEEE TRANSACTIONS ON AEROSPACE AND ELECTRONIC SYSTEMS VOL. 56, NO. 1 FEBRUARY 2020

"""