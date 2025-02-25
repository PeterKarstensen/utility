from typing import List
import numpy as np
from numpy import matlib
from copy import deepcopy


from utility.utility.Structs import GaussianParam, GroundTruth, ObjectData, SensorParam, ExtendRandomMatrixObjectData
from utility.utility.geometry import wrappingPi
from utility.models.motionModels import MotionModel
from utility.models.measModels import MeasModel

    
def objectDataGenerator(ground_truth: GroundTruth, inputs: List[np.ndarray[float, float]], motion_model: MotionModel,
                        RNG: np.random.Generator, noisy: bool = True) -> ObjectData:
    
    object_data = ObjectData(ground_truth.K, np.zeros((ground_truth.nbirths, ground_truth.nx, ground_truth.K)), np.zeros((ground_truth.K, ground_truth.nbirths), dtype=int), np.zeros(ground_truth.K, dtype=int))
    start = np.zeros(ground_truth.nbirths, dtype=bool)
    for k in range(0, ground_truth.K):
        if k == 200:
            print("YO")
        for i in range(ground_truth.nbirths):
            entry = 0
            if ground_truth.tbirth[i] <= k and ground_truth.tdeath[i] <= ground_truth.K:
                if not start[i]:
                    start[i] = True
                    object_data.states[i,:,k] = ground_truth.xstart[:,i].flatten()
                else:
                    if noisy:
                        object_data.states[i,:,k] = RNG.multivariate_normal(motion_model.f(object_data.states[i,:,k-1], inputs[i][:,k,None]), motion_model.Q).T
                    else:
                        object_data.states[i,:,k] = motion_model.f(object_data.states[None,i,:,k-1,None], inputs[i,:,:,k,None]).flatten()
                object_data.N[k] += 1
                object_data.idx[k,entry] = i
                entry += 1
    return object_data


def measDataGenerator(object_data: ObjectData, sen_par: SensorParam, meas_model: MeasModel,
                        RNG: np.random.Generator) -> List[np.ndarray[float, float]]:
    _, _, n_births = object_data.states.shape
    nz = meas_model.nz
    meas_data = list()
    for k in range(0, object_data.K):
        N_c = RNG.poisson(sen_par.lambda_c)
        if object_data.N[k] > 0:
            idx: np.ndarray = RNG.uniform(size=object_data.N[k]) <= sen_par.P_D
        else:
            idx = np.zeros(0, dtype=bool)
        idx_no = np.sum(idx)
        meas_data_tmp = np.zeros((idx_no+N_c, nz, 1))
        noise = np.transpose(RNG.multivariate_normal(np.zeros(nz), meas_model.R, size=[idx_no,1]), axes=[0,2,1])
        meas_data_tmp[:idx_no,:] = meas_model.h(object_data.states[idx,:,k,None], np.array([])) + noise
        meas_data_tmp[idx_no:,:] = np.repeat(sen_par.range_c[None,0,:,None], N_c, axis=0) + \
                                np.diag(2*sen_par.range_c[1,:]) @ RNG.uniform(size=[N_c,nz,1])
        meas_data.append(meas_data_tmp)
    
    return meas_data


def extendedObjRandMatMeasDataGen(object_data: ExtendRandomMatrixObjectData, sen_par: SensorParam, meas_model: MeasModel, rad_sel: np.ndarray,
                        RNG: np.random.Generator) -> List[np.ndarray[float, float]]:
    # Prepare data storage
    nz = meas_model.nz
    meas_data = list()
    for k in range(0, object_data.object_data.K):
        # First, determine number of clutter measurements
        N_c = RNG.poisson(sen_par.lambda_c)
        #TODO: The missed detection should be applied to the complete object and not on the single measurements
        if object_data.object_data.N[k] > 0:
            # For each target, determine the number of measurement it should generate
            meas_points_tot = RNG.poisson(object_data.gamma, object_data.object_data.N[k])
            # Prepare size of temporary data storage
            meas_det = np.zeros((object_data.object_data.N[k], np.max(meas_points_tot)))
            meas_det[:] = np.nan
            # Determine which measurement is detected (should be moved, see TODO above)
            for j in range(object_data.object_data.N[k]):
                idx = RNG.uniform(size=meas_points_tot[j]) <= sen_par.P_D
                meas_det[j,:meas_points_tot[j]] = idx
            # Total number of measurements
            meas_points = np.nansum(meas_det, axis=1, dtype=int)
            # Indices of the object measurements and temporary data storage
            idx_no = np.sum(meas_points, dtype=int)
            meas_data_tmp = np.zeros((nz, idx_no+N_c))
            # Noise for measurements
            noise = RNG.multivariate_normal(np.zeros(nz), meas_model.R, idx_no).T
            entry = 0
            tail = 0
            for j in range(object_data.object_data.N[k]):
                # Heading of object
                head = object_data.object_data.states[k,3,j]
                # Random angle in ellipse
                a = generate_theta(object_data.l1, object_data.l2, meas_points[j], RNG)
                # Maximum radius at specific random angle
                max_radius = radius(object_data.l1, object_data.l2, a)
                # Random radius
                random_radius = max_radius * np.sqrt(RNG.uniform(size=meas_points[j]))
                # Adjust random angle according to object heading
                a_adj = a + head
                # Generate random points in ellipse
                points = random_radius * np.array([np.cos(a_adj), np.sin(a_adj)]) + object_data.object_data.states[k,0:2,j,np.newaxis]
                # Concatenate zeros to fit the measurement model
                points_temp = np.concatenate((points, np.zeros(points.shape)))
                meas_data_tmp[:,tail:tail+meas_points[entry]] = meas_model.h(points_temp, np.array([])) + noise[:,tail:tail+meas_points[entry]]
                # Increment pointers
                tail += meas_points[entry]
                entry += 1
            meas_data_tmp[:,idx_no:] = matlib.repmat(np.expand_dims(sen_par.range_c[0,:], axis=1), 1, N_c) + \
                                    np.diag(2*sen_par.range_c[1,:]) @ RNG.uniform(size=[nz, N_c])
            meas_data.append(meas_data_tmp)
        else:
            meas_data_tmp = np.zeros((nz, N_c))
            meas_data_tmp = matlib.repmat(np.expand_dims(sen_par.range_c[0,:], axis=1), 1, N_c) + \
                                    np.diag(2*sen_par.range_c[1,:]) @ RNG.uniform(size=[nz, N_c])
            meas_data.append(meas_data_tmp)
    
    return meas_data

def generate_theta(a, b, num, RNG: np.random.Generator):
    u = RNG.uniform(size=num) / 4.0
    theta = np.arctan(b/a * np.tan(2*np.pi*u))
    v = RNG.uniform()
    theta[(0.25<v) & (v<0.5)] = np.pi - theta[(0.25<v) & (v<0.5)]
    theta[(0.5<v) & (v<0.75)] = np.pi + theta[(0.5<v) & (v<0.75)]
    theta[(0.75<v) & (v<1)] = -theta[(0.75<v) & (v<1)]
    return theta

def radius(a, b, theta):
    return a * b / np.sqrt((b*np.cos(theta))**2 + (a*np.sin(theta))**2)