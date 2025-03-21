from dataclasses import dataclass
import dataclasses
from typing import Any, List, Union, Dict, Tuple

import numpy as np
import numpy.typing as npt
from scipy.stats.distributions import chi2

FUSION = "fuse"
TRUE_OBJECT_NO = "t_obj_no"
MAHAL_DIST = "m_d"
DETECTION = "detection"
ORIGIN = "origin"
PREVIOUS_ORIGIN = "prev_origin"


@dataclass
class GaussianParam:
    x: np.ndarray = np.array([])
    P: np.ndarray = np.array([])
    opt_info: List = dataclasses.field(default_factory=list)
    P_inv_computed = False
    P_inv: np.ndarray = np.array([])
    P_det_computed = False
    P_det: float = 0
    
    def __post_init__(self):
        if len(self.opt_info) < 1:
            self.opt_info = [dict() for _ in range(self.n)]
            for idx in range(self.n):
                self.opt_info[idx][FUSION] = dict()
                self.opt_info[idx][MAHAL_DIST] = dict()
                self.opt_info[idx][DETECTION] = dict()
    
    @property
    def n(self):
        return self.x.shape[0]
    
    @property
    def nx(self):
        return self.x.shape[1]
    
    def __add__(self, other: "GaussianParam"):
        return GaussianParam(self.x + other.x, self.P + other.P)
    
    def __sub__(self, other: "GaussianParam"):
        return GaussianParam(self.x - other.x, self.P + other.P)
    
    def __getitem__(self, _slice):
        if type(_slice) == int or type(_slice) == np.int64:
            x = self.x[None,_slice, :]
            P = self.P[None, _slice, :, :]
            opt_info = [self.opt_info[_slice]]
            n = 1
        else:
            x = self.x[_slice,:]
            P = self.P[_slice, :, :]
            n,_,_ = x.shape
            opt_info = np.array(self.opt_info, dtype=object)[_slice].tolist()
        return GaussianParam(x, P, opt_info)
    
    def __setitem__(self, _slice, other: "GaussianParam"):
        if type(_slice) == int or type(_slice) == np.int64:
            self.x[_slice,:] = other.x
            self.P[_slice,:,:] = other.P
            self.opt_info[_slice] = other.opt_info[0]
        else:
            self.x[_slice,:] = other.x
            self.P[_slice,:,:] = other.P
            self.opt_info[_slice] = other.opt_info
    
    def dist(self, other: "GaussianParam", dims: np.ndarray = None):
        if dims != None:
            return np.linalg.norm(self.x[dims] - other.x[dims], 2)
        else:
            return np.linalg.norm(self.x - other.x, 2)
    
    def computeInv(self):
        self.P_inv = np.linalg.inv(self.P)
        return self.P_inv
    
    def PInv(self):
        if self.P_inv_computed:
            return self.P_inv
        else:
            return self.computeInv()
        
    def resetPInv(self):
        self.P_inv_computed = False
        
    def computeDet(self):
        self.P_det = np.linalg.det(self.P)
        return self.P_det
    
    def detP(self):
        if self.P_det_computed:
            return self.P_det
        else:
            return self.computeDet()
            
    def resetDet(self):
        self.P_det_computed = False
        
    def appendOptionalInfo(self, other: Dict):
        # TODO: Write up specific code for appending optional infor where we utilize the Detection
        for idx in range(len(self.opt_info)):
            skip_others = False
            for jdx in range(len(other)):
                # Check detection first
                for key, item in other[jdx]["detection"].items():
                    if self_item := self.opt_info[idx]["detection"].get(key,None):
                        self_entries = np.sum(self_item[0]._z_entr)
                        if self_entries < np.sum(other[jdx]["detection"][key][0]._z_entr):
                            self.opt_info[idx]["detection"][key] = item
                            self.opt_info[idx]["fuse"][key] = other[jdx]["fuse"][key]
                            self.opt_info[idx]["m_d"][key] = other[jdx]["m_d"][key]
                    else:
                        self.opt_info[idx]["detection"][key] = other[jdx]["detection"][key]
                        self.opt_info[idx]["fuse"][key] = other[jdx]["fuse"][key]
                        self.opt_info[idx]["m_d"][key] = other[jdx]["m_d"][key]
        # # Old code
        # for idx in range(len(self.opt_info)):
        #     for key, item in other[idx].items():
        #         if self_item := self.opt_info[idx].get(key, None):
        #             if type(self_item) == dict:
        #                 self.opt_info[idx][key] |= item
        #             elif type(self_item) == list:
        #                 if item[0] not in self.opt_info[key]:
        #                     self.opt_info[idx][key] += item
        #             elif type(self_item) == bool:
        #                 self.opt_info[idx][key] = self_item | item
        #             elif type(self_item) == int:
        #                 if self.opt_info[idx][key] != item:
        #                     # raise Exception("Mismatch in integer")
        #                     pass
        #             else:
        #                 raise Exception("Items not dictionary or list")
        #         else:
        #             self.opt_info[idx][key] = item
        
    def replaceAddtionalInformation(self, opt_info: Dict):
        for idx in range(len(self.opt_info)):
            for key, item in opt_info[idx].items():
                self.opt_info[idx][key] = item
            
    def resetOptInfo(self):
        for idx in range(len(self.opt_info)):
            self.opt_info[idx][FUSION] = dict()
            self.opt_info[idx][MAHAL_DIST] = dict()
            self.opt_info[idx][DETECTION] = dict()
    
    def insertOptInfo(self, other: List):
        for idx in range(len(other)):
            self._append(other, idx)
    
    def _append(self, other: List, idx: int):
        for key, item in other[idx].items():
            if self_item := self.opt_info[idx].get(key, None):
                if type(self_item) == dict:
                    self.opt_info[idx][key] |= item
                elif type(self_item) == list:
                    if item[0] not in self.opt_info[key]:
                        self.opt_info[idx][key] += item
                elif type(self_item) == bool:
                    self.opt_info[idx][key] = self_item | item
                elif type(self_item) == int:
                    if self.opt_info[idx][key] != item:
                        # raise Exception("Mismatch in integer")
                        pass
                else:
                    raise Exception("Items not dictionary or list")
            else:
                self.opt_info[idx][key] = item
            
    def extend(self, other: "GaussianParam") -> None:
        self.x = np.concatenate((self.x, other.x), axis=0)
        self.P = np.concatenate((self.P, other.P))
        self.opt_info = self.opt_info + other.opt_info
        
    def extendByElement(self, x: np.ndarray, P: np.ndarray, opt_info: List) -> None:
        self.x = np.concatenate((self.x, x), axis=0)
        self.P = np.concatenate((self.P, P))
        self.opt_info = self.opt_info + opt_info
        
    def delete(self, idx: np.ndarray):
        self.x = np.delete(self.x, idx, axis=0)
        self.P = np.delete(self.P, idx, axis=0)
        self.opt_info = np.delete(self.opt_info, idx).tolist()


@dataclass
class GGIWParam:
    """ The parameters of the Gamma-Gaussian-Inverse-Wishart distribution
    """
    a: np.ndarray               # Gamma shape                           [n x 1]
    b: np.ndarray               # Gamma rate                            [n x 1]
    gaussian: GaussianParam     # Gaussian mean and covariance          [[n x nx], [n x nx x nx]]
    nu: np.ndarray              # Degrees of freedom of Inverse-Wishart [n x 1]
    V: np.ndarray               # Shape matrix of Inverse-Wishart       [n x d x d]
    
    @property
    def size(self):
        return self.gaussian.x.shape[1] 
    
    @property
    def shape_size(self):
        return self.V.shape[0]
    
    @property
    def n(self):
        return self.gaussian.x.shape[1]
    
    @property
    def nx(self):
        return self.gaussian.x.shape[0]
    
    def extend(self, other: "GGIWParam") -> None:
        self.a = np.append(self.a, other.a)
        self.b = np.append(self.b, other.b)
        self.gaussian.extend(other.gaussian)
        self.nu = np.append(self.nu, other.nu)
        self.V = np.concatenate((self.V, other.V))
    
    def __getitem__(self, _slice):
        if type(_slice) == int or type(_slice) == np.int64:
            a = self.a[None,_slice]
            b = self.b[None,_slice]
            gaussian = self.gaussian[_slice]
            nu = self.nu[None,_slice]
            V = self.V[None,_slice,:,:]
        else:
            a = self.a[_slice]
            b = self.b[_slice]
            gaussian = self.gaussian[_slice]
            nu = self.nu[_slice]
            V = self.V[_slice,:,:]
        return GGIWParam(a, b, gaussian, nu, V)
    
    def __setitem__(self, _slice, other: "GGIWParam"):
        if type(_slice) == int or type(_slice) == np.int64:
            self.a[_slice] = other.a
            self.b[_slice] = other.b
            self.gaussian[_slice] = other.gaussian
            self.nu[_slice] = other.nu
            self.V[_slice,:,:] = other.V
        else:
            self.a[_slice] = other.a
            self.b[_slice] = other.b
            self.gaussian[_slice] = other.gaussian
            self.nu[_slice] = other.nu
            self.V[_slice,:,:] = other.V
        
        
        
        
@dataclass
class PPP:
    w: np.ndarray[float, float]
    density: Union[GaussianParam,GGIWParam]
    matched: np.ndarray = None
    _size: int = 0
    
    def __post_init__(self):
        self._size = len(self.w)
        self.matched = np.zeros(self.w.size, dtype=bool)
    
    def __add__(self, other: "PPP"):
        self.w = np.append(self.w, other.w)
        self.density.extend(other.density)
        return self
    
    def addComponents(self, w: Union[float, np.ndarray], states: Union[GaussianParam,GGIWParam]):
        self.w = np.append(self.w, w)
        self.density.extend(states)
        self.matched = np.append(self.matched, np.zeros(w.size, dtype=bool))
        self._size += len(self.w)
    
    def delete(self, idx: slice):
        self.density.delete(idx)
        self.w = np.delete(self.w, idx)
        self._size = len(self.w)
        
    def __getitem__(self, _slice):
        return PPP(self.w[_slice], self.density[_slice])
        
    @property
    def size(self):
        return self.density.x.shape[1]
        
    
@dataclass
class MB:
    # n is the number of hypothesis and nx is the state dimension
    # Assumes that the MB is actually a bernoulli with a single component,
    # hence this is actually the GC of the MBM
    # Not dubbed MBM as the weights and local-to-global hypothesis is 
    # maintained in the PMBM-filter
    r: np.ndarray                               # Existence probability, 1 x n
    density: Union[GaussianParam,GGIWParam]     # Bernoulli component densities
    
    def __add__(self, other: "MB"):
        self.r = np.append(self.r, other.r)
        self.density.extend(other.density)
        return self
    
    def addComponents(self, r: Union[float, np.ndarray], states: GaussianParam):
        self.r = np.append(self.r, r)
        self.density.extend(states)
    
    def delete(self, idx: slice):
        self.density.delete(idx)
        self.r = np.delete(self.r, idx)
        
    def __getitem__(self, _slice):
        return MB(self.r[_slice], self.density[_slice])
    
    def __setitem__(self, _slice, args: Union["MB", Tuple]):
        if type(args) == MB:
            self.r[_slice] = args.r
            self.density[_slice] = args.density
        elif type(args) == GaussianParam:
            self.density[_slice] = args
        elif type(args) == np.ndarray:
            self.r[_slice] = args
        elif type(args) == tuple:
            r, densities = args
            self.r[_slice] = r
            self.density[_slice] = densities
            
    @property
    def size(self):
        return self.r.size
        
@dataclass
class LMB:
    # n is the number of hypothesis and nx is the state dimension
    w: np.ndarray           # 1 x n array
    l: np.ndarray           # 2 x n array
    r: np.ndarray           # 1 x n array
    states: GaussianParam           # nx x n mean and n x nx x nx covariances
    
    def __add__(self, other: "LMB"):
        self.w = np.append(self.w, other.w)
        self.r = np.append(self.r, other.r)
        self.l = np.concatenate((self.l, other.l), axis=1)
        self.states.extend(other.states)
        return self
    
    def addComponents(self, w: Union[float, np.ndarray], l: np.ndarray, states: GaussianParam):
        self.w = np.append(self.w, w)
        self.r = np.append(self.r, r)
        self.l = np.concatenate((self.l, l), axis=1)
        self.states.extend(states)
        self._size += len(self.w)
    
    def delete(self, idx: slice):
        self.states.delete(idx)
        self.w = np.delete(self.w, idx)
        self.r = np.append(self.r, idx)
        self.l = np.delete(self.l, idx, axis=1)
        self._size = len(self.w)
        
    def loadState(self, idx: int, states: GaussianParam):
        self.states[idx] = states
        
    def __getitem__(self, _slice):
        return LMB(self.w[_slice], self.l[:,_slice], self.r[_slice], self.states[_slice])
    
    def __setitem__(self, _slice, args):
        w, l, r, states = args
        self.w[_slice] = w
        self.l[:,_slice] = l
        self.r[_slice] = r
        self.states[_slice] = states
        
    @property
    def size(self):
        return self.w.size
    
        
@dataclass
class KBest:
    k_birth: int
    k_predict: int
    k_update: int
    
@dataclass
class Gating:
    P_G: float
    m_d: int
    size: float = 0
    
    def __post_init__(self):
        self.size = chi2.ppf(self.P_G, self.m_d)
        
        
        
        
@dataclass
class Reduction:
    w_min: float
    merging_threshold: float 
    M: float
    r_min: float
    r_recycle: float
    
    def __post_init__(self):
        self.w_min = np.log(self.w_min)
        

@dataclass
class ProbabilityInformation:
    P_G: float
    P_S: float
    P_D: float
        
        
@dataclass
class TrustParameters:
    rho1: float
    rho2: float
    smoothing_parameter: float
    
    
@dataclass
class FilterParameters:
    lambda_c: float
    
@dataclass
class FusionParameters:
    cluster_threshold: float
    
        
    
@dataclass
class SensorParam:
    P_D: float
    lambda_c: float
    range_c: np.ndarray[float, float]
    pdf_c: float = 0
    intensity_c: float = 0
    
    def __post_init__(self):
        self.P_MD = 1 - self.P_D
        s1, _ = np.shape(self.range_c)
        if s1 > 1:
            V = (self.range_c[0, 0] - self.range_c[1, 0])**2
        else:
            V = self.range_c[0, 1] - self.range_c[0, 0]
        self.pdf_c = 1/V
        self.intensity_c = self.lambda_c/V
        
        
        
@dataclass
class GroundTruth:
    nbirths: int
    nx: int
    xstart: List[np.ndarray[GaussianParam, GaussianParam]]
    inputs: List[np.ndarray[float, float]]
    tbirth: np.ndarray[int, int]
    tdeath: np.ndarray[int, int]
    K: int

@dataclass
class ObjectData:
    K: int
    states: np.ndarray
    idx: np.ndarray
    N: np.ndarray
    
@dataclass
class ExtendRandomMatrixObjectData:
    object_data: ObjectData
    a: np.ndarray
    l1: np.ndarray
    l2: np.ndarray
    gamma: int
    
@dataclass
class GOSPACost:
    localisation: float = 0
    missed: float = 0
    false: float = 0
    
@dataclass
class ParticleSet:
    N: int              # Particle numbers
    n: int              # Number of particle sets
    s: np.ndarray       # Particle states   
    w: np.ndarray       # Particle weights
    
    
@dataclass
class FusionData:
    """ 
    Holds all fusion data for postmortem investigation

    Args:
        - K: Number of simulation steps
        - n_UAV: Number of UAVs involved in simulation
        - own_id: Current UAV performing fusion
        - k: Current simulation steps
    """
    K: int
    n_UAV: int
    n_birth: int
    own_id: int = 0
    k: int = 0
    K_enter_leave: List = None
    estimates: List[List[np.ndarray[GaussianParam]]] = None
    estimates_post_fusion: List[List[np.ndarray[GaussianParam]]] = None
    m_D: List[List[Dict[int, np.ndarray]]] = None
    mean_differences: List[List[Dict[int,np.ndarray[float]]]] = None
    summed_P: List[List[Dict[int,np.ndarray[float]]]] = None
    smoothed_trust_trigger: List[Dict[int, np.ndarray]] = None
    gM: List[List[Dict[int, np.ndarray[float]]]] = None
    mu_H1: List[List[Dict[int, np.ndarray[float]]]] = None
    trust: List[List[np.ndarray[float]]] = None
    fused_occured: List[List[Dict[int, np.ndarray[bool, bool]]]] = None
    computed_GOSPA: List[np.ndarray[float, float]] = None
    GOSPA_decomposed_local: List[np.ndarray[float, float]] = None
    GOSPA_decomposed_missed: List[np.ndarray[float, float]] =  None
    GOSPA_decomposed_false: List[np.ndarray[float, float]] =  None
    computed_GOSPA_tot: List[np.ndarray[float, float]] =  None
    GOSPA_decomposed_local_tot: np.ndarray[float, float] =  None
    GOSPA_decomposed_missed_tot: np.ndarray[float, float] =  None
    GOSPA_decomposed_false_tot: np.ndarray[float, float] =  None
    distance_to_origo: np.ndarray[float,float] = None
    attack_size: np.ndarray[float,float] = None
    glrt_alarm: np.ndarray[float, float] = None
    
    
    def __post_init__(self):
        self.estimates = [[[] for _ in range(0, self.K)] for _ in range(self.n_UAV)]
        self.estimates_post_fusion = [[[] for _ in range(0, self.K)] for _ in range(self.n_UAV)]
        self.m_D = [[dict() for _ in range(self.K)] for _ in range(self.n_UAV)]
        self.mean_differences = [[dict() for _ in range(self.K)] for _ in range(self.n_UAV)]
        self.summed_P = [[dict() for _ in range(self.K)] for _ in range(self.n_UAV)]
        self.smoothed_trust_trigger = [dict() for _ in range(self.n_UAV)]
        for own in range(self.n_UAV):
            for neighbour in range(self.n_UAV):
                if own == neighbour:
                    continue
                self.smoothed_trust_trigger[own][neighbour] = np.zeros(self.K)
        self.gM = np.nan*np.ones((self.K, self.n_UAV, self.n_UAV, 5, 4))
        self.mu_H1 = np.nan*np.ones((self.K, self.n_UAV, self.n_UAV, 5, 4))
        self.gM_entered = np.zeros((self.K, self.n_UAV, self.n_UAV), dtype=int)
        self.trust = [[np.zeros(self.K) for _ in range(self.n_UAV)] for _ in range(self.n_UAV)]
        self.fused_occured = [[dict() for _ in range(self.K)] for _ in range(self.n_UAV)]
        self.computed_GOSPA = [np.zeros(self.K) for _ in range(self.n_UAV)]
        self.GOSPA_decomposed_local = [np.zeros(self.K) for _ in range(self.n_UAV)]
        self.GOSPA_decomposed_missed = [np.zeros(self.K) for _ in range(self.n_UAV)]
        self.GOSPA_decomposed_false = [np.zeros(self.K) for _ in range(self.n_UAV)]
        self.computed_GOSPA_tot = np.zeros(self.K)
        self.GOSPA_decomposed_local_tot = np.zeros(self.K)
        self.GOSPA_decomposed_missed_tot = np.zeros(self.K)
        self.GOSPA_decomposed_false_tot = np.zeros(self.K)
        self.distance_to_origo = np.zeros((self.n_UAV, self.K, self.n_birth))
        self.attack_size = [[[np.zeros((4,0)) for _ in range(self.n_UAV)] for _ in range(self.n_UAV)] for _ in range(self.K)]
        self.glrt_alarm = np.zeros((self.K, self.n_UAV, self.n_UAV))*np.nan