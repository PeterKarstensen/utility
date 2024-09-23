from typing import Tuple, Any
import numpy as np

from utility.utility.density import GaussianDensity
from utility.utility.Structs import GaussianParam


class HypothesisReduction:
    
    @staticmethod
    def prune(hypo_weights: np.ndarray, multi_hypo: np.ndarray, threshold: float) \
            -> Tuple[np.ndarray, np.ndarray, int]:
        idx = np.argwhere(hypo_weights > threshold).flatten()
        hypo_weights = hypo_weights[idx]
        multi_hypo = multi_hypo[idx]
        return hypo_weights, multi_hypo
        
    @staticmethod
    def cap(hypo_weights: np.ndarray, multi_hypo: np.ndarray, M: int) \
            -> Tuple[np.ndarray, np.ndarray]:
        if len(hypo_weights) > M:
            idx = np.argsort(hypo_weights)
            hypo_weights = np.sort(hypo_weights)
            hypo_weights = hypo_weights[-M:]
            multi_hypo = multi_hypo[idx[-M:]]
        return hypo_weights, multi_hypo
            
    @staticmethod
    def merge(hypo_weights: np.ndarray, multi_hypo: np.ndarray, threshold: float, density: GaussianDensity,
              rad_sel: np.ndarray, no_birth_model: int=None) -> Tuple[np.ndarray, np.ndarray, int]:
        return density.mixtureReduction(hypo_weights, multi_hypo, threshold, rad_sel, no_birth_model)
        
        