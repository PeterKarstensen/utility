import numpy as np

from utility.utility.Structs import GaussianParam, ObjectData

def convertStateSpace(object_data_old: ObjectData, old_state_signature: np.ndarray[str, str],
                      new_state_signature: np.ndarray[str, str]) -> ObjectData:
    """ Converts state space information from a higher information to a lower information content. Applicable when a higher dimension
    is used to create tracks, but a lower dimension is used as the tracking model.

    Args:
        object_data_old (ObjectData): The objects data information with higher dimension
        old_state_signature (np.ndarray[str, str]): The higher dimensional state space
        new_state_signature (np.ndarray[str, str]): The state-space with lower information suitable for selected tracking model

    Returns:
        ObjectData: The object data with lower dimension
    """
    nx_new = len(new_state_signature)
    K, _, nbirth =  object_data_old.states.shape
    object_data_new: ObjectData = ObjectData(object_data_old.K, np.zeros((K, nx_new, nbirth)), object_data_old.idx, object_data_old.N)
    vel_info = old_state_signature == np.array([["v"], ["theta"]])
    for k in range(object_data_old.K):
        for j in range(object_data_old.N[k]):
            x = object_data_old.states[k,:,j]
            object_data_new.states[k,:,j] = [x[0],x[1],x[2]*np.cos(x[3]),x[2]*np.sin(x[3])]
    return object_data_new