import numpy as np

def ceilToNearestMultiple(val: int, d: int):
    temp = val/d
    temp_int = int(temp)
    # Check whether a multiple already
    if temp % 1 == 0:
        return val, temp_int
    # Not an integer, ceil to nearest
    else:
        return int(d*temp_int + d), temp_int+1

    