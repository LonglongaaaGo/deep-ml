import math
import numpy as np
def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    a = np.array(a)
    b = np.array(b)
    out = np.linalg.norm(b-a)
    return out
