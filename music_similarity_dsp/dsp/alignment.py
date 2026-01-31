from librosa.sequence import dtw
import numpy as np

def melody_distance(c1, c2):
    """
    Input:  two pitch contours
    Output: DTW distance
    """
    D, wp = dtw(c1.reshape(1, -1), c2.reshape(1, -1), metric='euclidean')
    return D[-1, -1]

