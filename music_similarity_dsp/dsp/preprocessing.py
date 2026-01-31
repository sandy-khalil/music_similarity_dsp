import librosa
import numpy as np
from config import SR

def load_audio(path):
    """
    Input:  audio file path
    Output: y (1D mono signal), sr
    """
    y, sr = librosa.load(path, sr=SR, mono=True)
    y = y / np.max(np.abs(y))  # normalize
    return y, sr

