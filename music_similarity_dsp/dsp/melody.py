import numpy as np
import librosa

HOP_LENGTH = 512
def extract_pitch(y, sr):
    """
    Input:  time-domain signal
    Output: pitch contour (Hz)
    """
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
        hop_length=HOP_LENGTH
    )
    f0[~voiced_flag] = np.nan
    return f0





def pitch_to_contour(f0):
    """
    Input:  pitch in Hz
    Output: relative pitch contour
    """
    f0 = np.nan_to_num(f0)
    log_pitch = np.log2(f0 + 1e-6)
    contour = np.diff(log_pitch)
    contour = contour / np.std(contour)
    return contour

