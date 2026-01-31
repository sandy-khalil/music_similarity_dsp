import librosa
import numpy as np
from config import N_FFT, HOP_LENGTH

print("USING rhythm.py FROM:", __file__)
def onset_detection(y, sr):
    """
    Input:  time-domain signal y
    Output: onset envelope (ODF)
    """
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    flux = np.diff(S, axis=1)
    flux = np.maximum(0, flux)
    odf = np.sum(flux, axis=0)
    return odf


def compute_tempogram(odf, sr):
    tempogram = librosa.feature.tempogram(
        onset_envelope=odf,
        sr=sr,
        hop_length=HOP_LENGTH
    )

    print("DEBUG tempogram raw shape:", tempogram.shape)

    tempogram_mean = np.mean(tempogram, axis=1)

    print("DEBUG tempogram mean shape:", tempogram_mean.shape)

    tempogram_mean /= np.linalg.norm(tempogram_mean) + 1e-8

    return tempogram_mean


