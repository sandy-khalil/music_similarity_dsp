import librosa
import numpy as np

from dsp.preprocessing import load_audio
from dsp.rhythm import onset_detection, compute_tempogram
from dsp.melody import extract_pitch, pitch_to_contour
from dsp.alignment import melody_distance
from dsp.similarity import final_similarity

# ----------------------
# Load signals
# ----------------------
y1, sr = load_audio("data/song1.wav")
y2, sr = load_audio("data/song2.wav")

# ----------------------
# Rhythm
# ----------------------
# Use the DSP module functions directly (do NOT overwrite them)
odf1 = onset_detection(y1, sr)
odf2 = onset_detection(y2, sr)

temp1 = compute_tempogram(odf1, sr)  # Returns 1D vector (time-invariant)
temp2 = compute_tempogram(odf2, sr)  # Returns 1D vector (time-invariant)

print("Temp1 shape:", temp1.shape)
print("Temp2 shape:", temp2.shape)

# ----------------------
# Melody
# ----------------------
f01 = extract_pitch(y1, sr)
f02 = extract_pitch(y2, sr)

contour1 = pitch_to_contour(f01)
contour2 = pitch_to_contour(f02)

mel_dist = melody_distance(contour1, contour2)

# ----------------------
# Final similarity score
# ----------------------
score = final_similarity(temp1, temp2, mel_dist)

print("Similarity score:", score)
