import numpy as np

def cosine_similarity(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

def final_similarity(temp1, temp2, mel_dist, alpha=0.7):
    S_rhythm = cosine_similarity(temp1, temp2)
    S_melody = np.exp(-mel_dist)
    return alpha * S_melody + (1 - alpha) * S_rhythm

