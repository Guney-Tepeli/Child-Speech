from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pyloudnorm as pyln

# Paths are resolved relative to this file so the project can be moved.
HERE = Path(__file__).resolve().parent

input_path = str(
    HERE
    / "child_v2_step2_speech"
    / "a frog and a dog and a kid_noiseReduced_speech.wav"
)
TARGET_SR = 16000
TARGET_LUFS = -23.0

y_orig, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)
y_orig = y_orig - np.mean(y_orig)

meter = pyln.Meter(sr)
current_lufs = meter.integrated_loudness(y_orig)
gain_needed_db = TARGET_LUFS - current_lufs

# Soft clipping
gain_linear = 10 ** (gain_needed_db / 20.0)
audio_boosted = y_orig * gain_linear
y_norm = np.tanh(audio_boosted) * 0.99

plt.figure(figsize=(14, 6))

plt.subplot(2, 1, 1)
librosa.display.waveshow(y_orig, sr=sr, color='blue', alpha=0.7)
plt.title(f'Orijinal Ses ({current_lufs:.2f} LUFS)')
plt.ylim(-1.0, 1.0)
plt.ylabel('Genlik')

plt.subplot(2, 1, 2)
new_lufs = meter.integrated_loudness(y_norm)
librosa.display.waveshow(y_norm, sr=sr, color='green', alpha=0.7)
plt.title(f'Islenmis Ses - tanh soft clip ({new_lufs:.2f} LUFS)')
plt.ylim(-1.0, 1.0)
plt.ylabel('Genlik')
plt.xlabel('Zaman (saniye)')

plt.tight_layout()
plt.show()
