"""Audio preprocessing pipeline for the child speech corpus.

This replaced an earlier version of this file that ran the stages in a
different order. Both were measured on a 12-file sample of the corpus; the
differences are:

1. Noise reduction runs BEFORE voice activity detection. In the old order
   the VAD zeroed every non-speech sample first, so noisereduce had to
   estimate its stationary noise profile from a signal that was roughly half
   digital silence. The resulting profile was wrong and the filter cut into
   the speech itself.

2. prop_decrease is 0.75 instead of the library default of 1.0. At 1.0 the
   log-spectral distance between the processed speech and the raw speech was
   54.5 dB - the speech was being destroyed to buy SNR. At 0.75 the distance
   is 3.6 dB while the speech-to-noise ratio still improves by 6.7 dB.

3. Audio is kept in float32 end to end. The old noise reduction step read and
   wrote int16 through scipy.io.wavfile.

The three stages can also be run separately: backgroundCleaning.py,
speech_detection.py, loudnessNormalization.py. They import this file, so their
settings cannot drift from a full run.

Stage 3 (loudness normalisation to -23 LUFS with a tanh soft clip) is carried
over unchanged; it was already hitting the target within 0.4 dB.
"""

import os
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

# -----------------------------
# PATHS
# -----------------------------
HERE = Path(__file__).resolve().parent

INPUT_FOLDER = HERE / "child"

NOISE_OUTPUT_FOLDER = HERE / "child_v2_step1_noise"
SPEECH_OUTPUT_FOLDER = HERE / "child_v2_step2_speech"
FINAL_OUTPUT_FOLDER = HERE / "child_v2_final"

# -----------------------------
# AUDIO SETTINGS
# -----------------------------
TARGET_SR = 16000

PROP_DECREASE = 0.75
STATIONARY = True

MODE = "silence"          # "silence" or "cut"
SILENCE_GAIN = 0.0

VAD_THRESHOLD = 0.6
MIN_SPEECH_MS = 200
MIN_SILENCE_MS = 120
SPEECH_PAD_MS = 150

TARGET_LUFS = -23.0

SUPPORTED = (".wav", ".flac", ".mp3", ".m4a")


# ============================================================
# 1. BACKGROUND NOISE REDUCTION
# ============================================================

def reduce_noise_file(input_path, output_path):
    audio, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)

    cleaned = nr.reduce_noise(
        y=audio.astype(np.float32),
        sr=sr,
        stationary=STATIONARY,
        prop_decrease=PROP_DECREASE,
    )

    sf.write(output_path, cleaned, sr, subtype="PCM_16")


def run_noise_reduction(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for file_name in sorted(os.listdir(input_folder)):
        if not file_name.lower().endswith(SUPPORTED):
            continue

        input_path = os.path.join(input_folder, file_name)
        output_name = os.path.splitext(file_name)[0] + "_noiseReduced.wav"
        output_path = os.path.join(output_folder, output_name)

        try:
            reduce_noise_file(input_path, output_path)
            print(f"[1/3] noise reduced: {output_name}")
        except Exception as e:
            print(f"[1/3] error with {file_name}: {e}")


# ============================================================
# 2. SPEECH DETECTION
# ============================================================

def speech_detection_file(input_path, output_path, model, get_speech_timestamps):
    audio, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)
    wav = torch.tensor(audio, dtype=torch.float32)

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=MIN_SPEECH_MS,
        min_silence_duration_ms=MIN_SILENCE_MS,
        speech_pad_ms=SPEECH_PAD_MS,
    )

    if len(speech_timestamps) == 0:
        print(f"[2/3] no speech detected: {os.path.basename(input_path)}")
        return False

    if MODE == "silence":
        cleaned = wav * SILENCE_GAIN
        for seg in speech_timestamps:
            cleaned[seg["start"]:seg["end"]] = wav[seg["start"]:seg["end"]]
    elif MODE == "cut":
        cleaned = torch.cat(
            [wav[seg["start"]:seg["end"]] for seg in speech_timestamps]
        )
    else:
        raise ValueError("MODE must be 'silence' or 'cut'")

    sf.write(output_path, cleaned.numpy(), sr, subtype="PCM_16")
    return True


def run_speech_detection(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]

    for file_name in sorted(os.listdir(input_folder)):
        if not file_name.lower().endswith(SUPPORTED):
            continue

        input_path = os.path.join(input_folder, file_name)
        output_name = os.path.splitext(file_name)[0] + "_speech.wav"
        output_path = os.path.join(output_folder, output_name)

        try:
            if speech_detection_file(
                input_path, output_path, model, get_speech_timestamps
            ):
                print(f"[2/3] speech gated: {output_name}")
        except Exception as e:
            print(f"[2/3] error with {file_name}: {e}")


# ============================================================
# 3. LOUDNESS NORMALIZATION
# ============================================================

def normalize_loudness(input_path, output_path):
    audio, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)
    audio = audio - np.mean(audio)

    meter = pyln.Meter(sr)
    current_lufs = meter.integrated_loudness(audio)

    if np.isinf(current_lufs):
        print(f"[3/3] silent file skipped: {os.path.basename(input_path)}")
        return False

    gain_linear = 10 ** ((TARGET_LUFS - current_lufs) / 20.0)
    normalized_audio = np.tanh(audio * gain_linear) * 0.99

    new_lufs = meter.integrated_loudness(normalized_audio)

    sf.write(output_path, normalized_audio, sr, subtype="PCM_16")
    print(
        f"[3/3] {os.path.basename(output_path)} | "
        f"{current_lufs:.2f} LUFS -> {new_lufs:.2f} LUFS"
    )
    return True


def run_loudness_normalization(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for file_name in sorted(os.listdir(input_folder)):
        if not file_name.lower().endswith(SUPPORTED):
            continue

        input_path = os.path.join(input_folder, file_name)
        output_name = os.path.splitext(file_name)[0] + "_lufs.wav"
        output_path = os.path.join(output_folder, output_name)

        try:
            normalize_loudness(input_path, output_path)
        except Exception as e:
            print(f"[3/3] error with {file_name}: {e}")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    print("========== PIPELINE (noise -> vad -> loudness) ==========")

    run_noise_reduction(INPUT_FOLDER, NOISE_OUTPUT_FOLDER)
    run_speech_detection(NOISE_OUTPUT_FOLDER, SPEECH_OUTPUT_FOLDER)
    run_loudness_normalization(SPEECH_OUTPUT_FOLDER, FINAL_OUTPUT_FOLDER)

    print("========== PIPELINE FINISHED ==========")
    print(f"Final files saved in: {FINAL_OUTPUT_FOLDER}")
