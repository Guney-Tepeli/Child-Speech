"""Populate dataset/child and dataset/adult for the child/adult classifier.

The child class is filled from the preprocessed corpus in
Final Diarization/child_v2_final. The adult class has no source inside this
project: every recording that was checked - clean_9m.WAV (both diarized
speakers), test_audios, and the corpus itself - profiles as child speech.
See dataset/adult/README.md for what still has to be recorded or sourced.

Training and inference audio must go through the same preprocessing, so this
script also runs the corpus chain over the diarized test segments.
"""

import shutil
import sys
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]

CORPUS_FINAL = PROJECT_ROOT / "Final Diarization" / "child_v2_final"

DATASET_DIR = HERE / "dataset"
CHILD_DIR = DATASET_DIR / "child"
ADULT_DIR = DATASET_DIR / "adult"

TEST_SEGMENTS = HERE / "test" / "segments"
TEST_SEGMENTS_PREPPED = HERE / "test" / "segments_prepped"

TARGET_SR = 16000
TARGET_LUFS = -23.0
PROP_DECREASE = 0.75

MIN_PER_CLASS = 60


def preprocess(in_path, out_path):
    """Noise reduction then loudness normalisation, matching Final Diarization/3in1.py.

    The VAD stage is skipped here: these clips are already speech-only
    diarization output, so gating them again would only clip the edges.
    """
    audio, sr = librosa.load(in_path, sr=TARGET_SR, mono=True)
    audio = nr.reduce_noise(
        y=audio.astype(np.float32), sr=sr,
        stationary=True, prop_decrease=PROP_DECREASE,
    )
    audio = audio - np.mean(audio)

    meter = pyln.Meter(sr)
    lufs = meter.integrated_loudness(audio)
    if np.isinf(lufs):
        return False

    audio = np.tanh(audio * 10 ** ((TARGET_LUFS - lufs) / 20.0)) * 0.99
    sf.write(out_path, audio, sr, subtype="PCM_16")
    return True


def fill_child():
    CHILD_DIR.mkdir(parents=True, exist_ok=True)

    if not CORPUS_FINAL.is_dir():
        sys.exit(
            f"Corpus not found: {CORPUS_FINAL}\n"
            'Run "Final Diarization/3in1.py" first.'
        )

    n = 0
    for src in sorted(CORPUS_FINAL.glob("*.wav")):
        shutil.copy2(src, CHILD_DIR / src.name)
        n += 1
    print(f"child: {n} files -> {CHILD_DIR}")
    return n


def prep_test_segments():
    if not TEST_SEGMENTS.is_dir():
        print(f"test segments not found: {TEST_SEGMENTS}")
        return 0

    TEST_SEGMENTS_PREPPED.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in sorted(TEST_SEGMENTS.glob("*.wav")):
        if preprocess(str(src), str(TEST_SEGMENTS_PREPPED / src.name)):
            n += 1
    print(f"test segments: {n} files -> {TEST_SEGMENTS_PREPPED}")
    return n


def write_adult_readme():
    ADULT_DIR.mkdir(parents=True, exist_ok=True)
    (ADULT_DIR / "README.md").write_text(
        "# Adult class - missing\n"
        "\n"
        "This folder has to hold adult speech recordings before\n"
        "`interpreting.py` can train anything. Nothing in this project\n"
        "supplies them.\n"
        "\n"
        "## What was checked\n"
        "\n"
        "Every recording in the project was profiled on fundamental frequency\n"
        "and on LPC formant dispersion, which tracks vocal tract length and\n"
        "separates children from adults far more reliably than F0 alone.\n"
        "Larger dispersion means a shorter tract, so a younger speaker.\n"
        "\n"
        "| Source | F0 | F3 | Formant dispersion |\n"
        "| --- | --- | --- | --- |\n"
        "| Corpus reference, known child (40 files) | 269 Hz | 2965 Hz | 1149 Hz |\n"
        "| clean_9m.WAV, SPEAKER_00 (104 seg) | 245 Hz | 3120 Hz | 1071 Hz |\n"
        "| clean_9m.WAV, SPEAKER_01 (22 seg) | 272 Hz | 3364 Hz | 1206 Hz |\n"
        "| test_audios (13 files) | 245 Hz | 3167 Hz | 1138 Hz |\n"
        "| FINAL.wav, SPEAKER_00 (5 seg) | 248 Hz | 2753 Hz | 805 Hz |\n"
        "| FINAL.wav, SPEAKER_01 (7 seg) | 231 Hz | 2196 Hz | 882 Hz |\n"
        "\n"
        "Both speakers in clean_9m.WAV, and the test_audios stimuli, sit in\n"
        "the child range. The only adult-looking material is the twelve\n"
        "FINAL.wav segments, roughly 12 seconds in total. That is far too\n"
        "little to train a class against 222 child clips.\n"
        "\n"
        "## What is needed\n"
        "\n"
        "- At least 60 clips, ideally matching the child class at around 222.\n"
        "- Several different adult speakers, not one person repeated. A single\n"
        "  speaker teaches the model that voice rather than adulthood.\n"
        "- Both male and female speakers.\n"
        "- The same recording conditions as the child corpus where possible.\n"
        "- Clip lengths near the child mean of 4.2 seconds.\n"
        "\n"
        "Drop the files in here as .wav, then run `build_dataset.py` again\n"
        "followed by `interpreting.py`.\n"
        "\n"
        "Sourcing note: the examiner's turns in a recorded assessment session\n"
        "are the natural match, since they share the room and the microphone\n"
        "with the child. Run `diarization.py` over such a session and keep the\n"
        "examiner's cluster.\n",
        encoding="utf-8",
    )
    return len(list(ADULT_DIR.glob("*.wav")))


if __name__ == "__main__":
    print("=== building dataset ===")
    n_child = fill_child()
    n_adult = write_adult_readme()
    print(f"adult: {n_adult} files -> {ADULT_DIR}")
    prep_test_segments()

    print("\n=== class balance ===")
    print(f"child: {n_child}")
    print(f"adult: {n_adult}")

    if n_adult < MIN_PER_CLASS:
        print(
            f"\nBLOCKED: the adult class needs at least {MIN_PER_CLASS} clips "
            f"and has {n_adult}.\n"
            f"Training cannot start. See {ADULT_DIR / 'README.md'}."
        )
        sys.exit(1)

    print("\nBoth classes present. Next: python3 interpreting.py")
