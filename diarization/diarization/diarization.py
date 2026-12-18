import os
from pathlib import Path

import torch
import torchaudio
from pyannote.audio import Pipeline

# ---------------------------------------------------------------
# Paths are resolved relative to this file so the project can be
# moved without editing the source.
# ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_PATH = PROJECT_ROOT / "voices" / "FINAL.wav"
OUTPUT_DIR = PROJECT_ROOT / "voices" / "segments"

MIN_SEGMENT_SECONDS = 0.50
NUM_SPEAKERS = 2

# The Hugging Face token is read from the environment. Never commit a
# token to source control.
#   export HF_TOKEN="hf_..."
HF_TOKEN = os.environ.get("HF_TOKEN")

# Every checkpoint this pipeline needs is already in the local Hugging Face
# cache, so HF_HUB_OFFLINE=1 runs it with no token and no network. Demanding a
# token in that case contradicts the offline command in Structure.md.
OFFLINE = os.environ.get("HF_HUB_OFFLINE", "0") not in ("", "0")

if not HF_TOKEN and not OFFLINE:
    raise SystemExit(
        "HF_TOKEN is not set. Create a token at "
        "https://huggingface.co/settings/tokens and export it:\n"
        '    export HF_TOKEN="hf_..."\n'
        "Or run from the local model cache, with no token:\n"
        "    HF_HUB_OFFLINE=1 python3 diarization.py"
    )


pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN,
)

print("Reading file...")

output = pipeline(str(AUDIO_PATH), num_speakers=NUM_SPEAKERS)

# pyannote.audio 4.x returns a DiarizeOutput; 3.x returned an Annotation.
annotation = getattr(output, "speaker_diarization", output)

print("Diarization complete. Slicing audio...")
waveform, sample_rate = torchaudio.load(str(AUDIO_PATH))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

segment_idx = 1
for turn, _, speaker in annotation.itertracks(yield_label=True):
    start_time = turn.start
    end_time = turn.end

    if (end_time - start_time) < MIN_SEGMENT_SECONDS:
        continue

    print(f"{start_time:.1f} --> {end_time:.1f} : {speaker}")

    start_frame = int(start_time * sample_rate)
    end_frame = int(end_time * sample_rate)

    segment = waveform[:, start_frame:end_frame]

    filename = f"{segment_idx:03d}_{speaker}_{start_time:.1f}s_{end_time:.1f}s.wav"
    torchaudio.save(str(OUTPUT_DIR / filename), segment, sample_rate)

    segment_idx += 1

print(f"All segments saved to {OUTPUT_DIR}")
