"""Run each injection once over one clip, so the output can be listened to.

This is a listening check, not a unit test. The measurable question - can a
listener tell a synthetic event from a real one - is roadmap step 1 in ToDo.md
and needs SEP-28k examples to compare against. This script only produces the
three files to play.

No audio ships with this repository, so name the clip to use. Any recording of
speech works; a few seconds of someone talking is enough:

    python src/test_generator.py path/to/clip.wav

The three outputs are written next to the input.

soundfile cannot open m4a, and librosa 1.0 no longer falls back to audioread.
Convert once first. ffmpeg does it, and so does afconvert, which ships with
macOS:

    afconvert -f WAVE -d LEI16@16000 -c 1 clip.m4a clip.wav

Event positions are a fraction of the clip's length rather than fixed seconds,
so the script works on a clip of any duration.
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from disfluency_generator import (  # noqa: E402
    SR, inject_block, inject_prolongation, inject_repetition,
)

def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python src/test_generator.py path/to/clip.wav")

    in_path = Path(sys.argv[1])
    if not in_path.exists():
        raise SystemExit(f"input not found: {in_path}")

    y, sr = librosa.load(in_path, sr=SR, mono=True)
    y = y.astype(np.float32)
    duration = len(y) / sr
    print(f"input: {in_path.name}  {duration:.2f} s  {sr} Hz")

    if duration < 1.0:
        raise SystemExit("clip is shorter than 1 s; use a longer one")

    out_dir = in_path.parent  # outputs land next to the input

    # A segment a third of the way in, 250 ms long: long enough to carry a
    # syllable, short enough that the repetition sounds like a repetition
    # rather than a repeated phrase.
    seg_start = duration * 0.33
    seg_end = min(seg_start + 0.25, duration - 0.05)

    runs = [
        ("output_repetition.wav",
         lambda: inject_repetition(y, seg_start, seg_end,
                                   repeat_count=3, pause_ms=80, sr=sr)),
        ("output_prolongation.wav",
         lambda: inject_prolongation(y, seg_start, seg_end,
                                     stretch_factor=2.5, sr=sr)),
        ("output_block.wav",
         lambda: inject_block(y, seg_start, silence_ms=400,
                              release_gain=1.5, sr=sr)),
    ]

    for name, run in runs:
        out, event = run()
        sf.write(out_dir / name, out, sr)
        print(f"{name:26s} {len(out) / sr:5.2f} s  "
              f"{event.type} at {event.start:.2f}-{event.end:.2f} s  "
              f"{event.params}")

    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
