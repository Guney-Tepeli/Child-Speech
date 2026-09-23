"""Synthetic disfluency injection: fluent speech in, stuttered speech out.

ToDo.md item 7, roadmap step 1. The corpus in this project is fluent speech
with no stuttering label, so the events have to be produced rather than found.
Each function below is the signal operation that the clinical description of
one event type actually names:

    inject_repetition    a segment is cut and re-spliced several times, with a
                         short pause between the copies.
    inject_prolongation  a segment is time-stretched with the pitch held,
                         which is what a phase vocoder does.
    inject_block         silence where speech was expected, followed by a
                         tense onset: the release is louder and its attack is
                         faster than the surrounding speech.

Every function takes an audio array and returns a new array plus an Event that
records where the disfluency ended up in the OUTPUT timeline. Output times are
not input times: the timeline moves as soon as the first event is inserted, so
a label written against the input would be wrong for every event after the
first one.

Times are in seconds throughout the public interface. Samples are used only
inside the functions.
"""

from dataclasses import dataclass, field

import librosa
import numpy as np

SR = 16000
CROSSFADE_MS = 8  # every splice is crossfaded by this much, to avoid clicks


@dataclass
class Event:
    """One injected disfluency, located in the output timeline."""
    type: str
    start: float
    end: float
    params: dict = field(default_factory=dict)


def _samples(ms, sr=SR):
    """Milliseconds to samples."""
    return int(round(ms * sr / 1000.0))


def _snap_to_zero_crossing(y, i, sr=SR, radius_ms=5):
    """Move a cut point to the nearest zero crossing.

    The crossfade does most of the anti-click work. This removes the DC step
    that a cut through a large sample value would otherwise leave behind.
    """
    radius = _samples(radius_ms, sr)
    lo, hi = max(0, i - radius), min(len(y) - 1, i + radius)
    if hi <= lo:
        return int(i)
    window = y[lo:hi]
    crossings = np.where(np.diff(np.signbit(window)))[0]
    if len(crossings) == 0:
        return int(i)
    return int(lo + crossings[np.argmin(np.abs(crossings + lo - i))])


def _concat_with_offsets(pieces, sr=SR, fade_ms=CROSSFADE_MS):
    """Crossfade-join pieces, and say where each one landed in the result.

    Every join overlaps the two pieces by n samples, so a piece starts at
    len(out) - n rather than at len(out). The offsets are returned instead of
    recomputed by the callers, because n is not the nominal fade length: it is
    capped by the length of whichever side is shorter.

    Offsets line up one to one with pieces, empty ones included.
    """
    fade = _samples(fade_ms, sr)
    pieces = [np.asarray(p, dtype=np.float32) for p in pieces]
    if not pieces:
        return np.zeros(0, dtype=np.float32), []
    out, offsets = pieces[0], [0]
    for piece in pieces[1:]:
        n = min(fade, len(out), len(piece))
        if n == 0:
            offsets.append(len(out))
            out = np.concatenate([out, piece])
            continue
        offsets.append(len(out) - n)
        t = np.linspace(0, 1, n, dtype=np.float32)
        joint = out[-n:] * np.cos(t * np.pi / 2) + piece[:n] * np.sin(t * np.pi / 2)
        out = np.concatenate([out[:-n], joint, piece[n:]])
    return out, offsets


def _crossfade_concat(pieces, sr=SR, fade_ms=CROSSFADE_MS):
    """Join pieces with an equal-power crossfade, so no splice clicks."""
    return _concat_with_offsets(pieces, sr, fade_ms)[0]


def inject_repetition(y, start, end, repeat_count=3, pause_ms=80, sr=SR):
    """Cut y[start:end] and splice it repeat_count times, with pauses.

    A repetition is the most common stuttering event and the easiest to make
    faithfully: the same acoustic material, produced again, separated by a
    short silence. repeat_count is the total number of times the segment is
    heard, so repeat_count=3 means the original plus two extra copies.

    start and end are in seconds. Returns (audio, Event).
    """
    if repeat_count < 2:
        raise ValueError("repeat_count must be at least 2 to be a repetition")
    i = _snap_to_zero_crossing(y, int(start * sr), sr)
    j = _snap_to_zero_crossing(y, int(end * sr), sr)
    if not 0 <= i < j <= len(y):
        raise ValueError(f"segment [{start}, {end}] does not fit in the audio")

    segment = y[i:j]
    pause = np.zeros(_samples(pause_ms, sr), dtype=np.float32)

    pieces = []
    for k in range(repeat_count):
        pieces.append(segment)
        if k < repeat_count - 1:
            pieces.append(pause)
    inserted = _crossfade_concat(pieces, sr)

    out, offsets = _concat_with_offsets([y[:i], inserted, y[j:]], sr)
    at = offsets[1]  # not i: the join into y[:i] overlaps the two
    event = Event(
        type="repetition",
        start=round(at / sr, 3),
        end=round((at + len(inserted)) / sr, 3),
        params={"repeat_count": repeat_count, "pause_ms": pause_ms,
                "segment_ms": round(1000 * len(segment) / sr, 1)},
    )
    return out, event


def inject_prolongation(y, start, end, stretch_factor=2.5, sr=SR):
    """Time-stretch y[start:end] by stretch_factor, pitch held.

    A prolongation is a sound held far longer than its normal duration at an
    unchanged pitch. A phase vocoder does exactly that; resampling would not,
    because resampling moves the pitch down along with the duration.

    librosa's `rate` is playback speed, so a stretch of `stretch_factor` is
    rate = 1 / stretch_factor. Values above roughly 3.5 start to sound
    metallic, which is the vocoder rather than the disfluency.

    start and end are in seconds. Returns (audio, Event).
    """
    if stretch_factor <= 1.0:
        raise ValueError("stretch_factor must be greater than 1.0")
    i = _snap_to_zero_crossing(y, int(start * sr), sr)
    j = _snap_to_zero_crossing(y, int(end * sr), sr)
    if not 0 <= i < j <= len(y):
        raise ValueError(f"segment [{start}, {end}] does not fit in the audio")

    stretched = librosa.effects.time_stretch(
        np.ascontiguousarray(y[i:j]), rate=1.0 / stretch_factor
    ).astype(np.float32)

    out, offsets = _concat_with_offsets([y[:i], stretched, y[j:]], sr)
    at = offsets[1]
    event = Event(
        type="prolongation",
        start=round(at / sr, 3),
        end=round((at + len(stretched)) / sr, 3),
        params={"stretch_factor": round(stretch_factor, 2),
                "source_ms": round(1000 * (j - i) / sr, 1)},
    )
    return out, event


def inject_block(y, insert_point, silence_ms=400, release_gain=1.5,
                 release_ms=120, sr=SR):
    """Insert silence at insert_point, then release with a tense onset.

    A block is not silence alone. The audible part is the effortful release
    after it, so the speech that follows the silence is amplified and given a
    faster attack than it had. A model trained on inserted silence alone would
    learn the pause, and a pause is not a block: fluent speech has pauses too.

    insert_point is in seconds. Returns (audio, Event).
    """
    i = _snap_to_zero_crossing(y, int(insert_point * sr), sr)
    if not 0 <= i < len(y):
        raise ValueError(f"insert_point {insert_point} is outside the audio")

    silence = np.zeros(_samples(silence_ms, sr), dtype=np.float32)

    release_len = min(_samples(release_ms, sr), len(y) - i)
    if release_len < _samples(30, sr):
        raise ValueError("not enough audio after insert_point for a release")

    # A ramp that reaches full amplitude in the first third of the release is
    # what makes the onset sound tense rather than merely loud.
    attack = np.minimum(1.0, np.linspace(0, 3, release_len, dtype=np.float32))
    release = y[i:i + release_len] * release_gain * attack

    out, offsets = _concat_with_offsets(
        [y[:i], silence, release, y[i + release_len:]], sr)
    out = np.clip(out, -1.0, 1.0)  # the gain can push peaks past full scale
    # Two joins sit before the end of the release, so the event is shorter
    # than silence_ms + release_ms by both of their overlaps.
    event = Event(
        type="block",
        start=round(offsets[1] / sr, 3),
        end=round((offsets[2] + len(release)) / sr, 3),
        params={"silence_ms": silence_ms, "release_gain": release_gain,
                "release_ms": release_ms},
    )
    return out, event
