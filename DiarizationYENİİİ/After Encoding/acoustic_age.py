"""Acoustic child/adult cues: F0 plus LPC formants.

Vocal tract length scales formant frequencies. A child's shorter tract pushes
F3/F4 well above an adult's, and that cue is far more robust than F0 alone,
which overlaps heavily between children and adult women.
"""
import glob, json, os, random, sys
import numpy as np
import librosa
import scipy.signal

SR = 16000


def formants(seg, sr=SR, order=14):
    """Median F1..F4 over voiced frames, from LPC roots."""
    seg = librosa.effects.preemphasis(seg, coef=0.97)
    frames = librosa.util.frame(seg, frame_length=512, hop_length=256).T
    if len(frames) == 0:
        return None
    rms = np.sqrt((frames ** 2).mean(axis=1))
    keep = frames[rms > np.percentile(rms, 60)]  # loudest 40% = voiced-ish
    out = []
    win = np.hamming(512)
    for fr in keep[:400]:
        try:
            a = librosa.lpc(fr * win, order=order)
        except Exception:
            continue
        r = np.roots(a)
        r = r[np.imag(r) > 0]
        if len(r) == 0:
            continue
        f = np.sort(np.angle(r) * sr / (2 * np.pi))
        f = f[(f > 200) & (f < 5200)]
        if len(f) >= 4:
            out.append(f[:4])
    if len(out) < 5:
        return None
    return np.median(np.array(out), axis=0)


def f0_median(seg, sr=SR):
    f0, _, _ = librosa.pyin(seg, fmin=70, fmax=500, sr=sr,
                            frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0)]
    v = v[v > 75]
    return float(np.median(v)) if len(v) else np.nan


def profile(paths, label, limit=None):
    random.seed(0)
    if limit and len(paths) > limit:
        paths = random.sample(paths, limit)
    F0, F = [], []
    for p in paths:
        y, _ = librosa.load(p, sr=SR, mono=True)
        y = y[np.abs(y) > 1e-4]  # drop VAD-zeroed padding
        if len(y) < SR * 0.4:
            continue
        fm = formants(y)
        if fm is None:
            continue
        F.append(fm)
        F0.append(f0_median(y))
    F = np.array(F)
    F0 = np.array([x for x in F0 if np.isfinite(x)])
    med = np.median(F, axis=0)
    # formant dispersion: mean spacing between successive formants.
    # Smaller spacing = longer vocal tract = adult.
    disp = np.median(np.diff(F, axis=1).mean(axis=1))
    print(f"{label:26s} n={len(F):3d}  F0={np.median(F0):6.1f}  "
          f"F1={med[0]:6.0f} F2={med[1]:6.0f} F3={med[2]:6.0f} F4={med[3]:6.0f}  "
          f"dispersion={disp:6.0f} Hz")
    return dict(label=label, n=int(len(F)), f0=float(np.median(F0)),
                formants=[float(x) for x in med], dispersion=float(disp))


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

CHILD_REFERENCE = os.path.join(
    PROJECT_ROOT, "Final Diarization", "child_v2_final")


def main(argv):
    """Profile each folder given on the command line against the child corpus.

    A folder whose dispersion sits well below the reference is adult speech;
    one that matches it is another child. Usage:

        python3 acoustic_age.py /path/to/folder [/path/to/another] ...
    """
    print(f"{'source':26s} {'':4s}  {'F0':>6s}  formants (Hz)")
    print("-" * 104)

    reference = sorted(glob.glob(os.path.join(CHILD_REFERENCE, "*.wav")))
    if reference:
        profile(reference, "REFERENCE child corpus", limit=40)
    else:
        print("child reference corpus not found; showing folders only")

    for folder in argv:
        paths = sorted(glob.glob(os.path.join(folder, "*.wav")))
        if not paths:
            print(f"{os.path.basename(folder.rstrip('/')):26s} no .wav files")
            continue
        profile(paths, os.path.basename(folder.rstrip("/"))[:26], limit=120)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(main.__doc__.split("Usage:")[1].strip())
    main(sys.argv[1:])
