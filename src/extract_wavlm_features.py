"""Extract WavLM features for every SEP-28k clip on disk, once.

Which WavLM layer carries stuttering information is an open question for
WavLM - the layer finding in the literature is for wav2vec 2.0 - so nothing is
decided here. Every layer is kept: the 12 transformer layers plus the
convolutional front end's output, 13 in all. Choosing the layer is a training
decision and is made on the dev set, not by this script.

Each layer is pooled over time into mean and standard deviation. The mean
alone erases timing, and a repetition is a pattern in time; the standard
deviation keeps a little of that at no cost. Attention pooling over frames is
the stronger option if this is not enough, and it needs the frames, which are
not stored here.

Output, under corpora/sep28k/features/ (git-ignored, derived from licensed
audio):

    wavlm-base-plus_meanstd.npy   float16, shape [clips, 13, 1536]
    wavlm-base-plus_index.csv     Show, EpId, ClipId per row of the array

float16 halves the file to about 0.8 GB. The precision lost is far below
what a linear classifier can use.

Runs on Apple's MPS backend when available, else CPU. Resumable: progress is
written into the array as it goes, and a re-run continues from the last
completed batch.

Usage:
    python src/extract_wavlm_features.py --limit 64    # timing test
    python src/extract_wavlm_features.py
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
SEP_DIR = ROOT / "corpora" / "sep28k"
LABELS = SEP_DIR / "ml-stuttering-events-dataset" / "SEP-28k_labels.csv"
CLIPS = SEP_DIR / "clips"
OUT_DIR = SEP_DIR / "features"

MODEL_NAME = "microsoft/wavlm-base-plus"
SR = 16000
CLIP_SAMPLES = 3 * SR


def clip_index():
    """Every labelled clip that exists on disk, in label-file order."""
    labels = pd.read_csv(LABELS, dtype={"EpId": str}, skipinitialspace=True)
    labels["Show"] = labels["Show"].str.strip()
    labels["EpId"] = labels["EpId"].str.strip()
    paths = [CLIPS / s / e / f"{s}_{e}_{c}.wav"
             for s, e, c in zip(labels["Show"], labels["EpId"], labels["ClipId"])]
    keep = [p.exists() for p in paths]
    index = labels.loc[keep, ["Show", "EpId", "ClipId"]].reset_index(drop=True)
    index["path"] = [p for p, k in zip(paths, keep) if k]
    return index


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N clips, into a separate test file")
    args = ap.parse_args()

    index = clip_index()
    if args.limit:
        index = index.iloc[:args.limit]
    n = len(index)

    stem = "wavlm-base-plus" + (f"_test{args.limit}" if args.limit else "")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    array_path = OUT_DIR / f"{stem}_meanstd.npy"
    index_path = OUT_DIR / f"{stem}_index.csv"
    progress_path = OUT_DIR / f"{stem}_progress.json"

    index[["Show", "EpId", "ClipId"]].to_csv(index_path, index=False)

    device = pick_device()
    print(f"{n} clips, device {device}, model {MODEL_NAME}", flush=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    n_layers = model.config.num_hidden_layers + 1
    dim = model.config.hidden_size

    done = 0
    if array_path.exists() and progress_path.exists():
        meta = json.loads(progress_path.read_text())
        if meta.get("n") == n:
            done = meta["done"]
            feats = np.load(array_path, mmap_mode="r+")
            print(f"resuming at clip {done}", flush=True)
    if done == 0:
        feats = np.lib.format.open_memmap(
            array_path, mode="w+", dtype=np.float16, shape=(n, n_layers, 2 * dim))

    def embed(wavs):
        """[len(wavs), 13, 1536]. All wavs in one call must share a length."""
        inputs = feature_extractor(wavs, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            out = model(inputs["input_values"].to(device), output_hidden_states=True)
        # hidden_states: tuple of 13 tensors [batch, frames, 768]
        hidden = torch.stack(out.hidden_states, dim=1)
        pooled = torch.cat([hidden.mean(dim=2), hidden.std(dim=2)], dim=-1)
        return pooled.float().cpu().numpy().astype(np.float16)

    start, start_done = time.time(), done
    for b in range(done, n, args.batch_size):
        rows = index.iloc[b:b + args.batch_size]
        wavs = []
        for path in rows["path"]:
            wav, sr = sf.read(path, dtype="float32")
            if sr != SR:
                raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
            wavs.append(wav)

        # A handful of SEP-28k clips are labelled shorter than 3 s (9 of the
        # 20896 downloaded, 2.54-2.9 s). Padding them to batch with the rest
        # would add silence, and silence is what a block looks like, so they
        # run one at a time at their true length instead.
        full = [i for i, w in enumerate(wavs) if len(w) == CLIP_SAMPLES]
        other = [i for i, w in enumerate(wavs) if len(w) != CLIP_SAMPLES]
        pooled = np.empty((len(wavs), n_layers, 2 * dim), dtype=np.float16)
        if full:
            pooled[full] = embed([wavs[i] for i in full])
        for i in other:
            pooled[i] = embed([wavs[i]])[0]
        feats[b:b + len(rows)] = pooled

        done = b + len(rows)
        feats.flush()
        progress_path.write_text(json.dumps({"n": n, "done": done}))
        if done % (args.batch_size * 20) == 0 or done == n:
            elapsed = time.time() - start
            eta = elapsed / max(done - start_done, 1) * (n - done)
            print(f"{done}/{n} clips, {elapsed / 60:.1f} min elapsed, "
                  f"~{eta / 60:.1f} min left", flush=True)

    bad = int(np.isnan(np.asarray(feats, dtype=np.float32)).any(axis=(1, 2)).sum())
    print(f"done: {n} clips in {(time.time() - start) / 60:.1f} min, "
          f"{bad} rows with NaN -> {array_path}", flush=True)


if __name__ == "__main__":
    main()
