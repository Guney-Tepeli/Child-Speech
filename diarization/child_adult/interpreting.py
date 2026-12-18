"""Train the child/adult classifier on mean-pooled WavLM embeddings.

Run build_dataset.py first; it fills dataset/child and tells you what the
adult class still needs.

Two things changed from the first version of this script:

1. The train/test split can be grouped by speaker. A plain random split lets
   different clips of the same child land in both halves, and the reported
   accuracy then measures voice recognition rather than age classification.
   Put a speakers.csv next to this file with "file,speaker" rows to switch to
   a grouped split.

2. Embeddings are cached to embeddings_cache.npz. Re-running the script after
   a parameter change no longer re-runs WavLM over the whole corpus.
"""

import csv
import hashlib
import os
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, AutoModel

# Paths are resolved relative to this file so the project can be moved.
HERE = Path(__file__).resolve().parent

DATASET_DIR = HERE / "dataset"
MODEL_NAME = "microsoft/wavlm-base-plus"
OUTPUT_MODEL = HERE / "child_adult_classifier.pkl"
CACHE_FILE = HERE / "embeddings_cache.npz"
SPEAKER_MAP = HERE / "speakers.csv"

MIN_PER_CLASS = 60

labels = {"child": 0, "adult": 1}
target_names = ["child", "adult"]


# ------------------------------------------------------------------
# collect files first, so a missing class fails before WavLM loads
# ------------------------------------------------------------------
def collect_files():
    found = {}
    for label_name in labels:
        folder = DATASET_DIR / label_name
        paths = []
        if folder.is_dir():
            for root, _, files in os.walk(folder):
                for name in sorted(files):
                    if name.lower().endswith((".wav", ".flac", ".mp3", ".m4a")):
                        paths.append(os.path.join(root, name))
        found[label_name] = paths
    return found


files_by_label = collect_files()

print("Class counts:")
for label_name, paths in files_by_label.items():
    print(f"  {label_name}: {len(paths)}")

short = [n for n, p in files_by_label.items() if len(p) < MIN_PER_CLASS]
if short:
    raise SystemExit(
        f"\nNot enough data in: {', '.join(short)} "
        f"(need at least {MIN_PER_CLASS} clips each).\n"
        f"Run build_dataset.py and read dataset/adult/README.md."
    )


# ------------------------------------------------------------------
# embeddings, cached by file path + mtime + size
# ------------------------------------------------------------------
print(f"\nLoading {MODEL_NAME} ...")
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
wavlm = AutoModel.from_pretrained(MODEL_NAME)
wavlm.eval()


def cache_key(path):
    st = os.stat(path)
    raw = f"{path}|{st.st_mtime_ns}|{st.st_size}".encode()
    return hashlib.sha1(raw).hexdigest()


def extract_embedding(audio_path):
    wav, _ = librosa.load(audio_path, sr=16000, mono=True)
    inputs = feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        outputs = wavlm(**inputs)
    # [1, time, 768] -> [768]
    return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()


cache = {}
if CACHE_FILE.exists():
    with np.load(CACHE_FILE) as data:
        cache = {k: data[k] for k in data.files}
    print(f"Cache: {len(cache)} embeddings")

X, y, groups, used_paths = [], [], [], []
speakers = {}
if SPEAKER_MAP.exists():
    with open(SPEAKER_MAP, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            speakers[row["file"]] = row["speaker"]
    print(f"Speaker map: {len(speakers)} entries")

hits = 0
for label_name, label_id in labels.items():
    for audio_path in files_by_label[label_name]:
        key = cache_key(audio_path)
        if key in cache:
            emb = cache[key]
            hits += 1
        else:
            try:
                emb = extract_embedding(audio_path)
            except Exception as e:
                print(f"skipped {audio_path}: {e}")
                continue
            cache[key] = emb

        name = os.path.basename(audio_path)
        X.append(emb)
        y.append(label_id)
        used_paths.append(audio_path)
        # Without a speaker map each clip is its own group, which makes the
        # grouped split degenerate to a random one.
        groups.append(speakers.get(name, f"{label_name}:{name}"))

np.savez_compressed(CACHE_FILE, **cache)
print(f"Embeddings: {len(X)} ({hits} from cache)")

X = np.array(X)
y = np.array(y)
groups = np.array(groups)


# ------------------------------------------------------------------
# split
# ------------------------------------------------------------------
if speakers:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(
        f"\nGrouped split by speaker: "
        f"{len(set(groups[train_idx]))} train speakers, "
        f"{len(set(groups[test_idx]))} test speakers"
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(
        "\nWARNING: no speakers.csv, so the split is random. Clips of the same\n"
        "speaker can appear in both halves and the scores below will read\n"
        "higher than the model's real performance on a new speaker."
    )


# ------------------------------------------------------------------
# train and report
# ------------------------------------------------------------------
classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=3000, class_weight="balanced"),
)

print("\nTraining ...")
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

print("Confusion Matrix (rows: true child/adult, cols: predicted):")
print(confusion_matrix(y_test, y_pred))

joblib.dump(classifier, OUTPUT_MODEL)
print(f"\nModel saved: {OUTPUT_MODEL}")
