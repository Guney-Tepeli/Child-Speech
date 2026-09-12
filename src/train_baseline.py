"""Baseline stuttering event detection: frozen WavLM features, linear heads.

Run extract_wavlm_features.py first. This script decides nothing about the
audio; it only picks a layer and fits one linear classifier per event type.

Five event types are predicted independently, because a clip can carry more
than one. Accuracy is not reported: the classes are rare, and a model that
predicts "fluent" for everything would score well on accuracy while detecting
nothing. Per-class F1 and the macro average are what the field reports.

Split (option B of the two discussed):

    test    the official SEP28k-E test speakers, untouched, so the numbers sit
            next to published SEP28k-E results
    dev     half of the official dev speakers
    train   the official train speakers plus the other half of the dev speakers

The official split puts only the podcast hosts in train. Three of the eight
podcasts could not be downloaded (dead URLs), which left the official train
set with three speakers in total - too few, since a model can then learn three
voices rather than stuttering. Moving half the dev guests into train raises
that to roughly seventy speakers. No speaker appears in two splits, which is
the property that matters; the guest/host imbalance of the official split is
what is given up.

Usage:
    python src/train_baseline.py
    python src/train_baseline.py --layers 6 7 8      # only these layers
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEP_DIR = ROOT / "corpora" / "sep28k"
FEATURES = SEP_DIR / "features" / "wavlm-base-plus_meanstd.npy"
FEATURE_INDEX = SEP_DIR / "features" / "wavlm-base-plus_index.csv"
EXTENDED = SEP_DIR / "sep28k-extended" / "SEP-28k-Extended_clips.csv"
OUT_DIR = ROOT / "reports"

EVENTS = ["Block", "Prolongation", "SoundRep", "WordRep", "Interjection"]
UNUSABLE = ["PoorAudioQuality", "Music", "NoSpeech", "DifficultToUnderstand"]
MIN_VOTES = 2  # of three annotators


def load_table():
    """Feature rows joined to their labels, speaker and official split."""
    index = pd.read_csv(FEATURE_INDEX, dtype={"EpId": str})
    index["row"] = np.arange(len(index))

    ext = pd.read_csv(EXTENDED, dtype={"EpId": str})
    ext["Show"] = ext["Show"].str.strip()
    ext["EpId"] = ext["EpId"].str.strip()

    table = index.merge(ext, on=["Show", "EpId", "ClipId"], how="left", validate="1:1")
    missing = table["SEP28k-E"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} clips have no SEP28k-E entry")
    return table


def rebalanced_split(table, seed=42):
    """Official test; official dev speakers halved between dev and train."""
    dev_speakers = sorted(table.loc[table["SEP28k-E"] == "dev", "speaker"].unique())
    rng = np.random.default_rng(seed)
    moved = set(rng.permutation(dev_speakers)[:len(dev_speakers) // 2])

    split = table["SEP28k-E"].copy()
    split[(table["SEP28k-E"] == "dev") & (table["speaker"].isin(moved))] = "train"
    return split


def report(name, y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0)
    rows = pd.DataFrame({"precision": precision, "recall": recall, "f1": f1,
                         "support": support}, index=EVENTS).round(3)
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    print(f"\n{name} (macro F1 {macro:.3f})")
    print(rows.to_string())
    return {"macro_f1": macro, "per_class": rows.to_dict(orient="index")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", type=int, nargs="*", default=None,
                    help="WavLM layers to try (default: all 13)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    table = load_table()
    usable = ~(table[UNUSABLE] >= MIN_VOTES).any(axis=1)
    table = table[usable].reset_index(drop=True)

    split = rebalanced_split(table, args.seed)
    y = (table[EVENTS] >= MIN_VOTES).to_numpy().astype(int)

    for name in ["train", "dev", "test"]:
        mask = (split == name).to_numpy()
        print(f"{name}: {mask.sum()} clips, {table.loc[mask, 'speaker'].nunique()} "
              f"speakers, positives {dict(zip(EVENTS, y[mask].sum(axis=0)))}")

    feats = np.load(FEATURES, mmap_mode="r")
    rows = table["row"].to_numpy()
    layers = args.layers if args.layers else range(feats.shape[1])

    masks = {name: (split == name).to_numpy() for name in ["train", "dev", "test"]}
    results, best = {}, (None, -1.0)
    for layer in layers:
        X = np.asarray(feats[rows, layer, :], dtype=np.float32)
        model = make_pipeline(
            StandardScaler(),
            OneVsRestClassifier(
                LogisticRegression(max_iter=2000, class_weight="balanced"),
                n_jobs=-1),
        )
        model.fit(X[masks["train"]], y[masks["train"]])
        dev_f1 = f1_score(y[masks["dev"]], model.predict(X[masks["dev"]]),
                          average="macro", zero_division=0)
        results[layer] = dev_f1
        print(f"layer {layer:2d}: dev macro F1 {dev_f1:.3f}", flush=True)
        if dev_f1 > best[1]:
            best = (layer, dev_f1)

    layer = best[0]
    print(f"\nbest layer on dev: {layer} (macro F1 {best[1]:.3f})")

    X = np.asarray(feats[rows, layer, :], dtype=np.float32)
    model = make_pipeline(
        StandardScaler(),
        OneVsRestClassifier(
            LogisticRegression(max_iter=2000, class_weight="balanced"), n_jobs=-1),
    )
    model.fit(X[masks["train"]], y[masks["train"]])

    summary = {
        "features": str(FEATURES.relative_to(ROOT)),
        "split": "official test, official dev halved into dev and train",
        "seed": args.seed,
        "dev_macro_f1_by_layer": {int(k): float(v) for k, v in results.items()},
        "best_layer": int(layer),
        "clips": {name: int(m.sum()) for name, m in masks.items()},
        "speakers": {name: int(table.loc[m, "speaker"].nunique())
                     for name, m in masks.items()},
    }
    summary["dev"] = report("dev", y[masks["dev"]], model.predict(X[masks["dev"]]))
    summary["test"] = report("test", y[masks["test"]], model.predict(X[masks["test"]]))

    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "baseline_wavlm_sep28k.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
