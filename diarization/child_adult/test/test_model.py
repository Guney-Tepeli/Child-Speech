import os
from pathlib import Path

import librosa
import torch
import numpy as np
import joblib
import pandas as pd

from transformers import AutoFeatureExtractor, AutoModel

# Paths are resolved relative to this file so the project can be moved.
HERE = Path(__file__).resolve().parent
ENCODING_DIR = HERE.parent

MODEL_NAME = "microsoft/wavlm-base-plus"
MODEL_PATH = str(ENCODING_DIR / "child_adult_classifier.pkl")

# Inference audio has to go through the same preprocessing as the training
# audio, so this points at the prepped copies written by build_dataset.py.
# Fall back to the raw diarization output if they have not been built yet.
TEST_AUDIO_DIR = str(HERE / "segments_prepped")
if not os.path.isdir(TEST_AUDIO_DIR):
    TEST_AUDIO_DIR = str(HERE / "segments")

labels_reverse = {
    0: "child",
    1: "adult"
}

if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        f"Classifier not found: {MODEL_PATH}\n"
        "Train it first: python3 build_dataset.py && python3 ../interpreting.py"
    )

print("Classifier yükleniyor...")
classifier = joblib.load(MODEL_PATH)

print("WavLM yükleniyor...")
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
wavlm = AutoModel.from_pretrained(MODEL_NAME)
wavlm.eval()


def extract_embedding(audio_path):
    wav, sr = librosa.load(audio_path, sr=16000, mono=True)

    inputs = feature_extractor(
        wav,
        sampling_rate=16000,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = wavlm(**inputs)

    embedding = outputs.last_hidden_state

    # [1, zaman, 768] -> [768]
    embedding_mean = embedding.mean(dim=1).squeeze().numpy()

    return embedding_mean


results = []

for file_name in os.listdir(TEST_AUDIO_DIR):
    if file_name.endswith((".wav", ".flac", ".mp3", ".m4a")):
        audio_path = os.path.join(TEST_AUDIO_DIR, file_name)

        print(f"Test ediliyor: {audio_path}")

        emb = extract_embedding(audio_path)

        # Model 2D input ister: [1, 768]
        X = emb.reshape(1, -1)

        prediction_id = classifier.predict(X)[0]
        prediction_label = labels_reverse[prediction_id]

        probabilities = classifier.predict_proba(X)[0]
        confidence = np.max(probabilities)

        results.append({
            "file": file_name,
            "prediction": prediction_label,
            "confidence": confidence,
            "child_probability": probabilities[0],
            "adult_probability": probabilities[1]
        })


df = pd.DataFrame(results)

print("\nSONUÇLAR:")
print(df)

output_csv = HERE / "test_results.csv"
df.to_csv(output_csv, index=False)
print(f"\nSonuçlar kaydedildi: {output_csv}")