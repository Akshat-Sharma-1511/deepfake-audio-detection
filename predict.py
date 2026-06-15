"""
predict.py — Deepfake Audio Detection Inference Script
Usage:
    # Single audio file
    python predict.py --input path/to/audio.wav

    # Batch CSV (must have an 'audio_path' column)
    python predict.py --input path/to/batch.csv --output results.csv
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import librosa
import joblib
from tqdm import tqdm

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_PATH = "rf_model.pkl"
SR         = 16000
N_MFCC     = 40
DURATION   = 3  # seconds — must match training

# ── Load model ─────────────────────────────────────────────────────────────────
def load_model(model_path: str):
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at '{model_path}'.")
        sys.exit(1)
    print(f"[INFO] Loading model from '{model_path}'...")
    return joblib.load(model_path)

# ── Feature extraction (matches app.py / training exactly) ────────────────────
def extract_features(file_path: str) -> np.ndarray:
    y, _ = librosa.load(file_path, sr=SR, mono=True)

    # Pad or trim to exactly DURATION seconds
    target = SR * DURATION
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]

    mfcc   = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc,   axis=1), np.std(mfcc,   axis=1),
        np.mean(delta,  axis=1), np.std(delta,  axis=1),
        np.mean(delta2, axis=1), np.std(delta2, axis=1)
    ])
    return features.astype(np.float32)

# ── Predict single file ────────────────────────────────────────────────────────
def predict_single(audio_path: str, model) -> dict:
    if not os.path.exists(audio_path):
        return {"audio_path": audio_path, "prediction": "ERROR", "confidence": None, "error": "File not found"}
    try:
        features   = extract_features(audio_path).reshape(1, -1)
        prediction = model.predict(features)[0]
        proba      = model.predict_proba(features)[0]

        # 0 = GENUINE, 1 = DEEPFAKE (matches training labels)
        label = "GENUINE" if prediction == 0 else "DEEPFAKE"
        confidence = proba[0] if prediction == 0 else proba[1]

        return {
            "audio_path":   audio_path,
            "prediction":   label,
            "confidence":   round(float(confidence) * 100, 2),
            "P(genuine)":   round(float(proba[0]) * 100, 2),
            "P(deepfake)":  round(float(proba[1]) * 100, 2),
            "error":        None,
        }
    except Exception as e:
        return {"audio_path": audio_path, "prediction": "ERROR", "confidence": None, "error": str(e)}

# ── Batch predict from CSV ─────────────────────────────────────────────────────
def predict_batch(csv_path: str, model, output_path: str):
    df = pd.read_csv(csv_path)
    if "audio_path" not in df.columns:
        print("[ERROR] CSV must contain an 'audio_path' column.")
        sys.exit(1)

    results = []
    for path in tqdm(df["audio_path"], desc="Processing"):
        results.append(predict_single(path, model))

    results_df = pd.DataFrame(results)
    out_df = pd.concat([df.reset_index(drop=True), results_df.drop(columns=["audio_path"])], axis=1)
    out_df.to_csv(output_path, index=False)
    print(f"\n[INFO] Results saved to '{output_path}'")

    valid = results_df[results_df["prediction"] != "ERROR"]
    if not valid.empty:
        print(f"\n{'='*40}")
        print(f"  Total files       : {len(results_df)}")
        print(f"  Errors            : {(results_df['prediction'] == 'ERROR').sum()}")
        print(f"  Predicted GENUINE : {(valid['prediction'] == 'GENUINE').sum()}")
        print(f"  Predicted DEEPFAKE: {(valid['prediction'] == 'DEEPFAKE').sum()}")
        print(f"{'='*40}\n")

# ── CLI ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Deepfake Audio Detection — Inference Script")
    parser.add_argument("--input",  required=True, help="Path to audio file (.wav/.flac/.mp3) or CSV with 'audio_path' column")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV path (batch mode only)")
    parser.add_argument("--model",  default=MODEL_PATH, help=f"Path to model file (default: {MODEL_PATH})")
    args = parser.parse_args()

    model = load_model(args.model)

    if args.input.endswith(".csv"):
        print(f"[INFO] Batch mode — reading from '{args.input}'")
        predict_batch(args.input, model, args.output)
    else:
        print(f"[INFO] Single file mode — '{args.input}'")
        result = predict_single(args.input, model)
        print(f"\n{'='*40}")
        print(f"  File        : {result['audio_path']}")
        print(f"  Prediction  : {result['prediction']}")
        print(f"  Confidence  : {result['confidence']}%" if result['confidence'] else "  Confidence  : N/A")
        print(f"  P(genuine)  : {result.get('P(genuine)', 'N/A')}%")
        print(f"  P(deepfake) : {result.get('P(deepfake)', 'N/A')}%")
        if result["error"]:
            print(f"  Error       : {result['error']}")
        print(f"{'='*40}\n")

if __name__ == "__main__":
    main()
