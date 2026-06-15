# 🎙️ Deepfake Audio Detection

A machine learning system that classifies speech recordings as **Genuine (Human)** or **Deepfake (AI-Generated)** using MFCC-based feature extraction and a Random Forest classifier.

---

## 📊 Results

| Metric | Required | Achieved |
|---|---|---|
| Overall Accuracy | ≥ 80% | **99.39%** ✅ |
| Equal Error Rate (EER) | ≤ 12% | **0.66%** ✅ |
| Macro F1 Score | ≥ 0.80 | **0.9883** ✅ |
| Per-Class Accuracy | ≥ 75% (both) | **≥ 99%** ✅ |

---

## 🗂️ Project Structure

```
deepfake-audio-detection/
├── app.py                  # Streamlit web application
├── predict.py              # CLI inference script
├── notebook.ipynb          # Full reproducible pipeline
├── rf_model.pkl            # Trained Random Forest model
├── requirements.txt        # Pinned dependencies
└── README.md
```

---

## 🔧 Methodology

### 1. Dataset
- **Dataset:** [The Fake-or-Real Dataset](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset)
- **Split used:** `for-original` (WAV files only) to avoid MP3 compression artifact bias
- **Classes:** `real` (genuine human speech) and `fake` (AI-generated speech)

### 2. Preprocessing & Feature Extraction

Each audio file is resampled to **16 kHz mono** and transformed into a fixed-length feature vector:

| Component | Description | Coefficients |
|---|---|---|
| MFCC | Mel-Frequency Cepstral Coefficients | 40 |
| Delta MFCC | First-order temporal derivatives | 40 |
| Delta-Delta MFCC | Second-order temporal derivatives | 40 |

For each of the 120 coefficient channels, **mean** and **standard deviation** are computed across the time axis, producing a final **240-dimensional feature vector** per sample.

### 3. Model Architecture

**Random Forest Classifier**
- Estimators: 300 trees
- Class weight: `balanced` (handles class imbalance automatically)
- Features: 240-dimensional MFCC feature vector
- Serialized with `joblib` → `rf_model.pkl`

### 4. Why Random Forest over CNN?

An initial CNN approach was explored but abandoned due to:
- Dataset normalization instability across splits
- MP3 artifact bias leaking into CNN spectrogram features
- Random Forest on hand-crafted MFCC features proved more robust and interpretable on the `for-original` (WAV) split

---

## 🚀 Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/deepfake-audio-detection.git
cd deepfake-audio-detection

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🖥️ Usage

### Streamlit Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Upload a `.wav`, `.flac`, or `.mp3` file to get a real/fake prediction with confidence scores and audio visualisations.

### CLI — Single File
```bash
python predict.py --input path/to/audio.wav
```

### CLI — Batch CSV
```bash
# CSV must have an 'audio_path' column
python predict.py --input samples.csv --output results.csv
```

---

## 📈 Pipeline Overview

```
Raw Audio (.wav)
      │
      ▼
librosa.load() → 16 kHz mono
      │
      ▼
MFCC (40) + Δ (40) + ΔΔ (40)  →  shape: (120, T)
      │
      ▼
Mean + Std over time axis  →  240-dim feature vector
      │
      ▼
Random Forest (300 trees, balanced)
      │
      ▼
Prediction: REAL / FAKE + Confidence Score
```

---

## 📦 Dependencies

See `requirements.txt`. Key libraries:
- `librosa` — audio loading and feature extraction
- `scikit-learn` — Random Forest classifier
- `streamlit` — web application
- `joblib` — model serialization
- `numpy`, `matplotlib`, `seaborn` — data processing and visualization

---

## 🌐 Live Demo

> Hosted on Streamlit Community Cloud:  
> **[your-app-url.streamlit.app](#)** ← replace after deployment

---

## 📄 License

MIT License — see `LICENSE` for details.
