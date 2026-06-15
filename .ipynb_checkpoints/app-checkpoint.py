# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import streamlit as st
import librosa
import numpy as np
import joblib
import tempfile
import os
import matplotlib.pyplot as plt
import librosa.display

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Deepfake Audio Detector",
    page_icon="🎙️",
    layout="centered"
)

# ── Load model ───────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("rf_model.pkl")

rf = load_model()

# ── Feature extraction (same as training) ────────────────
def extract_mfcc_features(file_path, sr=16000, n_mfcc=40, duration=3):
    y, _ = librosa.load(file_path, sr=sr, mono=True)

    target = sr * duration
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]

    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc,   axis=1), np.std(mfcc,   axis=1),
        np.mean(delta,  axis=1), np.std(delta,  axis=1),
        np.mean(delta2, axis=1), np.std(delta2, axis=1)
    ])
    return features.astype(np.float32)

def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(8, 2))
    librosa.display.waveshow(y, sr=sr, ax=ax, color="#4A90D9")
    ax.set_title("Waveform", fontsize=12)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    plt.tight_layout()
    return fig

def plot_melspec(y, sr):
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(mel_db, sr=sr,
                                   x_axis='time', y_axis='mel', ax=ax)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    ax.set_title("Mel-Spectrogram", fontsize=12)
    plt.tight_layout()
    return fig

# ── UI ───────────────────────────────────────────────────
st.title("🎙️ Deepfake Audio Detector")
st.caption("Upload a speech audio file to detect whether it is genuine human speech or AI-generated.")

st.divider()

uploaded = st.file_uploader(
    "Drop an audio file here",
    type=["wav", "mp3", "flac", "ogg"]
)

if uploaded is not None:
    st.audio(uploaded, format="audio/wav")

    with st.spinner("Analysing audio..."):
        # Save to temp file so librosa can read it
        suffix = os.path.splitext(uploaded.name)[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        try:
            # Load audio for plots
            y, sr = librosa.load(tmp_path, sr=16000, mono=True)

            # Extract features and predict
            features   = extract_mfcc_features(tmp_path)
            prediction = rf.predict([features])[0]
            proba      = rf.predict_proba([features])[0]

            confidence_real = proba[0] * 100
            confidence_fake = proba[1] * 100

        finally:
            os.unlink(tmp_path)

    st.divider()

    # ── Result ───────────────────────────────────────────
    if prediction == 0:
        st.success("✅ GENUINE — This appears to be real human speech")
        conf = confidence_real
    else:
        st.error("🚨 DEEPFAKE — This appears to be AI-generated speech")
        conf = confidence_fake

    # Confidence bar
    st.markdown(f"**Confidence: {conf:.1f}%**")
    st.progress(int(conf))

    # Breakdown
    col1, col2 = st.columns(2)
    col1.metric("Real probability",   f"{confidence_real:.1f}%")
    col2.metric("Deepfake probability", f"{confidence_fake:.1f}%")

    st.divider()

    # ── Visualisations ───────────────────────────────────
    st.subheader("Audio Analysis")
    st.pyplot(plot_waveform(y, sr))
    st.pyplot(plot_melspec(y, sr))

else:
    st.info("👆 Upload a .wav, .mp3, .flac or .ogg file to get started")

    st.divider()
    st.subheader("About this model")
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy",  "99.39%")
    col2.metric("Macro F1",  "0.9883")
    col3.metric("EER",       "0.66%")

    st.caption(
        "Model: Random Forest (300 trees) trained on MFCC + delta + "
        "delta-delta features extracted from the Fake-or-Real dataset."
    )

# %%
