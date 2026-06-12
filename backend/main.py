import os
import uuid
import pickle
import tempfile
import numpy as np
import wave
try:
    # Prefer the original implementation when available (matches training)
    from python_speech_features import mfcc as ps_mfcc
    def mfcc(signal, samplerate):
        return ps_mfcc(signal, samplerate)
except Exception:
    from .mfcc_np import mfcc

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

# ── App setup ───
app = FastAPI(title="Speech Emotion Recognition API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten this to your Vercel URL after deploy
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model once at startup ────
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    # Support both a plain estimator and a saved dict with keys: model, scaler, encoder
    scaler = None
    label_encoder = None
    if isinstance(model, dict):
        scaler = model.get("scaler")
        label_encoder = model.get("encoder")
        model = model.get("model")

    print(f"Model loaded from {MODEL_PATH}: {type(model)}")
except FileNotFoundError:
    raise RuntimeError(
        f"Model file not found at '{MODEL_PATH}'. "
        "Set the MODEL_PATH env variable or place the model file in the 'model/' folder."
    )

# RAVDESS emotion labels — adjust if your model uses different labels/indices
EMOTION_LABELS = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprised",
}

# ── Feature extraction (mirrors your notebook exactly) ─────────────────────────
def extract_features(audio_path: str) -> np.ndarray:
    # Read WAV using the stdlib `wave` module to avoid requiring SciPy at runtime.
    with wave.open(audio_path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)

    # Map sample width to numpy dtype
    if sampwidth == 1:
        dtype = np.uint8
    elif sampwidth == 2:
        dtype = np.int16
    elif sampwidth == 4:
        dtype = np.int32
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    signal = np.frombuffer(frames, dtype=dtype)

    # Handle multi-channel by converting to mono
    if n_channels > 1:
        signal = signal.reshape(-1, n_channels).mean(axis=1)

    # Normalize to float32 in range [-1.0, 1.0]
    if sampwidth == 1:
        # 8-bit WAVs are unsigned
        signal = (signal.astype(np.float32) - 128.0) / 128.0
    else:
        max_val = float(2 ** (8 * sampwidth - 1))
        signal = signal.astype(np.float32) / max_val

    # Extract MFCCs and return the mean feature vector
    mfcc_features = mfcc(signal, sample_rate)
    feature_vector = np.mean(mfcc_features, axis=0)
    return feature_vector


# ── Response schemas ───────────────────────────────────────────────────────────
class EmotionScore(BaseModel):
    emotion: str
    confidence: float          # 0.0 – 1.0

class PredictionResponse(BaseModel):
    predicted_emotion: str
    confidence: float
    all_scores: List[EmotionScore]


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/predict", response_model=PredictionResponse)
async def predict_emotion(file: UploadFile = File(...)):
    """
    Upload a WAV audio file and get back the predicted emotion
    with a confidence score and full probability distribution.
    """

    # 1. Validate file type
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only .wav files are supported. Convert your audio first."
        )

    # 2. Save upload to a temp file (wavfile.read needs a path)
    suffix = f"_{uuid.uuid4().hex}.wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # 3. Extract features
        features = extract_features(tmp_path)
        features = features.reshape(1, -1)          # shape: (1, 13)

        # 4. Predict
        # Apply scaler if available
        if scaler is not None:
            try:
                features = scaler.transform(features)
            except Exception:
                # fallback: try reshape-based transform
                features = scaler.transform(np.asarray(features))

        raw_pred = model.predict(features)[0]
        # If a label encoder was saved, use it to map back to original labels
        if label_encoder is not None:
            try:
                predicted_label = label_encoder.inverse_transform([raw_pred])[0]
            except Exception:
                # If inverse_transform fails, coerce to string
                predicted_label = str(raw_pred)
            predicted_emotion = predicted_label
            # If the encoder mapped to integer indices matching EMOTION_LABELS,
            # also try to get an emotion name from EMOTION_LABELS
            try:
                idx = int(predicted_label)
                predicted_emotion = EMOTION_LABELS.get(idx, predicted_label)
            except Exception:
                pass
            predicted_index = None
        else:
            predicted_index = int(raw_pred)
            predicted_emotion = EMOTION_LABELS.get(predicted_index, str(predicted_index))

        # 5. Confidence scores
        #    Works for sklearn models that expose predict_proba (SVM with probability=True,
        #    RandomForest, etc.). Falls back to 1.0 for the winner if not available.
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            classes = model.classes_ if hasattr(model, "classes_") else list(range(len(proba)))

            # Map class labels through encoder if present
            readable_classes = []
            for c in classes:
                if label_encoder is not None:
                    try:
                        rc = label_encoder.inverse_transform([c])[0]
                    except Exception:
                        rc = str(c)
                else:
                    rc = EMOTION_LABELS.get(int(c), str(c))
                readable_classes.append(rc)

            all_scores = [
                EmotionScore(emotion=rc, confidence=round(float(p), 4))
                for rc, p in zip(readable_classes, proba)
            ]
            # Determine confidence value
            if label_encoder is not None:
                # find index of predicted class in classes
                try:
                    ci = list(classes).index(raw_pred)
                    confidence = round(float(proba[ci]), 4)
                except Exception:
                    confidence = round(float(max(proba)), 4)
            else:
                confidence = round(float(proba[predicted_index]), 4)
        else:
            # decision_function fallback (e.g. LinearSVC)
            all_scores = [
                EmotionScore(emotion=EMOTION_LABELS.get(i, str(i)), confidence=0.0)
                for i in range(len(EMOTION_LABELS))
            ]
            confidence = 1.0

        return PredictionResponse(
            predicted_emotion=predicted_emotion,
            confidence=confidence,
            all_scores=all_scores,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    finally:
        # 6. Always clean up the temp file
        os.unlink(tmp_path)
