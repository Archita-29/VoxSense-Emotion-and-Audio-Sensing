# Speech Emotion Recognition — Backend API

FastAPI backend that serves a trained sklearn model (.pkl) for classifying emotions from WAV audio files.

## Quick start

```bash
# 1. Place your trained model in this folder
cp /path/to/your/model.pkl .

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server
uvicorn main:app --reload
```

Server starts at **http://localhost:8000**
Interactive docs at **http://localhost:8000/docs**

## API

### `POST /predict`
Upload a `.wav` file and get back the predicted emotion.

**Request** — `multipart/form-data`
| Field | Type | Description |
|-------|------|-------------|
| file  | .wav | Audio file to classify |

**Response**
```json
{
  "predicted_emotion": "happy",
  "confidence": 0.87,
  "all_scores": [
    { "emotion": "happy",    "confidence": 0.87 },
    { "emotion": "neutral",  "confidence": 0.06 },
    { "emotion": "sad",      "confidence": 0.04 },
    ...
  ]
}
```

## Important: SVM probability scores

If your SVM was trained **without** `probability=True`, re-train it like this:

```python
from sklearn.svm import SVC
model = SVC(kernel='rbf', probability=True)   # ← add this
model.fit(X_train, y_train)

import pickle
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
```

Without `probability=True`, the API still returns the predicted emotion correctly — it just won't have confidence scores for all classes.

## Deploy to Render

1. Push this folder to a GitHub repo (include `model.pkl`)
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your repo — Render auto-detects `render.yaml`
4. Done. Your API is live.

## Emotions

| Index | Label     |
|-------|-----------|
| 0     | neutral   |
| 1     | calm      |
| 2     | happy     |
| 3     | sad       |
| 4     | angry     |
| 5     | fearful   |
| 6     | disgust   |
| 7     | surprised |

Adjust `EMOTION_LABELS` in `main.py` if your model uses different label indices.
