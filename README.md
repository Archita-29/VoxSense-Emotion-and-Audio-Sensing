# Emotion Audio Classifier

Small demo: record voice in the frontend, backend extracts MFCCs and predicts emotion with an SVM model.

## Model placement
- Place your trained model binary at `model/model.pkl` by default.
- You can override the path with the `MODEL_PATH` environment variable (absolute or relative).
- Large or private models should not be committed — `.gitignore` already ignores `/model/*.pkl`.

## Environment variables
Create a `.env` at the repo root (example provided) or set env vars in your deployment:

- `MODEL_PATH` — path to model binary (default: `model/model.pkl`)
- `VITE_API_URL` — frontend API base URL used at build/runtime (default: `http://localhost:8000`)

## Run backend locally
1. Create a virtualenv and install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
```

2. Ensure the model is present (or set `MODEL_PATH`).
3. Start the server:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

4. Test with a WAV file:

```bash
python backend/test_api.py path/to/sample.wav
```

## Frontend (dev)

1. Install dependencies and run dev server:

```bash
cd frontend
npm install
npm run dev
```

2. For local dev, create `frontend/.env` or set `VITE_API_URL` in the repo root `.env` to point to your running backend (e.g. `http://localhost:8000`).

## Deployment notes
- Frontend: `frontend/vercel.json` is configured for Vercel (framework: vite). Set `VITE_API_URL` in the Vercel dashboard to your backend URL.
- Backend: deploy on Render, Railway, Heroku, or as a container. Make sure the deployed instance has access to the model file (either baked into the image, mounted volume, or downloaded at startup from artifact storage like S3).
- Recommended flow for production models: upload binary to S3 (or artifact store) and fetch during startup with a small script, or use CI to include the model in the deployment artifact.

## Helpful commands

- Create model folder:

```bash
mkdir -p model
# copy or save your model as model/model.pkl
```

- Run backend with a custom model path:

```bash
MODEL_PATH=/absolute/path/to/model.pkl uvicorn backend.main:app --reload
```

## Notes
- The backend expects 16-bit WAV files; the frontend converts recordings to WAV before uploading.
- If your model class labels differ, update `EMOTION_LABELS` in `backend/main.py`.
