# Speech Emotion Recognition — Frontend

React + Vite frontend that records audio from the browser microphone,
sends it to the FastAPI backend, and displays the predicted emotion.

## Quick start

```bash
npm install
npm run dev
```

Open **http://localhost:5173**

Make sure your FastAPI backend is running on **http://localhost:8000** first.

## How it works

1. User clicks **Start recording** → browser asks for mic permission
2. MediaRecorder captures raw audio chunks
3. On stop, audio is converted from WebM → WAV (PCM 16-bit mono) in-browser
4. WAV blob is POSTed to `POST /predict`
5. Response is displayed with a big emotion card + confidence bar chart

## Deploy to Vercel

1. Push this folder to GitHub
2. Go to [vercel.com](https://vercel.com) → New Project → Import repo
3. Add environment variable:
   ```
   VITE_API_URL = https://your-ser-api.onrender.com
   ```
4. Deploy — done. Live URL in ~1 minute.

## Customising emotions / colours

Edit `EMOTION_META` in `src/App.jsx` to change emoji, bar colours,
or background tints per emotion.

## Project structure

```
ser-frontend/
├── index.html
├── vite.config.js
├── package.json
├── vercel.json
└── src/
    ├── main.jsx      ← React entry point
    └── App.jsx       ← entire app (single file for simplicity)
```
