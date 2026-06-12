import { useState, useRef, useEffect } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const EMOTION_META = {
  neutral:   { emoji: "😐", color: "#94a3b8", bg: "#1e293b" },
  calm:      { emoji: "😌", color: "#67e8f9", bg: "#0e4450" },
  happy:     { emoji: "😄", color: "#fde047", bg: "#422006" },
  sad:       { emoji: "😢", color: "#818cf8", bg: "#1e1b4b" },
  angry:     { emoji: "😠", color: "#f87171", bg: "#450a0a" },
  fearful:   { emoji: "😨", color: "#c084fc", bg: "#3b0764" },
  disgust:   { emoji: "🤢", color: "#86efac", bg: "#052e16" },
  surprised: { emoji: "😲", color: "#fb923c", bg: "#431407" },
};

// ── Waveform visualiser ────────────────────────────────────────────────────────
function Waveform({ analyser, isRecording }) {
  const canvasRef = useRef(null);
  const rafRef    = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx    = canvas.getContext("2d");

    const draw = () => {
      rafRef.current = requestAnimationFrame(draw);
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);

      if (!analyser || !isRecording) {
        // idle flat line
        ctx.beginPath();
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1.5;
        ctx.moveTo(0, H / 2);
        ctx.lineTo(W, H / 2);
        ctx.stroke();
        return;
      }

      const buf = new Uint8Array(analyser.frequencyBinCount);
      analyser.getByteTimeDomainData(buf);

      ctx.beginPath();
      ctx.strokeStyle = "#67e8f9";
      ctx.lineWidth = 2;
      ctx.shadowColor = "#67e8f9";
      ctx.shadowBlur = 6;

      const sliceW = W / buf.length;
      let x = 0;
      buf.forEach((v, i) => {
        const y = (v / 128) * (H / 2);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        x += sliceW;
      });
      ctx.stroke();
    };

    draw();
    return () => cancelAnimationFrame(rafRef.current);
  }, [analyser, isRecording]);

  return (
    <canvas
      ref={canvasRef}
      width={600}
      height={80}
      style={{ width: "100%", height: "80px" }}
    />
  );
}

// ── Emotion bar ────────────────────────────────────────────────────────────────
function EmotionBar({ emotion, confidence, isTop }) {
  const meta  = EMOTION_META[emotion] || { emoji: "❓", color: "#94a3b8" };
  const pct   = Math.round(confidence * 100);

  return (
    <div style={{ marginBottom: "10px" }}>
      <div style={{
        display: "flex", justifyContent: "space-between",
        marginBottom: "4px", fontSize: "13px",
      }}>
        <span style={{ color: isTop ? meta.color : "#94a3b8", fontWeight: isTop ? 700 : 400 }}>
          {meta.emoji} {emotion}
        </span>
        <span style={{ color: isTop ? meta.color : "#475569", fontWeight: isTop ? 700 : 400 }}>
          {pct}%
        </span>
      </div>
      <div style={{
        height: "6px", borderRadius: "3px",
        background: "#1e293b", overflow: "hidden",
      }}>
        <div style={{
          height: "100%", borderRadius: "3px",
          width: `${pct}%`,
          background: isTop ? meta.color : "#334155",
          boxShadow: isTop ? `0 0 8px ${meta.color}80` : "none",
          transition: "width 0.6s cubic-bezier(0.16,1,0.3,1)",
        }} />
      </div>
    </div>
  );
}

// ── Main app ───────────────────────────────────────────────────────────────────
export default function App() {
  const [phase, setPhase]       = useState("idle");   // idle | recording | processing | result | error
  const [result, setResult]     = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [seconds, setSeconds]   = useState(0);

  const mediaRecorderRef = useRef(null);
  const chunksRef        = useRef([]);
  const analyserRef      = useRef(null);
  const streamRef        = useRef(null);
  const timerRef         = useRef(null);

  const MAX_SECONDS = 10;

  // ── Start recording ──────────────────────────────────────────────────────────
  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      // Wire up analyser for waveform
      const ctx      = new AudioContext();
      const source   = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);
      analyserRef.current = analyser;

      chunksRef.current = [];
      const mr = new MediaRecorder(stream);
      mr.ondataavailable = e => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      mr.onstop = handleRecordingStop;
      mr.start(100);
      mediaRecorderRef.current = mr;

      setSeconds(0);
      setPhase("recording");
      timerRef.current = setInterval(() => {
        setSeconds(s => {
          if (s + 1 >= MAX_SECONDS) { stopRecording(); return MAX_SECONDS; }
          return s + 1;
        });
      }, 1000);
    } catch {
      setErrorMsg("Microphone access denied. Please allow microphone permissions and try again.");
      setPhase("error");
    }
  };

  // ── Stop recording ───────────────────────────────────────────────────────────
  const stopRecording = () => {
    clearInterval(timerRef.current);
    mediaRecorderRef.current?.stop();
    streamRef.current?.getTracks().forEach(t => t.stop());
    setPhase("processing");
  };

  // ── Send to API ──────────────────────────────────────────────────────────────
  const handleRecordingStop = async () => {
    const blob    = new Blob(chunksRef.current, { type: "audio/webm" });
    const wavBlob = await convertToWav(blob);

    const formData = new FormData();
    formData.append("file", wavBlob, "recording.wav");

    try {
      const res  = await fetch(`${API_URL}/predict`, { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || `Server error ${res.status}`);
      }
      const data = await res.json();
      // Sort all_scores descending
      data.all_scores.sort((a, b) => b.confidence - a.confidence);
      setResult(data);
      setPhase("result");
    } catch (e) {
      setErrorMsg(e.message);
      setPhase("error");
    }
  };

  const reset = () => { setPhase("idle"); setResult(null); setSeconds(0); };

  // ── Minimal WebM → WAV converter (PCM 16-bit mono) ─────────────────────────
  const convertToWav = async (blob) => {
    const arrayBuf  = await blob.arrayBuffer();
    const audioBuf  = await new AudioContext().decodeAudioData(arrayBuf);
    const numFrames = audioBuf.length;
    const sr        = audioBuf.sampleRate;
    const pcm       = audioBuf.getChannelData(0);

    const wavBuf = new ArrayBuffer(44 + numFrames * 2);
    const view   = new DataView(wavBuf);
    const write  = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };

    write(0, "RIFF");
    view.setUint32(4,  36 + numFrames * 2, true);
    write(8, "WAVE"); write(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1,  true);   // PCM
    view.setUint16(22, 1,  true);   // mono
    view.setUint32(24, sr, true);
    view.setUint32(28, sr * 2, true);
    view.setUint16(32, 2,  true);
    view.setUint16(34, 16, true);
    write(36, "data");
    view.setUint32(40, numFrames * 2, true);

    let offset = 44;
    for (let i = 0; i < numFrames; i++) {
      const s = Math.max(-1, Math.min(1, pcm[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
      offset += 2;
    }
    return new Blob([wavBuf], { type: "audio/wav" });
  };

  // ── Derived display values ───────────────────────────────────────────────────
  const topEmotion = result?.predicted_emotion;
  const topMeta    = topEmotion ? (EMOTION_META[topEmotion] || EMOTION_META.neutral) : null;

  return (
    <div style={{
      minHeight: "100vh",
      background: phase === "result" && topMeta
        ? `radial-gradient(ellipse at 50% 0%, ${topMeta.bg} 0%, #020617 60%)`
        : "radial-gradient(ellipse at 50% 0%, #0f172a 0%, #020617 60%)",
      display: "flex", flexDirection: "column", alignItems: "center",
      justifyContent: "center", padding: "24px",
      fontFamily: "'Inter', system-ui, sans-serif",
      transition: "background 0.8s ease",
      color: "#f1f5f9",
    }}>

      {/* Header */}
      <div style={{ textAlign: "center", marginBottom: "40px" }}>
        <div style={{ fontSize: "11px", letterSpacing: "0.18em", color: "#475569", textTransform: "uppercase", marginBottom: "10px" }}>
          Speech Emotion Recognition
        </div>
        <h1 style={{ fontSize: "clamp(24px, 4vw, 36px)", fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>
          How does your voice feel?
        </h1>
      </div>

      {/* Card */}
      <div style={{
        width: "100%", maxWidth: "560px",
        background: "#0f172a",
        border: "1px solid #1e293b",
        borderRadius: "16px",
        padding: "28px",
        boxShadow: "0 25px 50px -12px rgba(0,0,0,0.6)",
      }}>

        {/* ── IDLE ── */}
        {phase === "idle" && (
          <div style={{ textAlign: "center" }}>
            <Waveform analyser={null} isRecording={false} />
            <p style={{ color: "#475569", fontSize: "14px", margin: "20px 0 28px" }}>
              Record a short voice clip and the model will detect the emotion in your speech.
            </p>
            <button onClick={startRecording} style={btnStyle("#67e8f9", "#020617")}>
              🎙 Start recording
            </button>
          </div>
        )}

        {/* ── RECORDING ── */}
        {phase === "recording" && (
          <div style={{ textAlign: "center" }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: "8px", marginBottom: "16px" }}>
              <span style={{ width: 10, height: 10, borderRadius: "50%", background: "#f87171", display: "inline-block", animation: "pulse 1s infinite" }} />
              <span style={{ fontSize: "13px", color: "#94a3b8" }}>Recording — {seconds}s / {MAX_SECONDS}s</span>
            </div>
            <Waveform analyser={analyserRef.current} isRecording={true} />
            <p style={{ color: "#475569", fontSize: "13px", margin: "16px 0 24px" }}>
              Speak clearly — express an emotion naturally
            </p>
            <button onClick={stopRecording} style={btnStyle("#f87171", "#fff")}>
              ⏹ Stop &amp; analyse
            </button>
          </div>
        )}

        {/* ── PROCESSING ── */}
        {phase === "processing" && (
          <div style={{ textAlign: "center", padding: "32px 0" }}>
            <div style={{ fontSize: "40px", marginBottom: "16px", animation: "spin 1.2s linear infinite", display: "inline-block" }}>⚙️</div>
            <p style={{ color: "#94a3b8", fontSize: "14px" }}>Extracting MFCC features and classifying…</p>
          </div>
        )}

        {/* ── RESULT ── */}
        {phase === "result" && result && topMeta && (
          <div>
            {/* Big emotion display */}
            <div style={{ textAlign: "center", marginBottom: "28px" }}>
              <div style={{ fontSize: "64px", lineHeight: 1, marginBottom: "8px" }}>{topMeta.emoji}</div>
              <div style={{
                fontSize: "clamp(28px, 5vw, 40px)", fontWeight: 800,
                color: topMeta.color, letterSpacing: "-0.02em",
                textShadow: `0 0 40px ${topMeta.color}60`,
              }}>
                {topEmotion}
              </div>
              <div style={{ fontSize: "14px", color: "#64748b", marginTop: "4px" }}>
                {Math.round(result.confidence * 100)}% confidence
              </div>
            </div>

            {/* Divider */}
            <div style={{ borderTop: "1px solid #1e293b", marginBottom: "20px" }} />

            {/* All scores */}
            <div style={{ marginBottom: "8px", fontSize: "11px", color: "#475569", letterSpacing: "0.1em", textTransform: "uppercase" }}>
              All emotions
            </div>
            {result.all_scores.map(s => (
              <EmotionBar
                key={s.emotion}
                emotion={s.emotion}
                confidence={s.confidence}
                isTop={s.emotion === topEmotion}
              />
            ))}

            <button onClick={reset} style={{ ...btnStyle("#1e293b", "#94a3b8"), marginTop: "20px", border: "1px solid #334155" }}>
              🎙 Record again
            </button>
          </div>
        )}

        {/* ── ERROR ── */}
        {phase === "error" && (
          <div style={{ textAlign: "center", padding: "20px 0" }}>
            <div style={{ fontSize: "36px", marginBottom: "12px" }}>⚠️</div>
            <p style={{ color: "#f87171", fontSize: "14px", marginBottom: "20px" }}>{errorMsg}</p>
            <button onClick={reset} style={btnStyle("#1e293b", "#94a3b8")}>Try again</button>
          </div>
        )}
      </div>

      {/* Footer */}
      <div style={{ marginTop: "24px", fontSize: "12px", color: "#1e293b" }}>
        SVM · MFCC · RAVDESS · FastAPI · React
      </div>

      <style>{`
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
        @keyframes spin  { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        button:hover { opacity: 0.85; transform: translateY(-1px); }
        button:active { transform: translateY(0); }
        button { transition: all 0.15s ease; cursor: pointer; }
      `}</style>
    </div>
  );
}

const btnStyle = (bg, color) => ({
  width: "100%", padding: "12px 20px", borderRadius: "10px",
  border: "none", background: bg, color, fontSize: "14px",
  fontWeight: 600, cursor: "pointer",
});
