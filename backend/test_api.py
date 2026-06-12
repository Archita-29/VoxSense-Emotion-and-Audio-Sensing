"""
Run this after starting the server to confirm everything works.
Usage:
    python test_api.py path/to/any_ravdess_sample.wav
"""
import sys
import requests

URL = "http://localhost:8000/predict"

def test(wav_path: str):
    print(f"\n Sending: {wav_path}")
    with open(wav_path, "rb") as f:
        resp = requests.post(URL, files={"file": (wav_path, f, "audio/wav")})

    if resp.status_code != 200:
        print(f" Error {resp.status_code}: {resp.text}")
        return

    data = resp.json()
    print(f"\n Predicted emotion : {data['predicted_emotion'].upper()}")
    print(f"   Confidence        : {data['confidence']*100:.1f}%\n")
    print("   All scores:")
    for s in sorted(data["all_scores"], key=lambda x: -x["confidence"]):
        bar = "█" * int(s["confidence"] * 20)
        print(f"   {s['emotion']:12s} {bar:<20} {s['confidence']*100:.1f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_api.py <path_to_wav>")
        sys.exit(1)
    test(sys.argv[1])
