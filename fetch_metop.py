import os
import requests
import soundfile as sf

OBS_ID = "15399396"
API_URL = f"https://network.satnogs.org/api/observations/{OBS_ID}/?format=json"

TLE1_FALLBACK = "1 33591U 09005A   26312.29318542  .00000136  00000-0  82226-4 0  9998"
TLE2_FALLBACK = "2 33591  99.1925   9.6486 0014215 126.9326 233.1991 14.12501425916305"

def fetch_observation():
    try:
        r = requests.get(API_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}

data = fetch_observation()
tle1 = data.get("tle1") or TLE1_FALLBACK
tle2 = data.get("tle2") or TLE2_FALLBACK
lat = data.get("station_lat", 42.099966)
lon = data.get("station_lon", 23.3241)
alt = data.get("station_alt", 410.0)

print(f"Observation #{OBS_ID} | Station: ({lat:.4f}, {lon:.4f}, {alt}m)")
print(f"TLE1: {tle1}")
print(f"TLE2: {tle2}")

wav_path = f"satnogs_{OBS_ID}.wav"
if os.path.exists(wav_path):
    sig, fs = sf.read(wav_path)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    print(f"Loaded {wav_path}: fs={fs} Hz, samples={len(sig)}, duration={len(sig)/fs:.2f} s")
else:
    print(f"Missing {wav_path}")
