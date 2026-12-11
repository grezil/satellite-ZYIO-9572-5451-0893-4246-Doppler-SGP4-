import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

wav_path = "corrected_apt.wav" if os.path.exists("corrected_apt.wav") else "satnogs_15399396.wav"
fs, raw = wavfile.read(wav_path)
sig = raw.astype(np.float32)
if sig.ndim > 1:
    sig = sig.mean(axis=1)

# Loc thong dai quanh song mang phu APT 2.4 kHz
sos_bp = signal.butter(4, [800, 4000], btype="bandpass", fs=fs, output="sos")
filtered = signal.sosfiltfilt(sos_bp, sig)

# Tach duong bao bien do AM bang bien doi Hilbert
env = np.abs(signal.hilbert(filtered))
sos_lp = signal.butter(4, 2080, btype="lowpass", fs=fs, output="sos")
env = signal.sosfiltfilt(sos_lp, env)

# Tao mau xung dong bo Sync A (7 chu ky 1040 Hz) de can hang anh
samples_per_line = int(fs / 2)
half_bit = fs / 2080.0
sync_len = int(round(14 * half_bit))
sync_pulse = np.array([1.0 if int(i / half_bit) % 2 == 0 else -1.0 for i in range(sync_len)])

first_line = env[:samples_per_line] - np.mean(env[:samples_per_line])
corr = signal.correlate(first_line, sync_pulse, mode="valid")
offset = int(np.argmax(corr))

aligned = env[offset:]
num_lines = len(aligned) // samples_per_line
px_width = 2080

img = np.zeros((num_lines, px_width), dtype=np.float32)
x_old = np.linspace(0, 1, samples_per_line)
x_new = np.linspace(0, 1, px_width)

for idx in range(num_lines):
    chunk = aligned[idx * samples_per_line : (idx + 1) * samples_per_line]
    img[idx] = np.interp(x_new, x_old, chunk)

lo, hi = np.percentile(img, (2, 98))
img_norm = np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)

plt.figure(figsize=(10, 6))
plt.imshow(img_norm, cmap="gray", aspect="auto")
plt.title(f"Decoded APT Weather Image ({num_lines} x {px_width} px)")
plt.xlabel("Pixels per Scanline")
plt.ylabel("Scanline Index")
plt.tight_layout()
plt.savefig("decoded_weather_image.png", dpi=300)
plt.close()
print(f"Saved decoded_weather_image.png ({num_lines} lines x {px_width} px)")
