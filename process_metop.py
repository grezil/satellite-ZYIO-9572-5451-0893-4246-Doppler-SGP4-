from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from sgp4.api import Satrec, jday

FC = 137.1e6
C = 299792458.0
RE = 6378137.0

ST_LAT, ST_LON, ST_ALT = 42.099966, 23.3241, 410.0
TLE1 = "1 33591U 09005A   26312.29318542  .00000136  00000-0  82226-4 0  9998"
TLE2 = "2 33591  99.1925   9.6486 0014215 126.9326 233.1991 14.12501425916305"

fs, raw = wavfile.read("satnogs_15399396.wav")
sig = raw.astype(np.float32)
if sig.ndim > 1:
    sig = sig.mean(axis=1)
sig /= np.max(np.abs(sig)) + 1e-8
dur = len(sig) / fs

def station_ecef(lat_deg, lon_deg, alt_m):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([
        (RE + alt_m) * np.cos(lat) * np.cos(lon),
        (RE + alt_m) * np.cos(lat) * np.sin(lon),
        (RE + alt_m) * np.sin(lat),
    ])

def sat_state_ecef(sat, dt):
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
    _, r_teme, v_teme = sat.sgp4(jd, fr)
    gmst_deg = (280.46061837 + 360.98564736629 * ((jd + fr) - 2451545.0)) % 360.0
    theta = np.radians(gmst_deg)
    ct, st = np.cos(theta), np.sin(theta)
    rot = np.array([[ct, st, 0.0], [-st, ct, 0.0], [0.0, 0.0, 1.0]])
    r_ecef = rot @ (np.array(r_teme) * 1000.0)
    v_ecef = rot @ (np.array(v_teme) * 1000.0)
    return r_ecef, v_ecef

sat = Satrec.twoline2rv(TLE1, TLE2)
r_st = station_ecef(ST_LAT, ST_LON, ST_ALT)

epoch_dt = datetime(2026, 11, 8, 7, 2, 11)
scan_offsets = np.arange(-2700, 2700, 10)
dists = [np.linalg.norm(sat_state_ecef(sat, epoch_dt + timedelta(seconds=float(s)))[0] - r_st) for s in scan_offsets]
t_tca = epoch_dt + timedelta(seconds=float(scan_offsets[int(np.argmin(dists))]))
t_start = t_tca - timedelta(seconds=dur / 2.0)

t_grid = np.linspace(0, dur, 200)
doppler_grid = []
for dt_sec in t_grid:
    r_sat, v_sat = sat_state_ecef(sat, t_start + timedelta(seconds=float(dt_sec)))
    rho = r_sat - r_st
    range_rate = np.dot(rho, v_sat) / np.linalg.norm(rho)
    doppler_grid.append(-(FC / C) * range_rate)

t_vec = np.linspace(0, dur, len(sig))
f_doppler = np.interp(t_vec, t_grid, doppler_grid)
print(f"Pass duration: {dur:.2f} s | Doppler swing: {np.max(f_doppler):.1f} Hz to {np.min(f_doppler):.1f} Hz")

analytic = signal.hilbert(sig)
phase = 2.0 * np.pi * np.cumsum(f_doppler) / fs
sig_shifted = np.real(analytic * np.exp(1j * phase))
sig_corrected = np.real(signal.hilbert(sig_shifted) * np.exp(-1j * phase))

wavfile.write("corrected_apt.wav", fs, np.int16(sig_corrected / (np.max(np.abs(sig_corrected)) + 1e-8) * 32767))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.specgram(sig_shifted, NFFT=1024, Fs=fs, noverlap=512, cmap="viridis")
ax1.set_ylim(0, 8000)
ax1.set_ylabel("Frequency (Hz)")
ax1.set_title("Spectrogram Before Doppler Correction")
ax1.grid(True, alpha=0.3)

ax2.specgram(sig_corrected, NFFT=1024, Fs=fs, noverlap=512, cmap="viridis")
ax2.set_ylim(0, 8000)
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Frequency (Hz)")
ax2.set_title("Spectrogram After Doppler Correction")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("doppler_correction_result.png", dpi=300)
plt.close()
print("Saved doppler_correction_result.png and corrected_apt.wav")
