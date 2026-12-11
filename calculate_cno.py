import os
import numpy as np
from scipy.io import wavfile

wav_path = "corrected_apt.wav" if os.path.exists("corrected_apt.wav") else "satnogs_15399396.wav"
fs, raw = wavfile.read(wav_path)
data = raw.astype(np.float32)
if data.ndim > 1:
    data = data.mean(axis=1)

psd = np.abs(np.fft.rfft(data)) ** 2
freqs = np.fft.rfftfreq(len(data), 1.0 / fs)

sig_band = (freqs >= 1400) & (freqs <= 3400)
noise_band = (freqs > 4500) & (freqs <= 10000)

p_sig = np.sum(psd[sig_band])
p_noise = np.median(psd[noise_band]) * np.sum(sig_band)

snr_db = 10.0 * np.log10(max(1.0, (p_sig - p_noise) / p_noise))
bw_hz = 2000.0
cno_measured = snr_db + 10.0 * np.log10(bw_hz)

# Link Budget ly thuyet (NOAA-19 APT @ 137.1 MHz, cu ly nghieng ~1100 km)
fc = 137.1e6
slant_range = 1100e3
fspl = 20.0 * np.log10(4.0 * np.pi * slant_range * fc / 299792458.0)
eirp_dbw = 7.0       # ~5 W + 0 dBi
gt_dbk = -18.0       # Anten tram mat dat VHF
k_boltzmann = -228.6
losses_db = 2.0

cno_predicted = eirp_dbw - fspl + gt_dbk - k_boltzmann - losses_db
snr_predicted = cno_predicted - 10.0 * np.log10(bw_hz)

print(f"Input file     : {wav_path}")
print(f"FSPL (1100 km) : {fspl:.2f} dB")
print(f"Predicted SNR  : {snr_predicted:.2f} dB | Measured SNR  : {snr_db:.2f} dB")
print(f"Predicted C/N0 : {cno_predicted:.2f} dB-Hz | Measured C/N0 : {cno_measured:.2f} dB-Hz")
