"""V3-specific polish chain.

Three stages, targeted at v3's wind + flicker artifacts:

  1. Banded spectral gate.  Aggressive >6 kHz (where wind sits),
     moderate 2-6 kHz, gentle <2 kHz so piano fundamentals and the
     important harmonics are preserved.

  2. Sustain envelope smoothing.  Spectral flux per frame separates
     transients (high flux) from sustained tones (low flux).  In
     low-flux regions we blend the magnitude with a time-Gaussian
     smoothed copy, which flattens the amplitude flicker without
     touching attacks/onsets.

  3. Light high-shelf EQ (+2 dB @ 6 kHz) for air.  No exciter — would
     re-amplify any residual wind.

Reads ``continuous_unconditioned.mp3`` (44.1 kHz) and writes two
variants: ``..._v3_polish_gentle.mp3`` and ``..._v3_polish_strong.mp3``.
The ``polish`` function is also reused from the variety script so each
sampled clip can be polished individually.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import sosfilt, sosfilt_zi, butter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
SRC = ROOT / "continuous_unconditioned.mp3"

N_FFT = 2048
HOP = 512


def stft(x, n_fft=N_FFT, hop=HOP):
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    frames = frames * win
    spec = np.fft.rfft(frames, axis=-1)
    return spec.T   # (n_freq, n_frames)


def istft(spec, n_fft=N_FFT, hop=HOP, length=None):
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = spec.shape[1]
    frames = np.fft.irfft(spec.T, axis=-1) * win
    out_len = (n_frames - 1) * hop + n_fft
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    for i in range(n_frames):
        out[i*hop:i*hop+n_fft] += frames[i]
        norm[i*hop:i*hop+n_fft] += win ** 2
    out = out / np.maximum(norm, 1e-9)
    if length is not None:
        out = out[:length]
    return out


def banded_gate(spec, sr, band_configs, noise_pct=8, freq_smooth=3, time_smooth=4):
    """Per-band soft spectral gate.

    band_configs: list of (f_lo, f_hi, prop_decrease, threshold_factor).
    prop_decrease=0 means no attenuation, 1 means full kill.
    threshold_factor scales the per-bin noise floor.
    """
    mag = np.abs(spec)
    phase = np.angle(spec)
    n_freq = mag.shape[0]
    freqs = np.linspace(0.0, sr / 2.0, n_freq)

    # Noise profile: average mag in the quietest frames
    frame_energy = mag.mean(axis=0)
    cutoff = np.percentile(frame_energy, noise_pct)
    noise_idx = frame_energy <= cutoff
    if noise_idx.sum() < 4:
        noise_idx = np.argsort(frame_energy)[:max(4, len(frame_energy)//20)]
    noise_profile = mag[:, noise_idx].mean(axis=1, keepdims=True)

    # Per-bin prop / threshold
    prop = np.zeros(n_freq, dtype=np.float32)
    thresh = np.ones(n_freq, dtype=np.float32)
    for f_lo, f_hi, p, t in band_configs:
        band = (freqs >= f_lo) & (freqs < f_hi)
        prop[band] = p
        thresh[band] = t
    prop = prop[:, None]
    thresh = thresh[:, None]

    # Soft mask
    mask = (mag - noise_profile * thresh) / (mag + 1e-9)
    mask = np.clip(mask, 0.0, 1.0)
    mask = median_filter(mask, size=(freq_smooth, time_smooth))

    mag_clean = mag * ((1.0 - prop) + prop * mask)
    return mag_clean, phase


def sustain_smooth(mag, smooth_strength, sigma_frames=2.5):
    """Smooth magnitude in time during low-spectral-flux (sustain) frames.

    Preserves attacks/onsets (high flux) by giving them weight 0.
    """
    # Spectral flux: L2 norm of frame-to-frame mag difference
    diff = np.diff(mag, axis=1, prepend=mag[:, :1])
    flux = np.sqrt((diff ** 2).sum(axis=0))                     # (n_frames,)
    flux = flux / (flux.max() + 1e-9)
    # Smoothing weight = high during sustain (low flux)
    w = 1.0 - flux
    w = gaussian_filter1d(w, sigma=2.0)
    w = (smooth_strength * w)[None, :]                          # (1, n_frames)

    mag_sm = gaussian_filter1d(mag, sigma=sigma_frames, axis=1)
    return (1.0 - w) * mag + w * mag_sm


def high_shelf(x, sr, fc=6000.0, gain_db=2.0, Q=0.707):
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * fc / sr
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / (2.0 * Q)
    sqrtA = np.sqrt(A)
    b0 = A * ((A + 1) + (A - 1) * cosw + 2 * sqrtA * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cosw)
    b2 = A * ((A + 1) + (A - 1) * cosw - 2 * sqrtA * alpha)
    a0 = (A + 1) - (A - 1) * cosw + 2 * sqrtA * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cosw)
    a2 = (A + 1) - (A - 1) * cosw - 2 * sqrtA * alpha
    sos = np.array([[b0/a0, b1/a0, b2/a0, 1.0, a1/a0, a2/a0]],
                   dtype=np.float64)
    # Initialise filter state to steady-state of x[0] so we don't get a
    # transient pop at the very start when the audio doesn't begin at 0.
    zi = sosfilt_zi(sos) * float(x[0])
    y, _ = sosfilt(sos, x.astype(np.float64), zi=zi)
    y = np.clip(y, -10.0, 10.0)
    return y.astype(np.float32)


def peak_normalize(x, peak=0.9):
    m = float(np.abs(x).max())
    return x if m < 1e-6 else (x * (peak / m)).astype(np.float32)


PRESETS = {
    "gentle": dict(
        bands=[
            (0,      2000,  0.20, 1.2),   # <2k: very gentle (preserve fundamentals)
            (2000,   6000,  0.40, 1.4),   # 2-6k: moderate
            (6000, 22050,   0.75, 1.6),   # >6k: aggressive (wind lives here)
        ],
        smooth_strength=0.30,
        shelf_gain=2.0,
        lowpass_fc=None,
        rms_makeup_cap=3.16,           # +10 dB (essentially uncapped)
    ),
    "strong": dict(
        bands=[
            (0,      2000,  0.30, 1.2),
            (2000,   6000,  0.55, 1.5),
            (6000, 22050,   0.90, 1.8),
        ],
        smooth_strength=0.55,
        shelf_gain=2.5,
        lowpass_fc=None,
        rms_makeup_cap=3.16,
    ),
    # "max": aggressive spectral subtraction across the board + 11 kHz lowpass
    # to chop ultra-HF static + capped make-up so the noise floor stays low.
    "max": dict(
        bands=[
            (0,      1500,  0.50, 1.2),
            (1500,   4000,  0.80, 1.4),
            (4000,   8000,  0.92, 1.7),
            (8000,  22050,  0.97, 2.2),
        ],
        smooth_strength=0.50,
        shelf_gain=1.0,
        lowpass_fc=11000.0,
        rms_makeup_cap=2.0,             # +6 dB cap — preserve noise reduction
    ),
    # "deep": almost full subtraction + 9 kHz lowpass — quietest result, may
    # have some "underwater" timbre but the static should be very faint.
    "deep": dict(
        bands=[
            (0,      1500,  0.60, 1.3),
            (1500,   4000,  0.90, 1.5),
            (4000,  22050,  0.97, 2.2),
        ],
        smooth_strength=0.55,
        shelf_gain=0.5,
        lowpass_fc=9000.0,
        rms_makeup_cap=1.78,            # +5 dB cap
    ),
}


def hard_lowpass(x, sr, fc, order=8):
    if fc is None or fc >= sr / 2:
        return x
    sos = butter(order, fc, btype="lowpass", fs=sr, output="sos")
    zi = sosfilt_zi(sos)
    # Multi-section: zi is shape (n_sections, 2). Scale each by x[0].
    zi = zi * float(x[0])
    y, _ = sosfilt(sos, x.astype(np.float64), zi=zi)
    return y.astype(np.float32)


def polish(audio, sr, preset_name):
    """Apply the polish chain. audio: float32 1-D, returns float32 1-D."""
    audio = np.asarray(audio, dtype=np.float32)
    cfg = PRESETS[preset_name]
    # 1. Banded spectral gate
    spec = stft(audio)
    mag, phase = banded_gate(spec, sr, cfg["bands"])
    # 2. Sustain envelope smoothing
    mag = sustain_smooth(mag, smooth_strength=cfg["smooth_strength"])
    # ISTFT
    spec_out = mag * np.exp(1j * phase)
    x = istft(spec_out, length=len(audio)).astype(np.float32)
    # 3a. Optional hard lowpass — chops ultra-HF where static dominates
    if cfg.get("lowpass_fc") is not None:
        x = hard_lowpass(x, sr, cfg["lowpass_fc"])
    # 3b. Light high-shelf (filter state pre-initialised — no startup pop)
    if cfg["shelf_gain"] > 0.01:
        x = high_shelf(x, sr, fc=6000.0, gain_db=cfg["shelf_gain"])
    # Short fade-in/out covers any residual STFT edge artifact (~5 ms)
    fade_n = int(0.005 * sr)
    if fade_n > 0 and len(x) > 2 * fade_n:
        fade = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        x[:fade_n] *= fade
        x[-fade_n:] *= fade[::-1]
    # Loudness match: bring RMS up to input RMS, capped per preset so we
    # don't pull the noise floor we just suppressed back up.
    rms_in = float(np.sqrt((audio ** 2).mean())) + 1e-9
    rms_out = float(np.sqrt((x ** 2).mean())) + 1e-9
    gain = min(rms_in / rms_out, cfg.get("rms_makeup_cap", 3.16))
    x = x * gain
    # Soft peak-limit at 0.97 — keeps headroom without choking the new RMS
    pk = float(np.abs(x).max())
    if pk > 0.97:
        x = x * (0.97 / pk)
    return x.astype(np.float32)


def centroid(a, sr):
    spec = np.abs(np.fft.rfft(a))
    freqs = np.fft.rfftfreq(len(a), 1.0 / sr)
    return float((freqs * spec).sum() / max(spec.sum(), 1e-9))


def noise_floor_db(a, sr, win_sec=0.1):
    win = int(win_sec * sr)
    n_win = len(a) // win
    rms = np.abs(a[:n_win * win]).reshape(n_win, win).mean(axis=1)
    floor = float(np.sort(rms)[:max(1, n_win // 10)].mean())
    peak = float(rms.max())
    return float(20 * np.log10(peak / max(floor, 1e-9))), floor


def main():
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")
    audio, sr = sf.read(str(SRC), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    print(f"loaded {SRC.name}: {len(audio)/sr:.2f}s @ {sr} Hz")

    snr_in, floor_in = noise_floor_db(audio, sr)
    cen_in = centroid(audio, sr)
    print(f"  input:   SNR={snr_in:5.1f}dB   noise floor={floor_in:.5f}   "
          f"centroid={cen_in:.0f}Hz")

    for preset in PRESETS:
        out_path = ROOT / f"continuous_unconditioned_v3_polish_{preset}.mp3"
        polished = polish(audio, sr, preset)
        snr_out, floor_out = noise_floor_db(polished, sr)
        cen_out = centroid(polished, sr)
        sf.write(str(out_path), polished, sr, format="MP3")
        print(f"  {preset:>6s}: SNR={snr_out:5.1f}dB   noise floor={floor_out:.5f}   "
              f"centroid={cen_out:.0f}Hz   -> {out_path.name}")


if __name__ == "__main__":
    main()
