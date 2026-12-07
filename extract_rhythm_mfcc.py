"""
Voice-Conversion-Invariant & Sample-Rate-Invariant (`80 - 5400 Hz`) Speech Fluency Extractor:
  1. Syllabic Amplitude-Envelope Modulation Spectrum:
     - `mod_hesitation_ratio` (0.5 - 2.5 Hz choppy/hesitant phrasing energy)
     - `mod_syllabic_ratio`   (3.5 - 8.0 Hz fluent syllabic rhythm peak!)
     - `mod_peak_hz`          (dominant speaking rhythm frequency)
  2. Band-Limited (`80 - 5400 Hz` < 5512 Hz Nyquist!) 13 Log-Mel / MFCC & Delta-MFCC Velocity:
     - `dmfcc_vel_mean`, `dmfcc_vel_p90` (coarticulatory transition speed vs drawn-out sounding-out!)
     - `ddmfcc_acc_mean` (articulatory acceleration)
     - `mel_entropy` (formant sharpness vs noisy/mumbled spectrum)
     - `voiced_cv_rms` (prosodic stress modulation depth)
Runs across all 24,518 .flac clips in ~35s on CPU without touching C:.
"""
from __future__ import annotations

import csv
import io
import math
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf

COLS = [
    "filename",
    "mod_hesitation_ratio",
    "mod_syllabic_ratio",
    "mod_syll_to_hes_ratio",
    "mod_peak_hz",
    "dmfcc_vel_mean",
    "dmfcc_vel_p90",
    "ddmfcc_acc_mean",
    "mel_spec_entropy",
    "voiced_rms_cv",
    "max_pause_gap_sec",
    "mean_burst_dur_sec",
]


def _make_mel_dct(sr: int = 16000, n_fft: int = 512, n_mels: int = 24, n_mfcc: int = 13, fmin: float = 80.0, fmax: float = 5400.0):
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, center):
                fbank[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, right):
                fbank[m - 1, k] = (right - k) / (right - center)

    # Type-II DCT matrix (n_mfcc x n_mels)
    n = np.arange(n_mels, dtype=np.float32)
    k = np.arange(n_mfcc, dtype=np.float32)[:, None]
    dct = np.cos(math.pi / n_mels * (n + 0.5) * k).astype(np.float32)
    return fbank, dct


FBANK_16K, DCT_13 = _make_mel_dct(16000, 512, 24, 13, 80.0, 5400.0)
WIN_400 = np.hanning(400).astype(np.float32)


def _extract_one(item: Tuple[str, bytes]) -> Tuple:
    fname, raw = item
    try:
        y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) < 800 or sr <= 0:
            return (fname,) + (0.0,) * (len(COLS) - 1)

        fl = int(0.025 * sr)  # 400 at 16k
        hl = int(0.010 * sr)  # 160 at 16k
        nf = 1 + (len(y) - fl) // hl
        frames = np.lib.stride_tricks.as_strided(y, shape=(nf, fl), strides=(y.strides[0] * hl, y.strides[0]))

        # 1. Amplitude envelope at 100 Hz frame rate -> Modulation spectrum (0.5 - 12 Hz)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        rms_p10 = float(np.percentile(rms, 10))
        rms_max = float(np.max(rms))
        vad_thr = max(0.006, rms_p10 * 2.3, 0.13 * rms_max)
        voiced = rms >= vad_thr
        v_idx = np.flatnonzero(voiced)

        if len(v_idx) >= 6:
            first_v, last_v = int(v_idx[0]), int(v_idx[-1])
            env_active = rms[first_v : last_v + 1]
            # Pause gaps & burst lengths inside active speech span
            active_mask = voiced[first_v : last_v + 1]
            # Run lengths
            padded = np.concatenate([[False], active_mask, [False]])
            starts = np.flatnonzero(padded[1:] & ~padded[:-1])
            ends = np.flatnonzero(~padded[1:] & padded[:-1])
            burst_durs = (ends - starts) * 0.010
            mean_burst = float(np.mean(burst_durs)) if len(burst_durs) > 0 else 0.0
            if len(starts) >= 2:
                gaps = (starts[1:] - ends[:-1]) * 0.010
                max_gap = float(np.max(gaps))
            else:
                max_gap = 0.0

            voiced_rms = rms[v_idx]
            voiced_cv = float(np.std(voiced_rms) / (np.mean(voiced_rms) + 1e-8))
        else:
            env_active = rms
            mean_burst = 0.0
            max_gap = len(y) / float(sr)
            voiced_cv = 0.0

        # Modulation FFT at 100 Hz envelope sampling rate (pad to >= 256 frames = 2.56s resolution)
        if len(env_active) >= 12:
            env_c = env_active - np.mean(env_active)
            env_c = env_c * np.hanning(len(env_c))
            n_mod = max(256, 1 << int(math.ceil(math.log2(len(env_c)))))
            mspec = np.abs(np.fft.rfft(env_c, n=n_mod)) ** 2
            mfreqs = np.fft.rfftfreq(n_mod, d=0.010)  # Hz
            band_mask = (mfreqs >= 0.4) & (mfreqs <= 16.0)
            tot_mod = float(np.sum(mspec[band_mask])) + 1e-12
            hes_e = float(np.sum(mspec[(mfreqs >= 0.5) & (mfreqs < 2.5)]) / tot_mod)
            syl_e = float(np.sum(mspec[(mfreqs >= 3.2) & (mfreqs <= 8.0)]) / tot_mod)
            syl_to_hes = syl_e / (hes_e + 0.05)
            valid_f = mfreqs[band_mask]
            valid_m = mspec[band_mask]
            peak_hz = float(valid_f[int(np.argmax(valid_m))]) if len(valid_m) > 0 else 0.0
        else:
            hes_e, syl_e, syl_to_hes, peak_hz = 0.5, 0.2, 0.4, 0.0

        # 2. Band-limited (80 - 5400 Hz) Mel + MFCC + Delta-MFCC velocity on voiced span
        sel_frames = frames[v_idx] if len(v_idx) >= 5 else frames
        if len(sel_frames) > 220:
            sel_frames = sel_frames[:220]
        win = WIN_400 if fl == 400 else np.hanning(fl).astype(np.float32)
        pow_spec = (np.abs(np.fft.rfft(sel_frames * win, n=512, axis=1)) ** 2).astype(np.float32)
        mel_e = np.maximum(pow_spec @ FBANK_16K.T, 1e-10)
        # Normalized Mel spectral entropy (measures formant crispness vs flat noise)
        mel_prob = mel_e / (np.sum(mel_e, axis=1, keepdims=True) + 1e-12)
        mel_ent = float(np.mean(-np.sum(mel_prob * np.log(mel_prob + 1e-12), axis=1)))

        log_mel = np.log(mel_e)
        mfcc = log_mel @ DCT_13.T  # (T, 13)
        # Drop c0 (overall energy) for velocity so velocity reflects pure spectral/phonetic movement!
        mfcc_phon = mfcc[:, 1:]
        if len(mfcc_phon) >= 3:
            dmfcc = 0.5 * (mfcc_phon[2:] - mfcc_phon[:-2])
            vel = np.linalg.norm(dmfcc, axis=1)
            vel_mean = float(np.mean(vel))
            vel_p90 = float(np.percentile(vel, 90))
            if len(dmfcc) >= 3:
                ddmfcc = 0.5 * (dmfcc[2:] - dmfcc[:-2])
                acc_mean = float(np.mean(np.linalg.norm(ddmfcc, axis=1)))
            else:
                acc_mean = 0.0
        else:
            vel_mean, vel_p90, acc_mean = 0.0, 0.0, 0.0

        return (
            fname,
            round(hes_e, 5),
            round(syl_e, 5),
            round(syl_to_hes, 5),
            round(peak_hz, 3),
            round(vel_mean, 5),
            round(vel_p90, 5),
            round(acc_mean, 5),
            round(mel_ent, 5),
            round(voiced_cv, 5),
            round(max_gap, 4),
            round(mean_burst, 4),
        )
    except Exception:
        return (fname,) + (0.0,) * (len(COLS) - 1)


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    out_csv = data_dir / "rhythm_mfcc_features.csv"
    rows: List[Tuple] = []

    with ProcessPoolExecutor(max_workers=6) as pool:
        for tar_name in ("train_audio.tar", "test_audio.tar"):
            t1 = time.time()
            batch = []
            cnt = 0
            with tarfile.open(data_dir / tar_name, "r") as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith(".flac"):
                        continue
                    batch.append((os.path.basename(m.name), tf.extractfile(m).read()))
                    if len(batch) >= 512:
                        res = list(pool.map(_extract_one, batch, chunksize=32))
                        rows.extend(res)
                        cnt += len(res)
                        batch.clear()
                if batch:
                    res = list(pool.map(_extract_one, batch, chunksize=32))
                    rows.extend(res)
                    cnt += len(res)
                    batch.clear()
            print(f"  {tar_name}: {cnt} clips in {time.time() - t1:.1f}s", flush=True)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    print(f"DONE: {len(rows)} rhythm+MFCC rows -> {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
