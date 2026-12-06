"""
Fast parallel acoustic prosody & fluency feature extractor for DrivenData
Where the Wild Features Are ($50,000 USD).
Streams all 24,518 .flac clips directly from train_audio.tar & test_audio.tar
using soundfile + vectorized NumPy (zero temp unpack onto disk).
"""
from __future__ import annotations

import csv
import io
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

FEATURE_COLS = [
    "filename",
    "clip_dur_sec",
    "speech_onset_sec",
    "trailing_silence_sec",
    "active_speech_sec",
    "speech_ratio",
    "internal_pause_ratio",
    "num_bursts",
    "burst_rate",
    "rms_mean",
    "rms_std",
    "rms_p90",
    "snr_db",
    "zcr_mean",
    "zcr_std",
    "spec_centroid_hz",
    "spec_bw_hz",
    "spec_rolloff85_hz",
    "spec_flatness",
    "low_energy_ratio",
    "mid_energy_ratio",
    "high_energy_ratio",
]


def _extract_one(item: Tuple[str, bytes]) -> Tuple:
    fname, raw = item
    try:
        y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        n = len(y)
        if n < 320 or sr <= 0:
            return (fname,) + (0.0,) * (len(FEATURE_COLS) - 1)

        dur = n / float(sr)
        frame_len = int(0.025 * sr)  # 25ms
        hop_len = int(0.010 * sr)    # 10ms
        n_frames = max(1, 1 + (n - frame_len) // hop_len)

        # Strided frame view (zero-copy)
        shape = (n_frames, frame_len)
        strides = (y.strides[0] * hop_len, y.strides[0])
        frames = np.lib.stride_tricks.as_strided(y, shape=shape, strides=strides)

        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        rms_p10 = float(np.percentile(rms, 10))
        rms_p90 = float(np.percentile(rms, 90))
        rms_max = float(np.max(rms))
        snr_db = float(20.0 * np.log10((rms_p90 + 1e-6) / (rms_p10 + 1e-6)))

        # Adaptive VAD threshold combining noise floor + peak
        vad_thr = max(0.008, rms_p10 * 2.5, 0.14 * rms_max)
        voiced = rms >= vad_thr
        voiced_idx = np.flatnonzero(voiced)

        if len(voiced_idx) > 0:
            first_v = int(voiced_idx[0])
            last_v = int(voiced_idx[-1])
            onset_sec = first_v * 0.010
            trailing_sec = max(0.0, (n_frames - 1 - last_v) * 0.010)
            active_sec = len(voiced_idx) * 0.010
            speech_ratio = len(voiced_idx) / float(n_frames)
            span = max(1, last_v - first_v + 1)
            internal_pause_ratio = 1.0 - (len(voiced_idx) / float(span))
            transitions = np.diff(voiced.astype(np.int8))
            num_bursts = int(np.sum(transitions == 1) + (1 if voiced[0] else 0))
            burst_rate = num_bursts / max(active_sec, 0.05)
        else:
            onset_sec = dur
            trailing_sec = dur
            active_sec = 0.0
            speech_ratio = 0.0
            internal_pause_ratio = 1.0
            num_bursts = 0
            burst_rate = 0.0

        # Zero-crossing rate per frame
        signs = frames >= 0
        zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
        zcr_mean = float(np.mean(zcr))
        zcr_std = float(np.std(zcr))

        # Spectral descriptors over voiced frames (or all frames if silent)
        sel = frames[voiced_idx] if len(voiced_idx) >= 3 else frames
        if len(sel) > 80:
            step = max(1, len(sel) // 80)
            sel = sel[::step]
        win = np.hanning(frame_len).astype(np.float32)
        spec = np.abs(np.fft.rfft(sel * win, axis=1)) + 1e-10
        power = spec * spec
        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

        mean_spec = np.mean(spec, axis=0)
        spec_sum = float(np.sum(mean_spec)) + 1e-10
        centroid = float(np.sum(freqs * mean_spec) / spec_sum)
        bw = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * mean_spec) / spec_sum))

        cumsum = np.cumsum(mean_spec)
        r85_idx = int(np.searchsorted(cumsum, 0.85 * cumsum[-1]))
        rolloff85 = float(freqs[min(r85_idx, len(freqs) - 1)])

        flatness = float(np.exp(np.mean(np.log(mean_spec))) / (np.mean(mean_spec) + 1e-10))

        mean_pow = np.mean(power, axis=0)
        tot_pow = float(np.sum(mean_pow)) + 1e-10
        low_r = float(np.sum(mean_pow[freqs < 500.0]) / tot_pow)
        mid_r = float(np.sum(mean_pow[(freqs >= 500.0) & (freqs < 2000.0)]) / tot_pow)
        high_r = float(np.sum(mean_pow[freqs >= 2000.0]) / tot_pow)

        return (
            fname,
            round(dur, 4),
            round(onset_sec, 4),
            round(trailing_sec, 4),
            round(active_sec, 4),
            round(speech_ratio, 4),
            round(internal_pause_ratio, 4),
            float(num_bursts),
            round(burst_rate, 4),
            round(float(np.mean(rms)), 6),
            round(float(np.std(rms)), 6),
            round(rms_p90, 6),
            round(snr_db, 4),
            round(zcr_mean, 5),
            round(zcr_std, 5),
            round(centroid, 2),
            round(bw, 2),
            round(rolloff85, 2),
            round(flatness, 5),
            round(low_r, 5),
            round(mid_r, 5),
            round(high_r, 5),
        )
    except Exception:
        return (fname,) + (0.0,) * (len(FEATURE_COLS) - 1)


def process_tar(tar_path: Path, pool: ProcessPoolExecutor, batch_size: int = 512) -> List[Tuple]:
    rows: List[Tuple] = []
    batch: List[Tuple[str, bytes]] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            batch.append((os.path.basename(member.name), fobj.read()))
            if len(batch) >= batch_size:
                rows.extend(pool.map(_extract_one, batch, chunksize=32))
                batch.clear()
    if batch:
        rows.extend(pool.map(_extract_one, batch, chunksize=32))
    return rows


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    out_csv = data_dir / "audio_features.csv"
    workers = max(1, min(10, (os.cpu_count() or 4) - 2))
    print(f"Extracting acoustic features with {workers} workers...")

    all_rows: List[Tuple] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tar_name in ("train_audio.tar", "test_audio.tar"):
            tp = data_dir / tar_name
            t1 = time.time()
            r = process_tar(tp, pool)
            all_rows.extend(r)
            print(f"  {tar_name}: {len(r)} clips in {time.time() - t1:.1f}s")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FEATURE_COLS)
        w.writerows(all_rows)

    print(f"DONE: {len(all_rows)} clips written to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
