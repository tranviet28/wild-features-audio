"""
Where the Wild Features Are — Acoustic Prosody & Reading-Fluency Pipeline
Built for DrivenData x MIT Gabrieli Lab / FSU ($50,000 USD CASH, deadline 2027-01-19).

Extracts interpretable speech-fluency & prosody features directly from 16-bit PCM WAV
recordings (speaking rate, pause ratio, hesitation bursts, RMS energy dynamics,
zero-crossing rate, spectral centroid) and trains a regularized Ridge regressor
for end-of-year literacy score prediction. Zero external dependencies (Python 3.10+).
"""
from __future__ import annotations

import csv
import math
import struct
import wave
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def read_wav_mono(path: Path) -> Tuple[List[float], int]:
    """Read 16-bit PCM WAV file into normalized [-1.0, 1.0] mono float samples."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Only 16-bit PCM WAV supported, got {sampwidth * 8}-bit")
        raw = wf.readframes(n_frames)
    total_samples = n_frames * n_channels
    ints = struct.unpack(f"<{total_samples}h", raw)
    if n_channels == 1:
        return [x / 32768.0 for x in ints], sr
    mono = [
        sum(ints[i : i + n_channels]) / (n_channels * 32768.0)
        for i in range(0, total_samples, n_channels)
    ]
    return mono, sr


def extract_acoustic_features(samples: Sequence[float], sr: int, screening_score: float = 0.0) -> Dict[str, float]:
    """Extract prosody, fluency, hesitation, and spectral features from audio samples."""
    n = len(samples)
    if n == 0 or sr <= 0:
        raise ValueError("Audio must be non-empty with positive sample rate")

    duration_sec = n / sr
    frame_len = max(1, int(0.025 * sr))  # 25ms frames
    hop_len = max(1, int(0.010 * sr))    # 10ms hop

    frame_rms: List[float] = []
    frame_zcr: List[float] = []
    for start in range(0, max(1, n - frame_len + 1), hop_len):
        frame = samples[start : start + frame_len]
        rms = math.sqrt(sum(x * x for x in frame) / len(frame))
        zcr = sum(1 for i in range(1, len(frame)) if (frame[i - 1] >= 0) != (frame[i] >= 0)) / max(len(frame) - 1, 1)
        frame_rms.append(rms)
        frame_zcr.append(zcr)

    mean_rms = sum(frame_rms) / len(frame_rms)
    max_rms = max(frame_rms) if frame_rms else 1e-9
    vad_thresh = max(0.015, 0.22 * max_rms)
    voiced = [1 if r >= vad_thresh else 0 for r in frame_rms]
    voiced_ratio = sum(voiced) / len(voiced)
    pause_ratio = 1.0 - voiced_ratio

    # Count speech bursts / hesitation pauses (transitions 0->1 and 1->0)
    onsets = sum(1 for i in range(1, len(voiced)) if voiced[i] == 1 and voiced[i - 1] == 0)
    if voiced and voiced[0] == 1:
        onsets += 1
    articulation_rate = onsets / max(duration_sec * max(voiced_ratio, 0.05), 0.1)

    # Energy variability (prosodic expressiveness)
    rms_std = math.sqrt(sum((r - mean_rms) ** 2 for r in frame_rms) / len(frame_rms))
    mean_zcr = sum(frame_zcr) / len(frame_zcr)

    # Lightweight spectral centroid on a representative 256-sample middle window
    win_n = min(256, n)
    mid = max(0, (n - win_n) // 2)
    win = samples[mid : mid + win_n]
    mag_sum = 0.0
    weighted_freq = 0.0
    for k in range(1, win_n // 2):
        re_v = sum(win[t] * math.cos(2.0 * math.pi * k * t / win_n) for t in range(win_n))
        im_v = -sum(win[t] * math.sin(2.0 * math.pi * k * t / win_n) for t in range(win_n))
        mag = math.hypot(re_v, im_v)
        freq = k * sr / win_n
        mag_sum += mag
        weighted_freq += freq * mag
    spectral_centroid_hz = weighted_freq / max(mag_sum, 1e-9)

    return {
        "screening_score": float(screening_score),
        "duration_sec": duration_sec,
        "voiced_ratio": voiced_ratio,
        "pause_ratio": pause_ratio,
        "articulation_rate": articulation_rate,
        "mean_rms": mean_rms,
        "rms_std": rms_std,
        "mean_zcr": mean_zcr,
        "spectral_centroid_hz": spectral_centroid_hz,
    }


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting (zero-dependency solver)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            continue
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col:
                f = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= f * mat[col][j]
    return [mat[i][n] for i in range(n)]


class RidgeFluencyModel:
    """Standardized Ridge Regression with interpretable feature-importance ranking."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.feature_names_: List[str] = []
        self.means_: List[float] = []
        self.stds_: List[float] = []
        self.weights_: List[float] = []
        self.intercept_: float = 0.0

    def fit(self, rows: Sequence[Dict[str, float]], targets: Sequence[float]) -> "RidgeFluencyModel":
        if not rows or len(rows) != len(targets):
            raise ValueError("rows and targets must be non-empty and equal length")
        self.feature_names_ = sorted(rows[0].keys())
        n, d = len(rows), len(self.feature_names_)
        X = [[float(r[k]) for k in self.feature_names_] for r in rows]
        self.means_ = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        self.stds_ = [
            max(math.sqrt(sum((X[i][j] - self.means_[j]) ** 2 for i in range(n)) / n), 1e-6)
            for j in range(d)
        ]
        Z = [[(X[i][j] - self.means_[j]) / self.stds_[j] for j in range(d)] for i in range(n)]
        self.intercept_ = sum(targets) / n
        yc = [y - self.intercept_ for y in targets]

        xtx = [[0.0] * d for _ in range(d)]
        xty = [0.0] * d
        for i in range(n):
            for j in range(d):
                xty[j] += Z[i][j] * yc[i]
                for k in range(d):
                    xtx[j][k] += Z[i][j] * Z[i][k]
        for j in range(d):
            xtx[j][j] += self.alpha

        self.weights_ = _solve_linear_system(xtx, xty)
        return self

    def predict(self, rows: Sequence[Dict[str, float]]) -> List[float]:
        preds: List[float] = []
        for r in rows:
            z = [(float(r[k]) - self.means_[j]) / self.stds_[j] for j, k in enumerate(self.feature_names_)]
            preds.append(self.intercept_ + sum(w * v for w, v in zip(self.weights_, z)))
        return preds

    def feature_importance(self) -> List[Tuple[str, float]]:
        return sorted(
            [(k, round(abs(w), 4)) for k, w in zip(self.feature_names_, self.weights_)],
            key=lambda kv: kv[1],
            reverse=True,
        )


def export_submission(ids: Sequence[str], preds: Sequence[float], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["child_id", "reading_score"])
        for cid, p in zip(ids, preds):
            w.writerow([cid, f"{p:.4f}"])
    return out_csv
