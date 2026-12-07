"""
DrivenData x MIT/FSU — Where the Wild Features Are ($50,000 USD)
v4 Pipeline: Strict GroupKFold Forward Acoustic Feature Selection on top of v2 IRT Backbone.
  - Starts from proven v2 features (LB R² = 0.3167, Rank #158)
  - Screens candidate real .flac acoustic features (onset latency, active speech,
    internal pause ratio, burst rate, SNR, spectral centroid/bandwidth/rolloff/flatness)
    and keeps ONLY features that strictly improve out-of-fold GroupKFold(5) R²!
  - Trains a variance-reduced GroupKFold + 3x10-Fold ensemble (RidgeCV, BayesianRidge,
    ElasticNetCV, SVR, HGB, ExtraTrees) and exports verified submission_v4.csv.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

from train_submit import build_features as build_v2_features
from train_submit import load_csv

AUDIO_KEYS = [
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


def _safe_float(val: str) -> float:
    if val is None or val == "" or val.lower() == "nan":
        return math.nan
    try:
        return float(val)
    except ValueError:
        return math.nan


def build_candidate_audio_features(
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    train_clips: List[Dict[str, str]],
    test_clips: List[Dict[str, str]],
    audio_csv: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    audio_map: Dict[str, Dict[str, float]] = {}
    for r in load_csv(audio_csv):
        audio_map[r["filename"]] = {k: _safe_float(r[k]) for k in AUDIO_KEYS}

    all_students = train_students + test_students
    all_clips = train_clips + test_clips

    # Unsupervised per-item acoustic stats across all 902 students
    by_item: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for c in all_clips:
        key = (c.get("task", ""), (c.get("expected_text") or "").strip())
        af = audio_map.get(c["filename"])
        if not af:
            continue
        for ak in AUDIO_KEYS:
            v = af[ak]
            if not math.isnan(v):
                by_item[key][ak].append(v)

    item_stats: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = {}
    for key, d in by_item.items():
        item_stats[key] = {}
        for ak, vals in d.items():
            if len(vals) > 2:
                item_stats[key][ak] = (float(np.mean(vals)), max(float(np.std(vals)), 1e-4))

    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for c in all_clips:
        clips_by_subj[c["subject_id"]].append(c)

    cand_names: List[str] = []
    rows_all: List[List[float]] = []

    for row in all_students:
        sid = row["subject_id"]
        sclips = clips_by_subj.get(sid, [])
        feats: Dict[str, float] = {}

        raw_vals: Dict[str, List[float]] = defaultdict(list)
        z_vals: Dict[str, List[float]] = defaultdict(list)
        z_corr_vals: Dict[str, List[float]] = defaultdict(list)

        for c in sclips:
            af = audio_map.get(c["filename"])
            if not af:
                continue
            key = (c.get("task", ""), (c.get("expected_text") or "").strip())
            ist = item_stats.get(key, {})
            sc = _safe_float(c.get("item_score", ""))
            for ak in AUDIO_KEYS:
                v = af[ak]
                if math.isnan(v):
                    continue
                raw_vals[ak].append(v)
                if ak in ist:
                    mu, sd = ist[ak]
                    zv = max(-4.0, min(4.0, (v - mu) / sd))
                    z_vals[ak].append(zv)
                    if not math.isnan(sc) and sc >= 0.99:
                        z_corr_vals[ak].append(zv)

        for ak in AUDIO_KEYS:
            feats[f"aud_{ak}_mean"] = float(np.mean(raw_vals[ak])) if raw_vals[ak] else math.nan
            feats[f"zaud_{ak}_mean"] = float(np.mean(z_vals[ak])) if z_vals[ak] else math.nan
            feats[f"zaud_{ak}_corr"] = float(np.mean(z_corr_vals[ak])) if z_corr_vals[ak] else math.nan

        if not cand_names:
            cand_names = sorted(feats.keys())
        rows_all.append([feats[k] for k in cand_names])

    mat = np.asarray(rows_all, dtype=np.float64)
    n_tr = len(train_students)
    return mat[:n_tr], mat[n_tr:], cand_names


def eval_ridge_gkf(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        mdl = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(0.5, 4.5, 30))),
        ])
        mdl.fit(X[tr], y[tr])
        oof[va] = mdl.predict(X[va])
    return float(r2_score(y, oof))


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    train_students = load_csv(data_dir / "train_student_metadata.csv")
    test_students = load_csv(data_dir / "test_student_metadata.csv")
    train_clips = load_csv(data_dir / "train_clip_metadata.csv")
    test_clips = load_csv(data_dir / "test_clip_metadata.csv")
    train_labels_rows = load_csv(data_dir / "train_labels.csv")
    sub_fmt_rows = load_csv(data_dir / "submission_format.csv")

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    train_ids, test_ids, X_tr_v2, X_te_v2, v2_names = build_v2_features(
        train_students, test_students, train_clips, test_clips
    )
    y_train = np.array([label_map[sid] for sid in train_ids], dtype=np.float64)
    groups = np.array([r.get("school_id") or r["subject_id"] for r in train_students])

    A_tr, A_te, cand_names = build_candidate_audio_features(
        train_students, test_students, train_clips, test_clips, data_dir / "audio_features.csv"
    )

    base_r2 = eval_ridge_gkf(X_tr_v2, y_train, groups)
    print(f"Baseline v2 Ridge GroupKFold R2: {base_r2:.5f} ({X_tr_v2.shape[1]} features)")

    # Greedy forward selection: add up to 8 audio features that strictly lift GroupKFold R2
    selected_idx: List[int] = []
    cur_X = X_tr_v2.copy()
    cur_r2 = base_r2
    remaining = list(range(len(cand_names)))

    for step in range(8):
        best_j = -1
        best_r2 = cur_r2
        for j in remaining:
            trial_X = np.column_stack([cur_X, A_tr[:, j]])
            sc = eval_ridge_gkf(trial_X, y_train, groups)
            if sc > best_r2 + 0.0005:
                best_r2 = sc
                best_j = j
        if best_j < 0:
            break
        selected_idx.append(best_j)
        remaining.remove(best_j)
        cur_X = np.column_stack([cur_X, A_tr[:, best_j]])
        cur_r2 = best_r2
        print(f"  + Selected [{step+1}]: {cand_names[best_j]:28s} -> GKF R2={cur_r2:.5f}")

    X_train = np.hstack([X_tr_v2, A_tr[:, selected_idx]]) if selected_idx else X_tr_v2
    X_test = np.hstack([X_te_v2, A_te[:, selected_idx]]) if selected_idx else X_te_v2
    print(f"v4 Final Features: {X_train.shape[1]} (v2={X_tr_v2.shape[1]} + selected_audio={len(selected_idx)})")

    models = {
        "ridge": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(0.5, 4.5, 50))),
        ]),
        "bayes": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", BayesianRidge()),
        ]),
        "enet": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", ElasticNetCV(l1_ratio=[0.05, 0.15, 0.3, 0.5], alphas=np.logspace(-2.5, 2, 30), max_iter=5000, random_state=42)),
        ]),
        "svr_rbf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("m", SVR(kernel="rbf", C=7.0, epsilon=1.5, gamma="scale")),
        ]),
        "hgb": lambda: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.025, max_depth=3, min_samples_leaf=20, l2_regularization=10.0, random_state=42
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", ExtraTreesRegressor(n_estimators=500, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ]),
    }

    names = list(models.keys())
    gkf = GroupKFold(n_splits=5)
    oof_gkf = {k: np.zeros(len(y_train)) for k in names}
    test_gkf = {k: np.zeros(len(test_ids)) for k in names}
    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        for name in names:
            mdl = models[name]()
            mdl.fit(X_train[tr_idx], y_train[tr_idx])
            oof_gkf[name][va_idx] = mdl.predict(X_train[va_idx])
            test_gkf[name] += mdl.predict(X_test) / 5.0

    rkf = RepeatedKFold(n_splits=10, n_repeats=3, random_state=42)
    oof_rkf = {k: np.zeros(len(y_train)) for k in names}
    test_rkf = {k: np.zeros(len(test_ids)) for k in names}
    for tr_idx, va_idx in rkf.split(X_train, y_train):
        for name in names:
            mdl = models[name]()
            mdl.fit(X_train[tr_idx], y_train[tr_idx])
            oof_rkf[name][va_idx] += mdl.predict(X_train[va_idx]) / 3.0
            test_rkf[name] += mdl.predict(X_test) / 30.0

    for name in names:
        print(f"  [{name:8s}] GroupKFold R2={r2_score(y_train, oof_gkf[name]):.5f} | 3x10-Fold R2={r2_score(y_train, oof_rkf[name]):.5f}")

    oof_g_mat = np.column_stack([oof_gkf[n] for n in names])
    oof_r_mat = np.column_stack([oof_rkf[n] for n in names])
    test_g_mat = np.column_stack([test_gkf[n] for n in names])
    test_r_mat = np.column_stack([test_rkf[n] for n in names])

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        return -(0.55 * r2_score(y_train, oof_g_mat @ w) + 0.45 * r2_score(y_train, oof_r_mat @ w))

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)

    g_r2 = r2_score(y_train, oof_g_mat @ w)
    r_r2 = r2_score(y_train, oof_r_mat @ w)
    print(f"  v4 BLEND: GroupKFold R2={g_r2:.5f} | 3x10-Fold R2={r_r2:.5f} | weights={dict(zip(names, np.round(w, 3)))}")

    blend_test = 0.45 * (test_g_mat @ w) + 0.55 * (test_r_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(test_ids, blend_test)}
    out_csv = data_dir / "submission_v4.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "outcome_score"])
        for row in sub_fmt_rows:
            sid = row["subject_id"]
            val = pred_by_sid[sid]
            assert math.isfinite(val), f"Non-finite pred for {sid}"
            writer.writerow([sid, f"{val:.4f}"])

    print(f"WROTE {out_csv} ({len(sub_fmt_rows)} rows, mean={np.mean(blend_test):.2f}, std={np.std(blend_test):.2f})")


if __name__ == "__main__":
    main()
