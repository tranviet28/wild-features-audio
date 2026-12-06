"""
DrivenData x MIT/FSU — Where the Wild Features Are ($50,000 USD)
v3 Acoustic + IRT + Latency Pipeline:
  Combines v2 IRT/latency features with 21 real .flac acoustic prosody/fluency/spectral
  features extracted from all 24,518 clips (item-normalized z-scores + correct-item
  fluency signals + per-task acoustic aggregations + SVD).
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
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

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

Z_AUDIO_KEYS = [
    "speech_onset_sec",
    "active_speech_sec",
    "speech_ratio",
    "internal_pause_ratio",
    "num_bursts",
    "burst_rate",
    "snr_db",
    "rms_p90",
    "zcr_mean",
    "spec_centroid_hz",
    "spec_flatness",
    "high_energy_ratio",
]


def _safe_float(val: str) -> float:
    if val is None or val == "" or val.lower() == "nan":
        return math.nan
    try:
        return float(val)
    except ValueError:
        return math.nan


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    train_students = load_csv(data_dir / "train_student_metadata.csv")
    test_students = load_csv(data_dir / "test_student_metadata.csv")
    train_clips = load_csv(data_dir / "train_clip_metadata.csv")
    test_clips = load_csv(data_dir / "test_clip_metadata.csv")
    train_labels_rows = load_csv(data_dir / "train_labels.csv")
    sub_fmt_rows = load_csv(data_dir / "submission_format.csv")

    audio_map: Dict[str, Dict[str, float]] = {}
    for r in load_csv(data_dir / "audio_features.csv"):
        audio_map[r["filename"]] = {k: _safe_float(r[k]) for k in AUDIO_KEYS}

    all_students = train_students + test_students
    all_clips = train_clips + test_clips
    all_tasks = sorted({c["task"] for c in all_clips if c.get("task")})
    all_instruments = sorted({r["instrument"] for r in all_students if r.get("instrument")})

    # Unsupervised per-item stats (scores, log-duration, and key acoustic prosody features)
    scores_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    logdur_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    audio_by_item: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for c in all_clips:
        key = (c.get("task", ""), (c.get("expected_text") or "").strip())
        sc = _safe_float(c.get("item_score", ""))
        dur = _safe_float(c.get("duration_sec", ""))
        if not math.isnan(sc):
            scores_by_item[key].append(sc)
        if not math.isnan(dur) and dur > 0:
            logdur_by_item[key].append(math.log1p(dur))
        af = audio_map.get(c["filename"])
        if af:
            for ak in Z_AUDIO_KEYS:
                v = af[ak]
                if not math.isnan(v):
                    audio_by_item[key][ak].append(v)

    item_stats: Dict[Tuple[str, str], Dict[str, float]] = {}
    item_audio_stats: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = {}
    for key in set(scores_by_item.keys()) | set(logdur_by_item.keys()):
        scs = scores_by_item.get(key, [])
        lds = logdur_by_item.get(key, [])
        mean_sc = float(np.mean(scs)) if scs else 0.5
        item_stats[key] = {
            "mean_score": mean_sc,
            "difficulty": 1.0 - mean_sc,
            "mean_logdur": float(np.mean(lds)) if lds else 1.0,
            "std_logdur": max(float(np.std(lds)) if len(lds) > 2 else 0.35, 0.12),
            "count": float(max(len(scs), len(lds))),
        }
        item_audio_stats[key] = {}
        for ak in Z_AUDIO_KEYS:
            vals = audio_by_item[key].get(ak, [])
            if len(vals) > 2:
                item_audio_stats[key][ak] = (float(np.mean(vals)), max(float(np.std(vals)), 1e-4))
            else:
                item_audio_stats[key][ak] = (0.0, 1.0)

    shared_items = sorted([k for k, st in item_stats.items() if st["count"] >= 15])
    item_to_idx = {k: i for i, k in enumerate(shared_items)}

    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for c in all_clips:
        clips_by_subj[c["subject_id"]].append(c)

    n_all = len(all_students)
    n_items = len(shared_items)
    score_resid_mat = np.zeros((n_all, n_items), dtype=np.float64)
    dur_z_mat = np.zeros((n_all, n_items), dtype=np.float64)
    onset_z_mat = np.zeros((n_all, n_items), dtype=np.float64)

    feat_names: List[str] = []
    rows_all: List[List[float]] = []

    for row_i, row in enumerate(all_students):
        sid = row["subject_id"]
        feats: Dict[str, float] = {}

        # 1. Student metadata & instrument interactions
        bt = _safe_float(row.get("blending_theta", ""))
        dt = _safe_float(row.get("deletion_theta", ""))
        st = _safe_float(row.get("sentence_repetition_theta", ""))
        thetas = [x for x in (bt, dt, st) if not math.isnan(x)]
        is_ktea3 = 1.0 if row.get("instrument") == "ktea3" else 0.0
        t_mean = float(np.mean(thetas)) if thetas else math.nan

        feats["blending_theta"] = bt
        feats["deletion_theta"] = dt
        feats["sentence_repetition_theta"] = st
        feats["has_bt"] = 0.0 if math.isnan(bt) else 1.0
        feats["has_dt"] = 0.0 if math.isnan(dt) else 1.0
        feats["has_st"] = 0.0 if math.isnan(st) else 1.0
        feats["theta_mean"] = t_mean
        feats["theta_std"] = float(np.std(thetas)) if len(thetas) > 1 else 0.0
        feats["theta_min"] = float(np.min(thetas)) if thetas else math.nan
        feats["theta_max"] = float(np.max(thetas)) if thetas else math.nan
        feats["is_ktea3"] = is_ktea3
        feats["ktea3_x_theta"] = is_ktea3 * t_mean if not math.isnan(t_mean) else math.nan
        feats["ktea3_x_bt"] = is_ktea3 * bt if not math.isnan(bt) else math.nan
        feats["ktea3_x_dt"] = is_ktea3 * dt if not math.isnan(dt) else math.nan
        feats["bt_plus_dt"] = (bt + dt) if (not math.isnan(bt) and not math.isnan(dt)) else math.nan
        for iv in all_instruments:
            feats[f"inst_{iv}"] = 1.0 if row.get("instrument") == iv else 0.0

        # 2. IRT + Latency + Real Acoustic Prosody Features
        sclips = clips_by_subj.get(sid, [])
        feats["total_clips"] = float(len(sclips))

        irt_resids, diff_weighted, all_dz, corr_dz = [], [], [], []
        raw_audio_lists: Dict[str, List[float]] = defaultdict(list)
        z_audio_lists: Dict[str, List[float]] = defaultdict(list)
        z_audio_corr_lists: Dict[str, List[float]] = defaultdict(list)
        z_audio_incorr_lists: Dict[str, List[float]] = defaultdict(list)

        for c in sclips:
            key = (c.get("task", ""), (c.get("expected_text") or "").strip())
            ist = item_stats.get(key)
            sc = _safe_float(c.get("item_score", ""))
            dur = _safe_float(c.get("duration_sec", ""))
            af = audio_map.get(c["filename"])
            if not ist:
                continue

            if not math.isnan(sc):
                resid = sc - ist["mean_score"]
                irt_resids.append(resid)
                diff_weighted.append(sc * (0.25 + ist["difficulty"]))
                if key in item_to_idx:
                    score_resid_mat[row_i, item_to_idx[key]] = resid

            if not math.isnan(dur) and dur > 0:
                dz = max(-4.0, min(4.0, (math.log1p(dur) - ist["mean_logdur"]) / ist["std_logdur"]))
                all_dz.append(dz)
                if key in item_to_idx:
                    dur_z_mat[row_i, item_to_idx[key]] = dz
                if not math.isnan(sc) and sc >= 0.99:
                    corr_dz.append(dz)

            if af:
                for ak in AUDIO_KEYS:
                    v = af[ak]
                    if not math.isnan(v):
                        raw_audio_lists[ak].append(v)
                ast = item_audio_stats.get(key, {})
                for ak in Z_AUDIO_KEYS:
                    v = af[ak]
                    if not math.isnan(v) and ak in ast:
                        mu, sd = ast[ak]
                        zv = max(-4.0, min(4.0, (v - mu) / sd))
                        z_audio_lists[ak].append(zv)
                        if ak == "speech_onset_sec" and key in item_to_idx:
                            onset_z_mat[row_i, item_to_idx[key]] = zv
                        if not math.isnan(sc):
                            if sc >= 0.99:
                                z_audio_corr_lists[ak].append(zv)
                            elif sc <= 0.01:
                                z_audio_incorr_lists[ak].append(zv)

        feats["irt_resid_mean"] = float(np.mean(irt_resids)) if irt_resids else math.nan
        feats["irt_resid_sum"] = float(np.sum(irt_resids)) if irt_resids else 0.0
        feats["diff_weighted_mean"] = float(np.mean(diff_weighted)) if diff_weighted else math.nan
        feats["dur_z_mean"] = float(np.mean(all_dz)) if all_dz else math.nan
        feats["dur_z_median"] = float(np.median(all_dz)) if all_dz else math.nan
        feats["corr_dur_z_mean"] = float(np.mean(corr_dz)) if corr_dz else math.nan

        for ak in AUDIO_KEYS:
            vals = raw_audio_lists[ak]
            feats[f"aud_{ak}_mean"] = float(np.mean(vals)) if vals else math.nan
            feats[f"aud_{ak}_std"] = float(np.std(vals)) if len(vals) > 1 else math.nan

        for ak in Z_AUDIO_KEYS:
            zv = z_audio_lists[ak]
            zvc = z_audio_corr_lists[ak]
            zvi = z_audio_incorr_lists[ak]
            feats[f"zaud_{ak}_mean"] = float(np.mean(zv)) if zv else math.nan
            feats[f"zaud_{ak}_corr"] = float(np.mean(zvc)) if zvc else math.nan
            feats[f"zaud_{ak}_incorr"] = float(np.mean(zvi)) if zvi else math.nan

        # Per-task key fluency & acoustic aggregates
        for tk in all_tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            t_res, t_onset_z, t_pause_z, t_sr_z = [], [], [], []
            for c in tc:
                key = (tk, (c.get("expected_text") or "").strip())
                ist = item_stats.get(key)
                ast = item_audio_stats.get(key, {})
                sc = _safe_float(c.get("item_score", ""))
                af = audio_map.get(c["filename"])
                if ist and not math.isnan(sc):
                    t_res.append(sc - ist["mean_score"])
                if af and ast:
                    for arr, ak in ((t_onset_z, "speech_onset_sec"), (t_pause_z, "internal_pause_ratio"), (t_sr_z, "speech_ratio")):
                        if ak in ast:
                            mu, sd = ast[ak]
                            arr.append(max(-4.0, min(4.0, (af[ak] - mu) / sd)))
            feats[f"t_{tk}_irt_mean"] = float(np.mean(t_res)) if t_res else math.nan
            feats[f"t_{tk}_onset_z"] = float(np.mean(t_onset_z)) if t_onset_z else math.nan
            feats[f"t_{tk}_pause_z"] = float(np.mean(t_pause_z)) if t_pause_z else math.nan
            feats[f"t_{tk}_sratio_z"] = float(np.mean(t_sr_z)) if t_sr_z else math.nan

        if not feat_names:
            feat_names = sorted(feats.keys())
        rows_all.append([feats[k] for k in feat_names])

    X_base = np.asarray(rows_all, dtype=np.float64)
    svd_score = TruncatedSVD(n_components=8, random_state=42).fit_transform(score_resid_mat)
    svd_dur = TruncatedSVD(n_components=5, random_state=42).fit_transform(dur_z_mat)
    svd_onset = TruncatedSVD(n_components=5, random_state=42).fit_transform(onset_z_mat)
    X_full = np.hstack([X_base, svd_score, svd_dur, svd_onset])

    n_tr = len(train_students)
    train_ids = [r["subject_id"] for r in train_students]
    test_ids = [r["subject_id"] for r in test_students]
    X_train, X_test = X_full[:n_tr], X_full[n_tr:]

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    y_train = np.array([label_map[sid] for sid in train_ids], dtype=np.float64)
    groups = np.array([r.get("school_id") or r["subject_id"] for r in train_students])

    print(f"v3 Features: {X_train.shape[1]} | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    models = {
        "ridge": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(0.5, 5.0, 50))),
        ]),
        "bayes": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", BayesianRidge()),
        ]),
        "enet": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", ElasticNetCV(l1_ratio=[0.05, 0.15, 0.3, 0.5, 0.8], alphas=np.logspace(-2, 2, 30), max_iter=5000, random_state=42)),
        ]),
        "svr_rbf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("m", SVR(kernel="rbf", C=8.0, epsilon=1.5, gamma="scale")),
        ]),
        "hgb": lambda: HistGradientBoostingRegressor(
            max_iter=220, learning_rate=0.025, max_depth=3, min_samples_leaf=22, l2_regularization=12.0, random_state=42
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", ExtraTreesRegressor(n_estimators=500, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ]),
        "rf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)),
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

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    oof_kf = {k: np.zeros(len(y_train)) for k in names}
    test_kf = {k: np.zeros(len(test_ids)) for k in names}
    for tr_idx, va_idx in kf.split(X_train, y_train):
        for name in names:
            mdl = models[name]()
            mdl.fit(X_train[tr_idx], y_train[tr_idx])
            oof_kf[name][va_idx] = mdl.predict(X_train[va_idx])
            test_kf[name] += mdl.predict(X_test) / 10.0

    for name in names:
        print(f"  [{name:8s}] GroupKFold R2={r2_score(y_train, oof_gkf[name]):.5f} | 10-Fold R2={r2_score(y_train, oof_kf[name]):.5f}")

    oof_g_mat = np.column_stack([oof_gkf[n] for n in names])
    oof_k_mat = np.column_stack([oof_kf[n] for n in names])
    test_g_mat = np.column_stack([test_gkf[n] for n in names])
    test_k_mat = np.column_stack([test_kf[n] for n in names])

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        return -(0.5 * r2_score(y_train, oof_g_mat @ w) + 0.5 * r2_score(y_train, oof_k_mat @ w))

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)

    g_r2 = r2_score(y_train, oof_g_mat @ w)
    k_r2 = r2_score(y_train, oof_k_mat @ w)
    print(f"  v3 BLEND: GroupKFold R2={g_r2:.5f} | 10-Fold R2={k_r2:.5f} | weights={dict(zip(names, np.round(w, 3)))}")

    # Also evaluate 50/50 blend of v3 + v2 predictions (variance reduction)
    v2_path = data_dir / "submission_v2.csv"
    blend_test = 0.5 * (test_g_mat @ w) + 0.5 * (test_k_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(test_ids, blend_test)}
    out_csv = data_dir / "submission_v3.csv"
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
