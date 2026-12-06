"""
DrivenData x MIT/FSU — Where the Wild Features Are ($50,000 USD)
v2 Pipeline:
  1. Item-Response-Theory (IRT) item-difficulty weighted scores & residuals across 172 shared items
  2. Per-item log-duration z-scores (isolates true student hesitation/automaticity from item length)
  3. TruncatedSVD latent fluency factors over the Student x Item score & latency matrices
  4. Per-instrument (ktea3 vs wj4) interaction features & IterativeImputer for missing thetas
  5. Convex OOF-optimized ensemble (RidgeCV + ElasticNetCV + BayesianRidge + SVR(RBF) + HGB + ExtraTrees)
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
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR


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


def compute_item_stats(all_clips: List[Dict[str, str]]) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Unsupervised per-item statistics across all students (zero target leakage)."""
    scores_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    logdur_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    for c in all_clips:
        key = (c.get("task", ""), (c.get("expected_text") or "").strip())
        sc = _safe_float(c.get("item_score", ""))
        dur = _safe_float(c.get("duration_sec", ""))
        if not math.isnan(sc):
            scores_by_item[key].append(sc)
        if not math.isnan(dur) and dur > 0:
            logdur_by_item[key].append(math.log1p(dur))

    stats: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key in set(scores_by_item.keys()) | set(logdur_by_item.keys()):
        scs = scores_by_item.get(key, [])
        lds = logdur_by_item.get(key, [])
        mean_sc = float(np.mean(scs)) if scs else 0.5
        mean_ld = float(np.mean(lds)) if lds else 1.0
        std_ld = float(np.std(lds)) if len(lds) > 2 else 0.35
        stats[key] = {
            "mean_score": mean_sc,
            "difficulty": 1.0 - mean_sc,
            "mean_logdur": mean_ld,
            "std_logdur": max(std_ld, 0.12),
            "count": float(max(len(scs), len(lds))),
        }
    return stats


def build_features(
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    train_clips: List[Dict[str, str]],
    test_clips: List[Dict[str, str]],
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, List[str]]:
    all_students = train_students + test_students
    all_clips = train_clips + test_clips
    all_tasks = sorted({c["task"] for c in all_clips if c.get("task")})
    all_instruments = sorted({r["instrument"] for r in all_students if r.get("instrument")})
    item_stats = compute_item_stats(all_clips)

    # Shared items appearing >= 15 times for clean Student x Item latent factor SVD
    shared_items = sorted([k for k, st in item_stats.items() if st["count"] >= 15])
    item_to_idx = {k: i for i, k in enumerate(shared_items)}

    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for c in all_clips:
        clips_by_subj[c["subject_id"]].append(c)

    n_all = len(all_students)
    n_items = len(shared_items)
    score_resid_mat = np.zeros((n_all, n_items), dtype=np.float64)
    dur_z_mat = np.zeros((n_all, n_items), dtype=np.float64)

    feat_names: List[str] = []
    rows_all: List[List[float]] = []

    for row_i, row in enumerate(all_students):
        sid = row["subject_id"]
        feats: Dict[str, float] = {}

        # 1. Student metadata + instrument interactions
        bt = _safe_float(row.get("blending_theta", ""))
        dt = _safe_float(row.get("deletion_theta", ""))
        st = _safe_float(row.get("sentence_repetition_theta", ""))
        thetas = [x for x in (bt, dt, st) if not math.isnan(x)]
        is_ktea3 = 1.0 if row.get("instrument") == "ktea3" else 0.0

        feats["blending_theta"] = bt
        feats["deletion_theta"] = dt
        feats["sentence_repetition_theta"] = st
        feats["has_bt"] = 0.0 if math.isnan(bt) else 1.0
        feats["has_dt"] = 0.0 if math.isnan(dt) else 1.0
        feats["has_st"] = 0.0 if math.isnan(st) else 1.0
        t_mean = float(np.mean(thetas)) if thetas else math.nan
        feats["theta_mean"] = t_mean
        feats["theta_std"] = float(np.std(thetas)) if len(thetas) > 1 else 0.0
        feats["theta_min"] = float(np.min(thetas)) if thetas else math.nan
        feats["theta_max"] = float(np.max(thetas)) if thetas else math.nan
        feats["theta_weighted"] = (
            (0.45 * (bt if not math.isnan(bt) else t_mean)
             + 0.35 * (dt if not math.isnan(dt) else t_mean)
             + 0.20 * (st if not math.isnan(st) else t_mean))
            if not math.isnan(t_mean) else math.nan
        )
        feats["is_ktea3"] = is_ktea3
        feats["ktea3_x_theta"] = is_ktea3 * t_mean if not math.isnan(t_mean) else math.nan
        feats["ktea3_x_bt"] = is_ktea3 * bt if not math.isnan(bt) else math.nan
        feats["ktea3_x_dt"] = is_ktea3 * dt if not math.isnan(dt) else math.nan
        feats["bt_plus_dt"] = (bt + dt) if (not math.isnan(bt) and not math.isnan(dt)) else math.nan
        feats["bt_minus_dt"] = (bt - dt) if (not math.isnan(bt) and not math.isnan(dt)) else math.nan

        for iv in all_instruments:
            feats[f"inst_{iv}"] = 1.0 if row.get("instrument") == iv else 0.0

        # 2. Item-normalized IRT & latency features
        sclips = clips_by_subj.get(sid, [])
        feats["total_clips"] = float(len(sclips))

        irt_resids = []
        diff_weighted_scores = []
        all_dur_z = []
        corr_dur_z = []
        incorr_dur_z = []
        hard_corr_dur_z = []
        fast_correct_cnt = 0
        slow_correct_cnt = 0
        valid_score_cnt = 0

        for c in sclips:
            key = (c.get("task", ""), (c.get("expected_text") or "").strip())
            ist = item_stats.get(key)
            sc = _safe_float(c.get("item_score", ""))
            dur = _safe_float(c.get("duration_sec", ""))
            if not ist:
                continue

            if not math.isnan(sc):
                valid_score_cnt += 1
                resid = sc - ist["mean_score"]
                irt_resids.append(resid)
                diff_weighted_scores.append(sc * (0.25 + ist["difficulty"]))
                if key in item_to_idx:
                    score_resid_mat[row_i, item_to_idx[key]] = resid

            if not math.isnan(dur) and dur > 0:
                dz = (math.log1p(dur) - ist["mean_logdur"]) / ist["std_logdur"]
                dz = max(-4.0, min(4.0, dz))
                all_dur_z.append(dz)
                if key in item_to_idx:
                    dur_z_mat[row_i, item_to_idx[key]] = dz
                if not math.isnan(sc):
                    if sc >= 0.99:
                        corr_dur_z.append(dz)
                        if dz < -0.25:
                            fast_correct_cnt += 1
                        elif dz > 0.5:
                            slow_correct_cnt += 1
                        if ist["difficulty"] >= 0.30:
                            hard_corr_dur_z.append(dz)
                    elif sc <= 0.01:
                        incorr_dur_z.append(dz)

        feats["irt_resid_mean"] = float(np.mean(irt_resids)) if irt_resids else math.nan
        feats["irt_resid_sum"] = float(np.sum(irt_resids)) if irt_resids else 0.0
        feats["irt_resid_std"] = float(np.std(irt_resids)) if len(irt_resids) > 1 else math.nan
        feats["diff_weighted_mean"] = float(np.mean(diff_weighted_scores)) if diff_weighted_scores else math.nan
        feats["diff_weighted_sum"] = float(np.sum(diff_weighted_scores)) if diff_weighted_scores else 0.0
        feats["dur_z_mean"] = float(np.mean(all_dur_z)) if all_dur_z else math.nan
        feats["dur_z_median"] = float(np.median(all_dur_z)) if all_dur_z else math.nan
        feats["dur_z_std"] = float(np.std(all_dur_z)) if len(all_dur_z) > 1 else math.nan
        feats["corr_dur_z_mean"] = float(np.mean(corr_dur_z)) if corr_dur_z else math.nan
        feats["corr_dur_z_median"] = float(np.median(corr_dur_z)) if corr_dur_z else math.nan
        feats["hard_corr_dur_z_mean"] = float(np.mean(hard_corr_dur_z)) if hard_corr_dur_z else math.nan
        feats["incorr_dur_z_mean"] = float(np.mean(incorr_dur_z)) if incorr_dur_z else math.nan
        feats["fast_correct_rate"] = fast_correct_cnt / max(valid_score_cnt, 1)
        feats["slow_correct_rate"] = slow_correct_cnt / max(valid_score_cnt, 1)
        feats["fluency_index"] = (
            feats["irt_resid_mean"] - 0.15 * feats["corr_dur_z_mean"]
            if (not math.isnan(feats["irt_resid_mean"]) and not math.isnan(feats["corr_dur_z_mean"]))
            else math.nan
        )

        # 3. Per-task IRT & latency breakdowns
        for tk in all_tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            t_res = []
            t_dz = []
            t_corr_dz = []
            for c in tc:
                key = (tk, (c.get("expected_text") or "").strip())
                ist = item_stats.get(key)
                if not ist:
                    continue
                sc = _safe_float(c.get("item_score", ""))
                dur = _safe_float(c.get("duration_sec", ""))
                if not math.isnan(sc):
                    t_res.append(sc - ist["mean_score"])
                if not math.isnan(dur) and dur > 0:
                    dz = max(-4.0, min(4.0, (math.log1p(dur) - ist["mean_logdur"]) / ist["std_logdur"]))
                    t_dz.append(dz)
                    if not math.isnan(sc) and sc >= 0.99:
                        t_corr_dz.append(dz)
            feats[f"t_{tk}_cnt"] = float(len(tc))
            feats[f"t_{tk}_irt_mean"] = float(np.mean(t_res)) if t_res else math.nan
            feats[f"t_{tk}_irt_sum"] = float(np.sum(t_res)) if t_res else 0.0
            feats[f"t_{tk}_dz_mean"] = float(np.mean(t_dz)) if t_dz else math.nan
            feats[f"t_{tk}_corr_dz_mean"] = float(np.mean(t_corr_dz)) if t_corr_dz else math.nan

        if not feat_names:
            feat_names = sorted(feats.keys())
        rows_all.append([feats[k] for k in feat_names])

    X_base = np.asarray(rows_all, dtype=np.float64)

    # 4. Unsupervised SVD over Student x Item residual & latency matrices
    svd_score = TruncatedSVD(n_components=8, random_state=42).fit_transform(score_resid_mat)
    svd_dur = TruncatedSVD(n_components=6, random_state=42).fit_transform(dur_z_mat)
    X_full = np.hstack([X_base, svd_score, svd_dur])
    feat_names = feat_names + [f"svd_sc_{i}" for i in range(8)] + [f"svd_dur_{i}" for i in range(6)]

    n_tr = len(train_students)
    train_ids = [r["subject_id"] for r in train_students]
    test_ids = [r["subject_id"] for r in test_students]
    return train_ids, test_ids, X_full[:n_tr], X_full[n_tr:], feat_names


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    train_students = load_csv(data_dir / "train_student_metadata.csv")
    test_students = load_csv(data_dir / "test_student_metadata.csv")
    train_clips = load_csv(data_dir / "train_clip_metadata.csv")
    test_clips = load_csv(data_dir / "test_clip_metadata.csv")
    train_labels_rows = load_csv(data_dir / "train_labels.csv")
    sub_fmt_rows = load_csv(data_dir / "submission_format.csv")

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    train_ids, test_ids, X_train, X_test, feat_names = build_features(
        train_students, test_students, train_clips, test_clips
    )
    y_train = np.array([label_map[sid] for sid in train_ids], dtype=np.float64)
    groups = np.array([r.get("school_id") or r["subject_id"] for r in train_students])

    print(f"v2 Features: {X_train.shape[1]} | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    models = {
        "ridge_it": lambda: Pipeline([
            ("imp", IterativeImputer(random_state=42, max_iter=10)),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(0, 4.5, 50))),
        ]),
        "bayes": lambda: Pipeline([
            ("imp", IterativeImputer(random_state=42, max_iter=10)),
            ("sc", StandardScaler()),
            ("m", BayesianRidge()),
        ]),
        "enet": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", ElasticNetCV(l1_ratio=[0.05, 0.15, 0.3, 0.5, 0.8], alphas=np.logspace(-2.5, 2, 30), max_iter=5000, random_state=42)),
        ]),
        "svr_rbf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("m", SVR(kernel="rbf", C=8.0, epsilon=1.5, gamma="scale")),
        ]),
        "hgb": lambda: HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.025, max_depth=3, min_samples_leaf=22, l2_regularization=10.0, random_state=42
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", ExtraTreesRegressor(n_estimators=400, max_depth=7, min_samples_leaf=6, random_state=42, n_jobs=-1)),
        ]),
    }

    names = list(models.keys())

    # 1. Honest GroupKFold(5) by school_id for OOF model weighting
    gkf = GroupKFold(n_splits=5)
    oof_gkf = {k: np.zeros(len(y_train)) for k in names}
    test_gkf = {k: np.zeros(len(test_ids)) for k in names}
    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        for name in names:
            mdl = models[name]()
            mdl.fit(X_train[tr_idx], y_train[tr_idx])
            oof_gkf[name][va_idx] = mdl.predict(X_train[va_idx])
            test_gkf[name] += mdl.predict(X_test) / 5.0

    # 2. 10-fold KFold for lower-variance test predictions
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

    # Optimize convex weights jointly on GroupKFold + 10-Fold R2 (prevents overfitting single split)
    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        return -(0.5 * r2_score(y_train, oof_g_mat @ w) + 0.5 * r2_score(y_train, oof_k_mat @ w))

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)

    g_r2 = r2_score(y_train, oof_g_mat @ w)
    k_r2 = r2_score(y_train, oof_k_mat @ w)
    print(f"  v2 BLEND: GroupKFold R2={g_r2:.5f} | 10-Fold R2={k_r2:.5f} | weights={dict(zip(names, np.round(w, 3)))}")

    # Blend 50% GroupKFold test + 50% 10-Fold test predictions
    blend_test = 0.5 * (test_g_mat @ w) + 0.5 * (test_k_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(test_ids, blend_test)}
    out_csv = data_dir / "submission_v2.csv"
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
