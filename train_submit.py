"""
DrivenData x MIT/FSU — Where the Wild Features Are ($50,000 USD)
Rich per-student + per-task behavioral/fluency feature engineering & GroupKFold
stacking ensemble (Ridge + ElasticNet + Huber + HistGradientBoosting + RandomForest).
Outputs verified submission.csv matching submission_format.csv exactly.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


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


def build_feature_table(
    student_rows: List[Dict[str, str]],
    clip_rows: List[Dict[str, str]],
    all_tasks: List[str],
    all_instruments: List[str],
) -> Tuple[List[str], np.ndarray, List[str]]:
    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for c in clip_rows:
        clips_by_subj[c["subject_id"]].append(c)

    feat_names: List[str] = []
    X_rows: List[List[float]] = []
    sids: List[str] = []

    for row in student_rows:
        sid = row["subject_id"]
        sids.append(sid)
        feats: Dict[str, float] = {}

        # 1. Student metadata features
        bt = _safe_float(row.get("blending_theta", ""))
        dt = _safe_float(row.get("deletion_theta", ""))
        st = _safe_float(row.get("sentence_repetition_theta", ""))
        sr = _safe_float(row.get("original_sample_rate", ""))
        thetas = [x for x in (bt, dt, st) if not math.isnan(x)]

        feats["blending_theta"] = bt
        feats["deletion_theta"] = dt
        feats["sentence_repetition_theta"] = st
        feats["theta_mean"] = float(np.mean(thetas)) if thetas else math.nan
        feats["theta_std"] = float(np.std(thetas)) if len(thetas) > 1 else 0.0
        feats["theta_min"] = float(np.min(thetas)) if thetas else math.nan
        feats["theta_max"] = float(np.max(thetas)) if thetas else math.nan
        feats["theta_missing_cnt"] = float(3 - len(thetas))
        feats["bt_plus_dt"] = (bt + dt) if (not math.isnan(bt) and not math.isnan(dt)) else math.nan
        feats["bt_minus_dt"] = (bt - dt) if (not math.isnan(bt) and not math.isnan(dt)) else math.nan
        feats["bt_x_dt"] = (bt * dt) if (not math.isnan(bt) and not math.isnan(dt)) else math.nan
        feats["orig_sr"] = sr

        inst = row.get("instrument", "")
        for iv in all_instruments:
            feats[f"inst_{iv}"] = 1.0 if inst == iv else 0.0

        # 2. Clip-level global fluency / latency / accuracy features
        sclips = clips_by_subj.get(sid, [])
        feats["total_clips"] = float(len(sclips))
        all_durs = [_safe_float(c.get("duration_sec", "")) for c in sclips]
        all_durs = [x for x in all_durs if not math.isnan(x)]
        all_scores = [_safe_float(c.get("item_score", "")) for c in sclips]
        valid_scores = [x for x in all_scores if not math.isnan(x)]

        corr_durs = []
        incorr_durs = []
        dur_per_char = []
        for c in sclips:
            d = _safe_float(c.get("duration_sec", ""))
            sc = _safe_float(c.get("item_score", ""))
            txt = (c.get("expected_text") or "").strip()
            if not math.isnan(d):
                if txt:
                    dur_per_char.append(d / max(len(txt), 1))
                if not math.isnan(sc):
                    if sc >= 0.99:
                        corr_durs.append(d)
                    elif sc <= 0.01:
                        incorr_durs.append(d)

        feats["all_dur_mean"] = float(np.mean(all_durs)) if all_durs else math.nan
        feats["all_dur_std"] = float(np.std(all_durs)) if all_durs else math.nan
        feats["all_dur_median"] = float(np.median(all_durs)) if all_durs else math.nan
        feats["all_dur_q75"] = float(np.percentile(all_durs, 75)) if all_durs else math.nan
        feats["all_dur_q25"] = float(np.percentile(all_durs, 25)) if all_durs else math.nan
        feats["all_dur_sum"] = float(np.sum(all_durs)) if all_durs else 0.0
        feats["all_score_mean"] = float(np.mean(valid_scores)) if valid_scores else math.nan
        feats["all_score_sum"] = float(np.sum(valid_scores)) if valid_scores else 0.0
        feats["all_score_missing_rate"] = (len(sclips) - len(valid_scores)) / max(len(sclips), 1)
        feats["corr_dur_mean"] = float(np.mean(corr_durs)) if corr_durs else math.nan
        feats["corr_dur_median"] = float(np.median(corr_durs)) if corr_durs else math.nan
        feats["incorr_dur_mean"] = float(np.mean(incorr_durs)) if incorr_durs else math.nan
        feats["dur_per_char_mean"] = float(np.mean(dur_per_char)) if dur_per_char else math.nan
        feats["dur_per_char_median"] = float(np.median(dur_per_char)) if dur_per_char else math.nan
        feats["correct_per_sec"] = (
            float(np.sum(valid_scores)) / max(float(np.sum(all_durs)), 1e-3) if all_durs else math.nan
        )

        # 3. Per-task breakdowns
        for tk in all_tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            t_durs = [_safe_float(c.get("duration_sec", "")) for c in tc]
            t_durs = [x for x in t_durs if not math.isnan(x)]
            t_scores = [_safe_float(c.get("item_score", "")) for c in tc]
            t_scores = [x for x in t_scores if not math.isnan(x)]
            t_corr_durs = [
                _safe_float(c.get("duration_sec", ""))
                for c in tc
                if not math.isnan(_safe_float(c.get("duration_sec", "")))
                and _safe_float(c.get("item_score", "")) >= 0.99
            ]
            feats[f"t_{tk}_cnt"] = float(len(tc))
            feats[f"t_{tk}_score_mean"] = float(np.mean(t_scores)) if t_scores else math.nan
            feats[f"t_{tk}_score_sum"] = float(np.sum(t_scores)) if t_scores else 0.0
            feats[f"t_{tk}_dur_mean"] = float(np.mean(t_durs)) if t_durs else math.nan
            feats[f"t_{tk}_dur_median"] = float(np.median(t_durs)) if t_durs else math.nan
            feats[f"t_{tk}_corr_dur_mean"] = float(np.mean(t_corr_durs)) if t_corr_durs else math.nan

        if not feat_names:
            feat_names = sorted(feats.keys())
        X_rows.append([feats[k] for k in feat_names])

    return sids, np.asarray(X_rows, dtype=np.float64), feat_names


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    train_students = load_csv(data_dir / "train_student_metadata.csv")
    test_students = load_csv(data_dir / "test_student_metadata.csv")
    train_clips = load_csv(data_dir / "train_clip_metadata.csv")
    test_clips = load_csv(data_dir / "test_clip_metadata.csv")
    train_labels_rows = load_csv(data_dir / "train_labels.csv")
    sub_fmt_rows = load_csv(data_dir / "submission_format.csv")

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    all_tasks = sorted({c["task"] for c in train_clips + test_clips if c.get("task")})
    all_instruments = sorted({r["instrument"] for r in train_students + test_students if r.get("instrument")})

    train_ids, X_train, feat_names = build_feature_table(train_students, train_clips, all_tasks, all_instruments)
    test_ids, X_test, _ = build_feature_table(test_students, test_clips, all_tasks, all_instruments)

    y_train = np.array([label_map[sid] for sid in train_ids], dtype=np.float64)
    groups = np.array([r.get("school_id") or r["subject_id"] for r in train_students])

    print(f"Features: {X_train.shape[1]} | Train: {X_train.shape[0]} | Test: {X_test.shape[0]} | Tasks: {all_tasks}")

    models = {
        "ridge": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(-1, 4, 40))),
        ]),
        "enet": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.8], alphas=np.logspace(-3, 2, 25), max_iter=5000, random_state=42)),
        ]),
        "huber": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("m", HuberRegressor(alpha=10.0, max_iter=1000)),
        ]),
        "hgb": lambda: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=18, l2_regularization=5.0, random_state=42
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", ExtraTreesRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ]),
    }

    gkf = GroupKFold(n_splits=5)
    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(y_train)) for k in models}
    test_preds: Dict[str, np.ndarray] = {k: np.zeros(len(test_ids)) for k in models}

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups)):
        for name, factory in models.items():
            mdl = factory()
            mdl.fit(X_train[tr_idx], y_train[tr_idx])
            oof_preds[name][va_idx] = mdl.predict(X_train[va_idx])
            test_preds[name] += mdl.predict(X_test) / 5.0

    names = list(models.keys())
    for name in names:
        print(f"  OOF R2 [{name:6s}]: {r2_score(y_train, oof_preds[name]):.5f}")

    # Optimize non-negative convex blend weights on OOF R2
    oof_mat = np.column_stack([oof_preds[n] for n in names])
    test_mat = np.column_stack([test_preds[n] for n in names])

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        return -r2_score(y_train, oof_mat @ w)

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)
    blend_oof = oof_mat @ w
    blend_test = test_mat @ w
    print(f"  BLEND OOF R2: {r2_score(y_train, blend_oof):.5f} | weights={dict(zip(names, np.round(w, 3)))}")

    # Clip gently to observed training range with small margin
    lo, hi = float(np.min(y_train)) - 5.0, float(np.max(y_train)) + 5.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(test_ids, blend_test)}
    out_csv = data_dir / "submission.csv"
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
