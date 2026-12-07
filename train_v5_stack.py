"""
Grandmaster v5 Zero-Leakage Multi-Head Speech Embedding + Regime-Specialist Stack
for DrivenData Where the Wild Features Are ($50,000 USD).

Architecture:
  Level 1A (Speech SSL Heads, fit strictly inside each CV fold):
    - Global Student Non-Blank Speech Embedding RidgeCV (Layers 6 + 9 + 12 = 2,304d)
    - Per-Task Speech Embedding RidgeCV Heads (Blending, Deletion, Sentence Repetition)
    - Supervised PLSRegression(n_components=3) over speech embeddings
  Level 1B (Tabular + CTC Forced-Alignment + Stopping-Rule + Band-Safe Prosody):
    - Global RidgeCV, BayesianRidge, ElasticNetCV, SVR(RBF), LightGBM, XGBoost, ExtraTrees, MLP
    - Instrument-Specialist Models (separate WJ-IV and KTEA-3 RidgeCV + LightGBM specialists!)
  Level 2 (Regime-Aware Regularized Convex Meta-Learner):
    - Optimizes regularized non-negative blend weights jointly across
      50-fold RepeatedKFold (10x5, exact DrivenData reference CV) & 5-fold GroupKFold (school_id).
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import eng_to_ipa
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

from fe_grandmaster import build_intrinsic_features, compute_fold_irt_features, load_csv, _safe_float


def load_rhythm_map(data_dir: Path) -> Optional[Dict[str, Dict[str, float]]]:
    p = data_dir / "rhythm_mfcc_features.csv"
    if not p.exists():
        return None
    out: Dict[str, Dict[str, float]] = {}
    for r in load_csv(p):
        fn = r["filename"]
        out[fn] = {k: _safe_float(v) for k, v in r.items() if k != "filename"}
    return out


def build_rhythm_student_features(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    rhythm_map: Optional[Dict[str, Dict[str, float]]],
) -> np.ndarray:
    """Aggregates voice-conversion-invariant syllabic modulation & 80-5400Hz delta-MFCC velocity."""
    if rhythm_map is None:
        return np.zeros((len(students), 0), dtype=np.float64)
    keys = [
        "mod_hesitation_ratio", "mod_syllabic_ratio", "mod_syll_to_hes_ratio",
        "dmfcc_vel_mean", "dmfcc_vel_p90", "ddmfcc_acc_mean",
        "mel_spec_entropy", "voiced_rms_cv", "max_pause_gap_sec", "mean_burst_dur_sec",
    ]
    rows = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        all_v = defaultdict(list)
        corr_v = defaultdict(list)
        task_syl = defaultdict(list)
        task_vel = defaultdict(list)
        for c in sclips:
            rm = rhythm_map.get(c["filename"])
            if not rm:
                continue
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")
            for k in keys:
                v = rm[k]
                if not math.isnan(v):
                    all_v[k].append(v)
                    if not math.isnan(sc) and sc >= 0.99:
                        corr_v[k].append(v)
            if not math.isnan(sc) and sc >= 0.99:
                task_syl[tk].append(rm["mod_syll_to_hes_ratio"])
                task_vel[tk].append(rm["dmfcc_vel_mean"])

        r_out = []
        for k in keys:
            r_out.append(float(np.mean(all_v[k])) if all_v[k] else math.nan)
            r_out.append(float(np.mean(corr_v[k])) if corr_v[k] else math.nan)
        for tk in ("blending", "deletion", "sentence_repetition"):
            r_out.append(float(np.mean(task_syl[tk])) if task_syl[tk] else math.nan)
            r_out.append(float(np.mean(task_vel[tk])) if task_vel[tk] else math.nan)
        rows.append(r_out)
    return np.asarray(rows, dtype=np.float64)


def load_w2v_artifacts(data_dir: Path):
    clip_csv = data_dir / "w2v_clip_features.csv"
    emb_npz = data_dir / "w2v_student_task_emb.npz"
    if not clip_csv.exists() or not emb_npz.exists():
        return None, None
    asr_map: Dict[str, Dict[str, float]] = {}
    for r in load_csv(clip_csv):
        fn = r["filename"]
        asr_map[fn] = {k: _safe_float(v) for k, v in r.items() if k != "filename"}
    npz = np.load(emb_npz, allow_pickle=True)
    sids = [str(x) for x in npz["subject_ids"]]
    emb_mean = npz["emb_mean"]  # (N, 3, 3, 768)
    emb_cnt = npz["emb_cnt"]    # (N, 3)
    emb_by_sid = {sid: (emb_mean[i], emb_cnt[i]) for i, sid in enumerate(sids)}
    return asr_map, emb_by_sid


def build_extra_ctc_features(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    asr_map: Optional[Dict[str, Dict[str, float]]],
) -> np.ndarray:
    """Extracts deep CTC forced-alignment NLL, phonetic skeleton match & disfluency features."""
    if asr_map is None:
        return np.zeros((len(students), 0), dtype=np.float64)
    rows = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        nll_all, nll_corr, nll_incorr = [], [], []
        ph_all, ph_corr, ph_incorr = [], [], []
        win_corr, win_incorr = [], []
        ent_all, onset_corr, repeats_sum = [], [], 0.0
        empty_cnt = 0

        task_nll = defaultdict(list)
        task_ph = defaultdict(list)

        for c in sclips:
            ar = asr_map.get(c["filename"])
            if not ar:
                continue
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")
            if ar["non_empty"] < 0.5:
                empty_cnt += 1
                continue
            nll = ar["ctc_nll"]
            ph = ar["phonetic_sim"]
            ws = ar["window_sim"]
            nll_all.append(nll)
            ph_all.append(ph)
            ent_all.append(ar["ctc_ent"])
            repeats_sum += ar["word_repeats"]
            task_nll[tk].append(nll)
            task_ph[tk].append(ph)
            if not math.isnan(sc):
                if sc >= 0.99:
                    nll_corr.append(nll)
                    ph_corr.append(ph)
                    win_corr.append(ws)
                    onset_corr.append(ar["ctc_onset_sec"])
                elif sc <= 0.01:
                    nll_incorr.append(nll)
                    ph_incorr.append(ph)
                    win_incorr.append(ws)

        row = [
            empty_cnt / max(len(sclips), 1),
            float(np.mean(nll_all)) if nll_all else math.nan,
            float(np.median(nll_all)) if nll_all else math.nan,
            float(np.mean(nll_corr)) if nll_corr else math.nan,
            float(np.mean(nll_incorr)) if nll_incorr else math.nan,
            float(np.mean(ph_all)) if ph_all else math.nan,
            float(np.mean(ph_corr)) if ph_corr else math.nan,
            float(np.mean(ph_incorr)) if ph_incorr else math.nan,
            float(np.mean(win_corr)) if win_corr else math.nan,
            float(np.mean(win_incorr)) if win_incorr else math.nan,
            float(np.mean(ent_all)) if ent_all else math.nan,
            float(np.median(onset_corr)) if onset_corr else math.nan,
            repeats_sum / max(len(sclips), 1),
        ]
        for tk in ("blending", "deletion", "sentence_repetition"):
            row.append(float(np.mean(task_nll[tk])) if task_nll[tk] else math.nan)
            row.append(float(np.mean(task_ph[tk])) if task_ph[tk] else math.nan)
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def fit_predict_embedding_heads(
    tr_sids: List[str],
    y_tr: np.ndarray,
    eval_sids_list: List[List[str]],
    emb_by_sid: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]],
) -> List[np.ndarray]:
    """
    Fits heavily L2-regularized RidgeCV + PLS heads strictly on `tr_sids` embeddings
    and predicts out-of-fold / test scalars (zero high-dim overfitting!).
    """
    if emb_by_sid is None:
        return [np.zeros((len(sids), 0), dtype=np.float64) for sids in eval_sids_list]

    def _global_vec(sid: str) -> Tuple[np.ndarray, bool]:
        em, cnt = emb_by_sid[sid]  # (3, 3, 768), (3,)
        tot = int(np.sum(cnt))
        if tot == 0:
            return np.zeros((3 * 768,), dtype=np.float64), False
        w = cnt[:, None, None] / float(tot)
        weighted = (em * w).sum(axis=0).reshape(-1)  # (3*768,)
        return weighted, True

    def _task_vec(sid: str, t_idx: int) -> Tuple[np.ndarray, bool]:
        em, cnt = emb_by_sid[sid]
        if cnt[t_idx] <= 0:
            return np.zeros((2 * 768,), dtype=np.float64), False
        # Concatenate Layer 9 (idx 1) + Layer 12 (idx 2)
        return em[t_idx, 1:, :].reshape(-1).astype(np.float64), True

    # 1. Global L6+L9+L12 Ridge + PLS(3)
    Xg_tr = np.array([_global_vec(s)[0] for s in tr_sids])
    mg_tr = np.array([_global_vec(s)[1] for s in tr_sids])
    sc_g = StandardScaler().fit(Xg_tr[mg_tr])
    Zg_tr = sc_g.transform(Xg_tr[mg_tr])
    ridge_g = RidgeCV(alphas=np.logspace(2.0, 5.5, 40)).fit(Zg_tr, y_tr[mg_tr])
    pls_g = PLSRegression(n_components=3).fit(Zg_tr, y_tr[mg_tr])
    y_mean = float(np.mean(y_tr))

    # 2. Per-task L9+L12 Ridge heads
    task_models = []
    for t_i in range(3):
        Xt = np.array([_task_vec(s, t_i)[0] for s in tr_sids])
        mt = np.array([_task_vec(s, t_i)[1] for s in tr_sids])
        if np.sum(mt) >= 40:
            sct = StandardScaler().fit(Xt[mt])
            rt = RidgeCV(alphas=np.logspace(2.0, 5.5, 35)).fit(sct.transform(Xt[mt]), y_tr[mt])
            task_models.append((sct, rt, float(np.mean(y_tr[mt]))))
        else:
            task_models.append(None)

    outs = []
    for sids in eval_sids_list:
        cols = np.zeros((len(sids), 7), dtype=np.float64)
        for i, sid in enumerate(sids):
            vg, ok_g = _global_vec(sid)
            if ok_g:
                zg = sc_g.transform(vg.reshape(1, -1))
                cols[i, 0] = float(ridge_g.predict(zg)[0])
                pls_p = pls_g.predict(zg).ravel()
                cols[i, 1] = float(pls_p[0])
                # Also extract 2 latent PLS components
                t_scores = zg @ pls_g.x_weights_[:, :2]
                cols[i, 2] = float(t_scores[0, 0])
                cols[i, 3] = float(t_scores[0, 1])
            else:
                cols[i, 0] = y_mean
                cols[i, 1] = y_mean
            for t_i in range(3):
                tm = task_models[t_i]
                vt, ok_t = _task_vec(sid, t_i)
                if tm is not None and ok_t:
                    sct, rt, fallback = tm
                    cols[i, 4 + t_i] = float(rt.predict(sct.transform(vt.reshape(1, -1)))[0])
                else:
                    cols[i, 4 + t_i] = cols[i, 0]  # fallback to global speech pred!
        outs.append(cols)
    return outs


def get_base_learners():
    return {
        "ridge": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(0.5, 4.5, 50))),
        ]),
        "bayes": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("m", BayesianRidge()),
        ]),
        "enet": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("m", ElasticNetCV(l1_ratio=[0.05, 0.15, 0.35, 0.6], alphas=np.logspace(-2.5, 2.0, 30), max_iter=6000, random_state=42)),
        ]),
        "svr_rbf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", SVR(kernel="rbf", C=9.0, epsilon=1.2, gamma="scale")),
        ]),
        "huber": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", HuberRegressor(alpha=25.0, max_iter=1500)),
        ]),
        "cat": lambda: CatBoostRegressor(
            iterations=450, learning_rate=0.025, depth=4, l2_leaf_reg=12.0,
            subsample=0.8, random_seed=42, verbose=0, thread_count=4,
        ),
        "lgb": lambda: lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.025, num_leaves=7, max_depth=3,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1, n_jobs=4,
        ),
        "xgb": lambda: xgb.XGBRegressor(
            n_estimators=220, learning_rate=0.025, max_depth=3, min_child_weight=16,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=3.0, reg_lambda=20.0,
            random_state=42, verbosity=0, n_jobs=4,
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("m", ExtraTreesRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=4)),
        ]),
    }


def run_cv_scheme(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    n_repeats: int,
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    y_train: np.ndarray,
    X_intr_tr: np.ndarray,
    X_intr_te: np.ndarray,
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    asr_map: Optional[Dict[str, Dict[str, float]]],
    emb_by_sid: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = get_base_learners()
    all_names = list(learners.keys()) + ["spec_enet", "spec_cat", "spec_lgb"]
    oof_sum = {k: np.zeros(len(y_train)) for k in all_names}
    oof_cnt = np.zeros(len(y_train))
    test_sum = {k: np.zeros(len(test_students)) for k in all_names}
    n_splits_total = len(splits)

    tr_sids_all = [s["subject_id"] for s in train_students]
    te_sids = [s["subject_id"] for s in test_students]
    is_wj4_tr = np.array([1 if s["instrument"] == "wj4" else 0 for s in train_students])
    is_wj4_te = np.array([1 if s["instrument"] == "wj4" else 0 for s in test_students])

    for tr_idx, va_idx in splits:
        fit_st = [train_students[i] for i in tr_idx]
        va_st = [train_students[i] for i in va_idx]

        # 1. Zero-leakage fold-internal IRT + SVD
        irt_tr, irt_va, irt_te = compute_fold_irt_features(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, audio_map, asr_map
        )

        # 2. Zero-leakage fold-internal Speech SSL Embedding Heads
        emb_tr, emb_va, emb_te = fit_predict_embedding_heads(
            [tr_sids_all[i] for i in tr_idx],
            y_train[tr_idx],
            [[tr_sids_all[i] for i in tr_idx], [tr_sids_all[i] for i in va_idx], te_sids],
            emb_by_sid,
        )

        X_tr = np.hstack([X_intr_tr[tr_idx], irt_tr, emb_tr])
        X_va = np.hstack([X_intr_tr[va_idx], irt_va, emb_va])
        X_te = np.hstack([X_intr_te, irt_te, emb_te])
        y_tr = y_train[tr_idx]

        oof_cnt[va_idx] += 1.0
        for name, factory in learners.items():
            mdl = factory()
            mdl.fit(X_tr, y_tr)
            oof_sum[name][va_idx] += mdl.predict(X_va)
            test_sum[name] += mdl.predict(X_te) / n_splits_total

        # Regime-Specialist Models (fit separately on WJ4 vs KTEA3 inside fold!)
        va_pred_se = np.zeros(len(va_idx))
        te_pred_se = np.zeros(len(test_students))
        va_pred_sc = np.zeros(len(va_idx))
        te_pred_sc = np.zeros(len(test_students))
        va_pred_sl = np.zeros(len(va_idx))
        te_pred_sl = np.zeros(len(test_students))

        for reg_val in (0, 1):
            m_tr = is_wj4_tr[tr_idx] == reg_val
            m_va = is_wj4_tr[va_idx] == reg_val
            m_te = is_wj4_te == reg_val
            se_mdl = learners["enet"]()
            se_mdl.fit(X_tr[m_tr], y_tr[m_tr])
            sc_mdl = learners["cat"]()
            sc_mdl.fit(X_tr[m_tr], y_tr[m_tr])
            sl_mdl = learners["lgb"]()
            sl_mdl.fit(X_tr[m_tr], y_tr[m_tr])
            if np.any(m_va):
                va_pred_se[m_va] = se_mdl.predict(X_va[m_va])
                va_pred_sc[m_va] = sc_mdl.predict(X_va[m_va])
                va_pred_sl[m_va] = sl_mdl.predict(X_va[m_va])
            if np.any(m_te):
                te_pred_se[m_te] = se_mdl.predict(X_te[m_te])
                te_pred_sc[m_te] = sc_mdl.predict(X_te[m_te])
                te_pred_sl[m_te] = sl_mdl.predict(X_te[m_te])

        oof_sum["spec_enet"][va_idx] += va_pred_se
        test_sum["spec_enet"] += te_pred_se / n_splits_total
        oof_sum["spec_cat"][va_idx] += va_pred_sc
        test_sum["spec_cat"] += te_pred_sc / n_splits_total
        oof_sum["spec_lgb"][va_idx] += va_pred_sl
        test_sum["spec_lgb"] += te_pred_sl / n_splits_total

    oof_avg = {k: oof_sum[k] / np.maximum(oof_cnt, 1.0) for k in all_names}
    return oof_avg, test_sum


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    train_students = load_csv(data_dir / "train_student_metadata.csv")
    test_students = load_csv(data_dir / "test_student_metadata.csv")
    train_clips = load_csv(data_dir / "train_clip_metadata.csv")
    test_clips = load_csv(data_dir / "test_clip_metadata.csv")
    train_labels_rows = load_csv(data_dir / "train_labels.csv")
    sub_fmt_rows = load_csv(data_dir / "submission_format.csv")

    audio_map = {}
    for r in load_csv(data_dir / "audio_features.csv"):
        audio_map[r["filename"]] = {k: _safe_float(v) for k, v in r.items() if k != "filename"}

    asr_map, emb_by_sid = load_w2v_artifacts(data_dir)
    rhythm_map = load_rhythm_map(data_dir)
    print(f"W2V Loaded: {asr_map is not None} | Emb Loaded: {emb_by_sid is not None} | Rhythm Loaded: {rhythm_map is not None}")

    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    unique_texts = set()
    for c in train_clips + test_clips:
        clips_by_subj[c["subject_id"]].append(c)
        unique_texts.add((c.get("expected_text") or "").strip())

    ipa_len_map = {
        t: len(eng_to_ipa.convert(t, stress_marks=False, keep_punct=False).replace(" ", ""))
        for t in unique_texts if t
    }

    X_i_tr, intr_names = build_intrinsic_features(train_students, clips_by_subj, audio_map, asr_map, ipa_len_map)
    X_i_te, _ = build_intrinsic_features(test_students, clips_by_subj, audio_map, asr_map, ipa_len_map)
    X_r_tr = build_rhythm_student_features(train_students, clips_by_subj, rhythm_map)
    X_r_te = build_rhythm_student_features(test_students, clips_by_subj, rhythm_map)
    X_c_tr = build_extra_ctc_features(train_students, clips_by_subj, asr_map)
    X_c_te = build_extra_ctc_features(test_students, clips_by_subj, asr_map)

    X_intr_tr = np.hstack([X_i_tr, X_r_tr, X_c_tr])
    X_intr_te = np.hstack([X_i_te, X_r_te, X_c_te])

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    y_train = np.array([label_map[s["subject_id"]] for s in train_students], dtype=np.float64)
    groups = np.array([s.get("school_id") or s["subject_id"] for s in train_students])

    print(f"Intrinsic+CTC cols: {X_intr_tr.shape[1]} (+22 fold-IRT + 7 fold-Emb = {X_intr_tr.shape[1]+29} total)")

    # 1. DrivenData Official Reference CV: RepeatedKFold(5, n_repeats=5) = 25 folds
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    rkf_splits = list(rkf.split(X_intr_tr, y_train))
    oof_rkf, te_rkf = run_cv_scheme(
        rkf_splits, 5, train_students, test_students, y_train,
        X_intr_tr, X_intr_te, clips_by_subj, audio_map, asr_map, emb_by_sid
    )

    # 2. Unseen-School GroupKFold(5)
    gkf = GroupKFold(n_splits=5)
    gkf_splits = list(gkf.split(X_intr_tr, y_train, groups))
    oof_gkf, te_gkf = run_cv_scheme(
        gkf_splits, 1, train_students, test_students, y_train,
        X_intr_tr, X_intr_te, clips_by_subj, audio_map, asr_map, emb_by_sid
    )

    names = list(oof_rkf.keys())
    for n in names:
        print(f"  [{n:10s}] GroupKFold R2={r2_score(y_train, oof_gkf[n]):.5f} | 5x5-RKF R2={r2_score(y_train, oof_rkf[n]):.5f}")

    oof_g_mat = np.column_stack([oof_gkf[n] for n in names])
    oof_r_mat = np.column_stack([oof_rkf[n] for n in names])
    te_g_mat = np.column_stack([te_gkf[n] for n in names])
    te_r_mat = np.column_stack([te_rkf[n] for n in names])

    # Regularized convex blend optimization (L2 penalty prevents overfitting single model)
    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        r2_g = r2_score(y_train, oof_g_mat @ w)
        r2_r = r2_score(y_train, oof_r_mat @ w)
        l2_pen = 0.008 * float(np.sum((w - 1.0 / len(names)) ** 2))
        return -(0.50 * r2_g + 0.50 * r2_r) + l2_pen

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)

    print(f"  >>> v5 STACK BLEND: GroupKFold R2={r2_score(y_train, oof_g_mat @ w):.5f} | 5x5-RKF R2={r2_score(y_train, oof_r_mat @ w):.5f}")
    print(f"  >>> Weights: {dict(zip(names, np.round(w, 3)))}")

    blend_test = 0.40 * (te_g_mat @ w) + 0.60 * (te_r_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    te_sids = [s["subject_id"] for s in test_students]
    pred_by_sid = {sid: float(p) for sid, p in zip(te_sids, blend_test)}
    tag = "v5_w2v" if asr_map is not None else "v5_now2v"
    out_csv = data_dir / f"submission_{tag}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "outcome_score"])
        for row in sub_fmt_rows:
            sid = row["subject_id"]
            writer.writerow([sid, f"{pred_by_sid[sid]:.4f}"])
    print(f"WROTE {out_csv} (mean={np.mean(blend_test):.2f}, std={np.std(blend_test):.2f})")


if __name__ == "__main__":
    main()
