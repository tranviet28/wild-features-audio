"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v8 4-View Super-Omni Grandmaster Ensemble.

Combines ALL FOUR verified zero-leakage views into one unified out-of-fold Super-Ensemble
(and caches OOF + Test predictions to `data/v8_super_oof_cache.npz` for instant future stacking!):

  View A (Proven v6 Compact 104-col GBDT & Wav2Vec2 Stack — strong 5x5-RKF = 0.2524 -> Live LB 0.3573):
    - `v6_bayes`, `v6_lgb`, `v6_xgb`, `v6_w2v_resid` (zero feature dilution for depth-3 trees!)
  View B (v7 Compact Psychometric & Dual-ASR Continuous 2PL-IRT Core — 53 cols):
    - Instrument Rank-Gauss & Winsorized Z-scores (unifying WJ4 +-5.0 & KTEA3 EAP scales)
    - Instrument x Missingness & Floor-Clamp (-3.0/-5.0) x Dual-ASR Partial-Credit Unclamping
    - Continuous Partial-Credit MAP 2PL-IRT (`0.62 * Pasketti_Child_IPA + 0.38 * Wav2Vec2_CTC`)
  View C (v7 Surgical Dual-ASR + Top-8 Orthogonal Pasketti Child Biomarkers — record GroupKFold = 0.2078!):
    - `v7_bayes` (single-model GroupKFold = 0.1996!), `v7_ridge`, `v7_huber`, `v7_xgb`, `v7_cat`
  View D (10,496-dim Fused [Wav2Vec2 + Pasketti Child WavLM] Speech Manifold + Skew-Aware Log-Target Branch):
    - `v8_pure_audio_10k` (zero-metadata 10,496d eigen-RidgeCV: GroupKFold = 0.1379, 5x5-RKF = 0.1740)
    - `v8_fused_resid_boost` (true inner-OOF tabular residual + damped 10,496d child-speech manifold)
    - `v8_log_target_lgb` & `v8_log_target_bayes` (trained on `log(y)` with bias-corrected `exp(mu + 0.5*var)`
      to capture multiplicative right-tail `64..148` psychometric score scaling!)
"""
from __future__ import annotations

import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import eng_to_ipa
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from train_v6_surgical import build_surgical_student_table
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners
from train_v7_pasketti import fit_apply_dual_asr_psychometrics


def run_super_omni_cv(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    is_grouped: bool,
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    y_train: np.ndarray,
    X_v6_tr: np.ndarray,
    X_v6_te: np.ndarray,
    X_p8_tr: np.ndarray,
    X_p8_te: np.ndarray,
    Ew_tr: np.ndarray,
    Ew_te: np.ndarray,
    Ef_tr: np.ndarray,
    Ef_te: np.ndarray,
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = make_learners()
    model_names = [
        # View A: Compact v6 104-col GBDT & Linear (excels on 5x5-RKF!)
        "vA_v6_bayes", "vA_v6_ridge", "vA_v6_lgb", "vA_v6_xgb", "vA_v6_cat", "vA_v6_spec_lgb",
        # View B: Compact 53-col Dual-ASR 2PL-IRT Core + Cosine KNN Neighborhood
        "vB_core_bayes", "vB_core_ridge", "vB_core_knn",
        # View C: Surgical v7 (v6 + Top8 Pasketti + Dual-ASR 2PL-IRT + Fused 10.5k Emb — excels on GroupKFold!)
        "vC_v7_bayes", "vC_v7_ridge", "vC_v7_huber", "vC_v7_lgb", "vC_v7_xgb",
        # View D: Pure 10,496d Neural Speech Manifold + True-OOF Residual Booster + Skew-Aware Log-Target Models
        "vD_pure_audio_10k", "vD_fused_resid60", "vD_w2v_pask_blend_resid", "vD_log_lgb", "vD_log_bayes",
    ]
    oof_sum = {k: np.zeros(len(y_train)) for k in model_names}
    oof_cnt = np.zeros(len(y_train))
    test_sum = {k: np.zeros(len(test_students)) for k in model_names}
    n_tot = len(splits)

    is_wj4_tr = np.array([1 if s["instrument"] == "wj4" else 0 for s in train_students])
    is_wj4_te = np.array([1 if s["instrument"] == "wj4" else 0 for s in test_students])

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        fit_st = [train_students[i] for i in tr_idx]
        va_st = [train_students[i] for i in va_idx]
        y_tr = y_train[tr_idx]
        logy_tr = np.log(np.maximum(y_tr, 30.0))

        # Fold-internal IRT (29 cols) + Dual-ASR Psychometrics (25 cols)
        irt_tr, irt_va, irt_te = compute_fold_irt_features(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, audio_map, None
        )
        cal_tr, cal_va, cal_te = fit_apply_dual_asr_psychometrics(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, w2v_map, pask_map
        )

        if is_grouped:
            in_g = np.array([s.get("school_id") or s["subject_id"] for s in fit_st])
            inner_splits = list(GroupKFold(n_splits=4).split(Ef_tr[tr_idx], y_tr, in_g))
        else:
            inner_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fold_i).split(Ef_tr[tr_idx]))

        # Matched-CV nested OOF for BOTH v6 Wav2Vec2 (2304d) AND v7 Fused W2V+Pasketti (10496d)
        mw_full = RidgeCV(alphas=np.logspace(0.5, 4.5, 35), gcv_mode="eigen").fit(Ew_tr[tr_idx], y_tr)
        mf_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ef_tr[tr_idx], y_tr)
        ew_va, ew_te = mw_full.predict(Ew_tr[va_idx]), mw_full.predict(Ew_te)
        ef_va, ef_te = mf_full.predict(Ef_tr[va_idx]), mf_full.predict(Ef_te)

        ew_oof = np.zeros(len(tr_idx))
        ef_oof = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            ew_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 4.5, 25), gcv_mode="eigen").fit(
                Ew_tr[tr_idx][itr], y_tr[itr]
            ).predict(Ew_tr[tr_idx][iva])
            ef_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 30), gcv_mode="eigen").fit(
                Ef_tr[tr_idx][itr], y_tr[itr]
            ).predict(Ef_tr[tr_idx][iva])

        # ==================== VIEW A: Compact v6 (104 cols, upgrade emb scalar to fused 10.5k!) ====================
        # Note: keeping exact 104 compact columns while upgrading the 1 speech scalar from W2V-only to Fused W2V+Pasketti!
        XA_tr = np.hstack([X_v6_tr[tr_idx], irt_tr, ef_oof[:, None]])
        XA_va = np.hstack([X_v6_tr[va_idx], irt_va, ef_va[:, None]])
        XA_te = np.hstack([X_v6_te, irt_te, ef_te[:, None]])

        vA_va: Dict[str, np.ndarray] = {}
        vA_te: Dict[str, np.ndarray] = {}
        for k_out, k_lrn in (
            ("vA_v6_bayes", "bayes"), ("vA_v6_ridge", "ridge"),
            ("vA_v6_lgb", "lgb"), ("vA_v6_xgb", "xgb"), ("vA_v6_cat", "cat"),
        ):
            mA = learners[k_lrn]().fit(XA_tr, y_tr)
            vp, tp = mA.predict(XA_va), mA.predict(XA_te)
            oof_sum[k_out][va_idx] += vp
            test_sum[k_out] += tp / n_tot
            vA_va[k_lrn] = vp
            vA_te[k_lrn] = tp

        vp_sp, tp_sp = np.zeros(len(va_idx)), np.zeros(len(test_students))
        for rv in (0, 1):
            mtr, mva, mte = (is_wj4_tr[tr_idx] == rv), (is_wj4_tr[va_idx] == rv), (is_wj4_te == rv)
            sm = learners["lgb"]().fit(XA_tr[mtr], y_tr[mtr])
            if np.any(mva):
                vp_sp[mva] = sm.predict(XA_va[mva])
            if np.any(mte):
                tp_sp[mte] = sm.predict(XA_te[mte])
        oof_sum["vA_v6_spec_lgb"][va_idx] += vp_sp
        test_sum["vA_v6_spec_lgb"] += tp_sp / n_tot

        # ==================== VIEW B: Compact 53-col Dual-ASR 2PL-IRT Core + Cosine KNN ====================
        XB_tr = np.hstack([irt_tr[:, :19], cal_tr, X_p8_tr[tr_idx], ef_oof[:, None]])
        XB_va = np.hstack([irt_va[:, :19], cal_va, X_p8_tr[va_idx], ef_va[:, None]])
        XB_te = np.hstack([irt_te[:, :19], cal_te, X_p8_te, ef_te[:, None]])

        for k_out, k_lrn in (("vB_core_bayes", "bayes"), ("vB_core_ridge", "ridge")):
            mB = learners[k_lrn]().fit(XB_tr, y_tr)
            oof_sum[k_out][va_idx] += mB.predict(XB_va)
            test_sum[k_out] += mB.predict(XB_te) / n_tot

        knn_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=28, weights="distance", metric="cosine")),
        ]).fit(XB_tr, y_tr)
        oof_sum["vB_core_knn"][va_idx] += knn_pipe.predict(XB_va)
        test_sum["vB_core_knn"] += knn_pipe.predict(XB_te) / n_tot

        # ==================== VIEW C: Surgical v7 Full Dual-ASR + Top-8 Pasketti ====================
        XC_noemb_tr = np.hstack([X_v6_tr[tr_idx], X_p8_tr[tr_idx], irt_tr, cal_tr])
        XC_noemb_va = np.hstack([X_v6_tr[va_idx], X_p8_tr[va_idx], irt_va, cal_va])
        XC_noemb_te = np.hstack([X_v6_te, X_p8_te, irt_te, cal_te])

        XC_tr = np.hstack([XC_noemb_tr, ef_oof[:, None]])
        XC_va = np.hstack([XC_noemb_va, ef_va[:, None]])
        XC_te = np.hstack([XC_noemb_te, ef_te[:, None]])

        vC_va: Dict[str, np.ndarray] = {}
        vC_te: Dict[str, np.ndarray] = {}
        for k_out, k_lrn in (
            ("vC_v7_bayes", "bayes"), ("vC_v7_ridge", "ridge"),
            ("vC_v7_huber", "huber"), ("vC_v7_lgb", "lgb"), ("vC_v7_xgb", "xgb"),
        ):
            mC = learners[k_lrn]().fit(XC_tr, y_tr)
            vp, tp = mC.predict(XC_va), mC.predict(XC_te)
            oof_sum[k_out][va_idx] += vp
            test_sum[k_out] += tp / n_tot
            vC_va[k_lrn] = vp
            vC_te[k_lrn] = tp

        # ==================== VIEW D: Pure 10.5k Audio + Residual Boosters + Log-Target ====================
        oof_sum["vD_pure_audio_10k"][va_idx] += ef_va
        test_sum["vD_pure_audio_10k"] += ef_te / n_tot

        # Unbiased inner-OOF no-emb tabular anchor
        X_base_noemb_tr = np.hstack([X_v6_tr[tr_idx], X_p8_tr[tr_idx], irt_tr, cal_tr])
        X_base_noemb_va = np.hstack([X_v6_tr[va_idx], X_p8_tr[va_idx], irt_va, cal_va])
        X_base_noemb_te = np.hstack([X_v6_te, X_p8_te, irt_te, cal_te])

        inner_tab_oof = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            ib = learners["bayes"]().fit(X_base_noemb_tr[itr], y_tr[itr])
            il = learners["lgb"]().fit(X_base_noemb_tr[itr], y_tr[itr])
            inner_tab_oof[iva] = 0.50 * ib.predict(X_base_noemb_tr[iva]) + 0.50 * il.predict(X_base_noemb_tr[iva])

        true_resid_tr = y_tr - inner_tab_oof
        res_f = RidgeCV(alphas=np.logspace(1.0, 5.5, 40), gcv_mode="eigen").fit(Ef_tr[tr_idx], true_resid_tr)
        res_w = RidgeCV(alphas=np.logspace(1.0, 5.0, 35), gcv_mode="eigen").fit(Ew_tr[tr_idx], true_resid_tr)

        mb_no = learners["bayes"]().fit(X_base_noemb_tr, y_tr)
        ml_no = learners["lgb"]().fit(X_base_noemb_tr, y_tr)
        anch_va = 0.45 * mb_no.predict(X_base_noemb_va) + 0.35 * vA_va["lgb"] + 0.20 * vA_va["xgb"]
        anch_te = 0.45 * mb_no.predict(X_base_noemb_te) + 0.35 * vA_te["lgb"] + 0.20 * vA_te["xgb"]

        rf_va, rf_te = res_f.predict(Ef_tr[va_idx]), res_f.predict(Ef_te)
        rw_va, rw_te = res_w.predict(Ew_tr[va_idx]), res_w.predict(Ew_te)

        oof_sum["vD_fused_resid60"][va_idx] += anch_va + 0.60 * rf_va
        test_sum["vD_fused_resid60"] += (anch_te + 0.60 * rf_te) / n_tot

        oof_sum["vD_w2v_pask_blend_resid"][va_idx] += anch_va + 0.42 * rf_va + 0.22 * rw_va
        test_sum["vD_w2v_pask_blend_resid"] += (anch_te + 0.42 * rf_te + 0.22 * rw_te) / n_tot

        # Skew-Aware Log-Target Models (with log-normal Smearing / Duan's retransformation correction!)
        m_log_l = learners["lgb"]().fit(XA_tr, logy_tr)
        smear_l = float(np.mean(np.exp(logy_tr - m_log_l.predict(XA_tr))))
        oof_sum["vD_log_lgb"][va_idx] += np.exp(m_log_l.predict(XA_va)) * smear_l
        test_sum["vD_log_lgb"] += (np.exp(m_log_l.predict(XA_te)) * smear_l) / n_tot

        m_log_b = learners["bayes"]().fit(XC_tr, logy_tr)
        smear_b = float(np.mean(np.exp(logy_tr - m_log_b.predict(XC_tr))))
        oof_sum["vD_log_bayes"][va_idx] += np.exp(m_log_b.predict(XC_va)) * smear_b
        test_sum["vD_log_bayes"] += (np.exp(m_log_b.predict(XC_te)) * smear_b) / n_tot

        oof_cnt[va_idx] += 1.0

    oof_avg = {k: oof_sum[k] / np.maximum(oof_cnt, 1.0) for k in model_names}
    return oof_avg, test_sum


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    train_students = load_csv(data_dir / "train_student_metadata.csv")
    test_students = load_csv(data_dir / "test_student_metadata.csv")
    train_clips = load_csv(data_dir / "train_clip_metadata.csv")
    test_clips = load_csv(data_dir / "test_clip_metadata.csv")
    train_labels_rows = load_csv(data_dir / "train_labels.csv")
    sub_fmt_rows = load_csv(data_dir / "submission_format.csv")

    audio_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "audio_features.csv")}
    w2v_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "w2v_clip_features.csv")}
    pask_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "pasketti_clip_features.csv")}
    rhy_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "rhythm_mfcc_features.csv")}

    w_npz = np.load(data_dir / "w2v_student_task_emb.npz", allow_pickle=True)
    w_sids = [str(x) for x in w_npz["subject_ids"]]
    w_em_all, w_ct_all = w_npz["emb_mean"], w_npz["emb_cnt"]
    w2v_emb_by_sid = {sid: (w_em_all[i], w_ct_all[i]) for i, sid in enumerate(w_sids)}

    p_npz = np.load(data_dir / "pasketti_student_emb.npz", allow_pickle=True)
    p_sids = [str(x) for x in p_npz["subject_ids"]]
    p_et_all, p_ct_all = p_npz["emb_task_mean"], p_npz["emb_task_cnt"]
    p_es_all, p_cs_all = p_npz["emb_score_mean"], p_npz["emb_score_cnt"]
    pask_emb_by_sid = {
        sid: (p_et_all[i], p_ct_all[i], p_es_all[i], p_cs_all[i])
        for i, sid in enumerate(p_sids)
    }

    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    unique_texts = set()
    for c in train_clips + test_clips:
        clips_by_subj[c["subject_id"]].append(c)
        unique_texts.add((c.get("expected_text") or "").strip())

    ipa_len_map = {
        t: len(eng_to_ipa.convert(t, stress_marks=False, keep_punct=False).replace(" ", ""))
        for t in unique_texts if t
    }

    X_v6_tr, _ = build_surgical_student_table(train_students, clips_by_subj, audio_map, w2v_map, rhy_map, ipa_len_map)
    X_v6_te, _ = build_surgical_student_table(test_students, clips_by_subj, audio_map, w2v_map, rhy_map, ipa_len_map)
    X_p8_tr = build_top8_pasketti_biomarkers(train_students, clips_by_subj, pask_map)
    X_p8_te = build_top8_pasketti_biomarkers(test_students, clips_by_subj, pask_map)

    tr_sids = [s["subject_id"] for s in train_students]
    te_sids = [s["subject_id"] for s in test_students]
    Ew_tr, Ef_tr = build_fused_speech_manifold(tr_sids, w2v_emb_by_sid, pask_emb_by_sid)
    Ew_te, Ef_te = build_fused_speech_manifold(te_sids, w2v_emb_by_sid, pask_emb_by_sid)

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    y_train = np.array([label_map[sid] for sid in tr_sids], dtype=np.float64)
    groups = np.array([s.get("school_id") or s["subject_id"] for s in train_students])

    gkf_splits = list(GroupKFold(n_splits=5).split(X_v6_tr, y_train, groups))
    rkf_splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(X_v6_tr, y_train))

    print("Launching 4-View v8 Super-Omni Stack (19 orthogonal model heads across 30 folds)...", flush=True)
    oof_gkf, te_gkf = run_super_omni_cv(
        gkf_splits, True, train_students, test_students, y_train,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, Ew_tr, Ew_te, Ef_tr, Ef_te,
        clips_by_subj, audio_map, w2v_map, pask_map,
    )
    oof_rkf, te_rkf = run_super_omni_cv(
        rkf_splits, False, train_students, test_students, y_train,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, Ew_tr, Ew_te, Ef_tr, Ef_te,
        clips_by_subj, audio_map, w2v_map, pask_map,
    )

    names = list(oof_rkf.keys())
    for n in names:
        print(
            f"  [{n:23s}] GroupKFold R2={r2_score(y_train, oof_gkf[n]):.5f} | 5x5-RKF R2={r2_score(y_train, oof_rkf[n]):.5f}",
            flush=True,
        )

    oof_g_mat = np.column_stack([oof_gkf[n] for n in names])
    oof_r_mat = np.column_stack([oof_rkf[n] for n in names])
    te_g_mat = np.column_stack([te_gkf[n] for n in names])
    te_r_mat = np.column_stack([te_rkf[n] for n in names])

    np.savez_compressed(
        data_dir / "v8_super_oof_cache.npz",
        names=np.array(names),
        y_train=y_train,
        oof_g_mat=oof_g_mat,
        oof_r_mat=oof_r_mat,
        te_g_mat=te_g_mat,
        te_r_mat=te_r_mat,
    )

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        r2_g = r2_score(y_train, oof_g_mat @ w)
        r2_r = r2_score(y_train, oof_r_mat @ w)
        l2_pen = 0.004 * float(np.sum((w - 1.0 / len(names)) ** 2))
        return -(0.50 * r2_g + 0.50 * r2_r) + l2_pen

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0) / np.sum(np.maximum(res.x, 0))

    g_r2 = r2_score(y_train, oof_g_mat @ w)
    r_r2 = r2_score(y_train, oof_r_mat @ w)
    print(f"  >>> v8 4-VIEW SUPER-OMNI BLEND: GroupKFold R2={g_r2:.5f} | 5x5-RKF R2={r_r2:.5f}", flush=True)
    print(f"  >>> Active Weights: { {k: round(float(v), 3) for k, v in zip(names, w) if v >= 0.005} }", flush=True)

    blend_test = 0.42 * (te_g_mat @ w) + 0.58 * (te_r_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(te_sids, blend_test)}
    out_csv = data_dir / "submission_v8_super_omni.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "outcome_score"])
        for row in sub_fmt_rows:
            sid = row["subject_id"]
            writer.writerow([sid, f"{pred_by_sid[sid]:.4f}"])
    print(
        f"WROTE {out_csv} in {(time.time()-t0)/60:.2f} min (mean={np.mean(blend_test):.2f}, std={np.std(blend_test):.2f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
