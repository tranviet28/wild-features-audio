"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v7 Surgical 3-View Multi-Backbone Stack.

Fixes the small-N (N=541) feature dilution & inner-CV covariate-shift diagnosis from v7-early-fusion
by separating the signal into THREE clean, low-variance views combined via Zero-Leakage Late Fusion:

  View 1 (Compact Psychometric & Dual-ASR Continuous 2PL-IRT Core, ~36 cols):
    - Instrument-calibrated Rank-Gauss & Winsorized Z-scores (unifying WJ4 +-5.0 & KTEA3 EAP scales)
    - Instrument x Missing-Theta & Floor-Clamp (-3.0/-5.0) x Dual-ASR Partial-Credit Unclamping
    - Continuous Partial-Credit MAP 2PL-IRT (`0.62 * Pasketti_Child_IPA + 0.38 * Wav2Vec2_CTC`),
      scoring both floor-clamped students and unscored clips!
  View 2 (Surgical v6 Proven Tabular + Top-8 Orthogonal Pasketti Child Biomarkers + 1 Matched-CV Fused Emb, ~112 cols):
    - Exact v6 winning feature set (`GroupKFold=0.1973, 5x5-RKF=0.2524 -> Public LB 0.3573`)
    - Plus ONLY the Top-8 orthogonal `pasketti-phonetic` biomarkers (`|corr_resid| >= 0.10`:
      `pask_blank_c0`, `pask_vowel_all`, `pask_conf_all`, `pask_wsim_c1`, `pask_ent_all`,
      `pask_gsim_all`, `pask_conf_c0`, `pask_wsim_c0`)
    - Plus 1 single nested-OOF projection from Fused `[Wav2Vec2 L6/L9 + Pasketti Child WavLM]`
      computed with an inner splitter MATCHING the outer CV regime (zero train/val distribution shift!).
  View 3 (Pure High-Dimensional Neural Speech Manifold & Damped True-OOF Residual Booster, 10,496d):
    - Direct eigen-RidgeCV & damped (`alpha=0.55`) residual-boosted heads over L2-normalized
      `[Wav2Vec2 Global L6/L9 + Blending L6 | Pasketti Child WavLM Global L12/L18/L22 + Blending L18 + SentRep L18 + C1 L12/L18 + C0 L12/L18]`.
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from train_v6_surgical import build_surgical_student_table
from train_v7_pasketti import fit_apply_dual_asr_psychometrics


def build_top8_pasketti_biomarkers(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    pask_map: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """Extracts ONLY the Top-8 empirically verified orthogonal child-IPA biomarkers (|corr_resid| >= 0.10)."""
    rows = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        blank_c0, vowel_all, conf_all, wsim_c1 = [], [], [], []
        ent_all, gsim_all, conf_c0, wsim_c0 = [], [], [], []
        for c in sclips:
            pm = pask_map.get(c["filename"])
            if not pm or pm["pask_non_empty"] < 0.5:
                continue
            sc = _safe_float(c.get("item_score", ""))
            vowel_all.append(pm["pask_vowel_ratio"])
            conf_all.append(pm["pask_conf"])
            ent_all.append(pm["pask_ent"])
            gsim_all.append(pm["pask_global_sim"])
            if not math.isnan(sc):
                if sc >= 0.99:
                    wsim_c1.append(pm["pask_window_sim"])
                elif sc <= 0.01:
                    blank_c0.append(pm["pask_blank_ratio"])
                    conf_c0.append(pm["pask_conf"])
                    wsim_c0.append(pm["pask_window_sim"])

        def _m(a: List[float]) -> float:
            return float(np.mean(a)) if a else math.nan

        rows.append([
            _m(blank_c0), _m(vowel_all), _m(conf_all), _m(wsim_c1),
            _m(ent_all), _m(gsim_all), _m(conf_c0), _m(wsim_c0),
        ])
    return np.asarray(rows, dtype=np.float64)


def build_fused_speech_manifold(
    sids: List[str],
    w2v_emb_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]],
    pask_emb_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      E_w2v: (N, 2304) proven v6 Wav2Vec2 [Global_L6 | Global_L9 | Blending_L6]
      E_fused: (N, 10496) Fused [E_w2v (weight 1.0) | Pasketti Child WavLM 8x1024d blocks (weight 0.85)]
    """
    w_rows, f_rows = [], []
    for sid in sids:
        em, cnt = w2v_emb_by_sid[sid]
        wt = cnt[:, None] / max(float(np.sum(cnt)), 1.0)
        g6 = (em[:, 0, :] * wt).sum(axis=0).copy()
        g9 = (em[:, 1, :] * wt).sum(axis=0).copy()
        b6 = em[0, 0, :].copy() if cnt[0] > 0 else g6.copy()
        w_blocks = [v / max(float(np.linalg.norm(v)), 1e-8) for v in (g6, g9, b6)]
        w_vec = np.concatenate(w_blocks)

        et, ct, es, cs = pask_emb_by_sid[sid]
        pt = ct[:, None] / max(float(np.sum(ct)), 1.0)
        p_l12 = (et[:, 0, :] * pt).sum(axis=0).copy()
        p_l18 = (et[:, 1, :] * pt).sum(axis=0).copy()
        p_l22 = (et[:, 2, :] * pt).sum(axis=0).copy()
        p_b18 = et[0, 1, :].copy() if ct[0] > 0 else p_l18.copy()
        p_s18 = et[2, 1, :].copy() if ct[2] > 0 else p_l18.copy()
        p_c1_12 = es[1, 0, :].copy() if cs[1] > 0 else p_l12.copy()
        p_c0_12 = es[0, 0, :].copy() if cs[0] > 0 else p_l12.copy()
        p_c1_18 = es[1, 1, :].copy() if cs[1] > 0 else p_l18.copy()
        p_blocks = [
            0.85 * (v / max(float(np.linalg.norm(v)), 1e-8))
            for v in (p_l12, p_l18, p_l22, p_b18, p_s18, p_c1_12, p_c0_12, p_c1_18)
        ]
        w_rows.append(w_vec)
        f_rows.append(np.concatenate([w_vec, *p_blocks]))

    return np.asarray(w_rows, dtype=np.float64), np.asarray(f_rows, dtype=np.float64)


def make_learners():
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
        "huber": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", HuberRegressor(alpha=28.0, max_iter=500)),
        ]),
        "svr_rbf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", SVR(kernel="rbf", C=9.5, epsilon=1.2, gamma="scale")),
        ]),
        "cat": lambda: CatBoostRegressor(
            iterations=450, learning_rate=0.025, depth=4, l2_leaf_reg=12.0,
            subsample=0.8, random_seed=42, verbose=0, thread_count=4,
        ),
        "lgb": lambda: lgb.LGBMRegressor(
            n_estimators=235, learning_rate=0.025, num_leaves=7, max_depth=3,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1, n_jobs=4,
        ),
        "xgb": lambda: xgb.XGBRegressor(
            n_estimators=235, learning_rate=0.025, max_depth=3, min_child_weight=16,
            subsample=0.8, colsample_bytree=0.60, reg_alpha=3.0, reg_lambda=20.0,
            random_state=42, verbosity=0, n_jobs=4,
        ),
    }


def run_multiview_cv(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    is_grouped: bool,
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    y_train: np.ndarray,
    X_v6_tr: np.ndarray,
    X_v6_te: np.ndarray,
    X_p8_tr: np.ndarray,
    X_p8_te: np.ndarray,
    Ef_tr: np.ndarray,
    Ef_te: np.ndarray,
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = make_learners()
    model_names = [
        # View 1: Compact Psychometric + Dual-ASR Continuous 2PL-IRT + Fused Emb (low-variance unseen-school anchor)
        "v1_core_bayes", "v1_core_ridge", "v1_core_lgb", "v1_core_xgb",
        # View 2: Surgical v6 + Top-8 Pasketti + Dual-Psych + 1 Matched-CV Fused Emb
        "v2_bayes", "v2_ridge", "v2_huber", "v2_svr", "v2_cat", "v2_lgb", "v2_xgb", "v2_spec_lgb",
        # View 3: Pure Fused Speech Manifold & Damped True-OOF Residual Boosters
        "v3_pure_audio", "v3_resid_damped50", "v3_resid_damped75",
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

        # Fold-internal IRT (29 cols) + Dual-ASR Psychometrics (25 cols)
        irt_tr, irt_va, irt_te = compute_fold_irt_features(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, audio_map, None
        )
        cal_tr, cal_va, cal_te = fit_apply_dual_asr_psychometrics(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, w2v_map, pask_map
        )

        # Matched-regime inner 4-fold splitter (eliminates train/val covariate shift on emb_oof!)
        if is_grouped:
            in_g = np.array([s.get("school_id") or s["subject_id"] for s in fit_st])
            inner_splits = list(GroupKFold(n_splits=4).split(Ef_tr[tr_idx], y_tr, in_g))
        else:
            inner_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fold_i).split(Ef_tr[tr_idx]))

        emb_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ef_tr[tr_idx], y_tr)
        emb_va = emb_full.predict(Ef_tr[va_idx])
        emb_te = emb_full.predict(Ef_te)

        emb_oof = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            emb_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 30), gcv_mode="eigen").fit(
                Ef_tr[tr_idx][itr], y_tr[itr]
            ).predict(Ef_tr[tr_idx][iva])

        # --- VIEW 1: Compact Core (IRT[:19] + Dual-Psych[25] + Pasketti-Top8 + 1 Fused Emb = 53 cols!) ---
        X1_tr = np.hstack([irt_tr[:, :19], cal_tr, X_p8_tr[tr_idx], emb_oof[:, None]])
        X1_va = np.hstack([irt_va[:, :19], cal_va, X_p8_tr[va_idx], emb_va[:, None]])
        X1_te = np.hstack([irt_te[:, :19], cal_te, X_p8_te, emb_te[:, None]])

        for k_out, k_lrn in (("v1_core_bayes", "bayes"), ("v1_core_ridge", "ridge"), ("v1_core_lgb", "lgb"), ("v1_core_xgb", "xgb")):
            m1 = learners[k_lrn]().fit(X1_tr, y_tr)
            oof_sum[k_out][va_idx] += m1.predict(X1_va)
            test_sum[k_out] += m1.predict(X1_te) / n_tot

        # --- VIEW 2: Surgical Full (v6_74 + Top8_Pask + IRT_29 + DualPsych_25 + 1 Fused Emb = 137 cols) ---
        X2_noemb_tr = np.hstack([X_v6_tr[tr_idx], X_p8_tr[tr_idx], irt_tr, cal_tr])
        X2_noemb_va = np.hstack([X_v6_tr[va_idx], X_p8_tr[va_idx], irt_va, cal_va])
        X2_noemb_te = np.hstack([X_v6_te, X_p8_te, irt_te, cal_te])

        X2_tr = np.hstack([X2_noemb_tr, emb_oof[:, None]])
        X2_va = np.hstack([X2_noemb_va, emb_va[:, None]])
        X2_te = np.hstack([X2_noemb_te, emb_te[:, None]])

        v2_va: Dict[str, np.ndarray] = {}
        v2_te: Dict[str, np.ndarray] = {}
        for k_out, k_lrn in (
            ("v2_bayes", "bayes"), ("v2_ridge", "ridge"), ("v2_huber", "huber"),
            ("v2_svr", "svr_rbf"), ("v2_cat", "cat"), ("v2_lgb", "lgb"), ("v2_xgb", "xgb"),
        ):
            m2 = learners[k_lrn]().fit(X2_tr, y_tr)
            vp, tp = m2.predict(X2_va), m2.predict(X2_te)
            oof_sum[k_out][va_idx] += vp
            test_sum[k_out] += tp / n_tot
            v2_va[k_lrn] = vp
            v2_te[k_lrn] = tp

        # Specialist WJ4 / KTEA3 LGB
        vp_sp, tp_sp = np.zeros(len(va_idx)), np.zeros(len(test_students))
        for rv in (0, 1):
            mtr, mva, mte = (is_wj4_tr[tr_idx] == rv), (is_wj4_tr[va_idx] == rv), (is_wj4_te == rv)
            sm = learners["lgb"]().fit(X2_tr[mtr], y_tr[mtr])
            if np.any(mva):
                vp_sp[mva] = sm.predict(X2_va[mva])
            if np.any(mte):
                tp_sp[mte] = sm.predict(X2_te[mte])
        oof_sum["v2_spec_lgb"][va_idx] += vp_sp
        test_sum["v2_spec_lgb"] += tp_sp / n_tot

        # --- VIEW 3: Pure Fused Neural Speech Manifold & True-OOF Damped Residual Boosters ---
        oof_sum["v3_pure_audio"][va_idx] += emb_va
        test_sum["v3_pure_audio"] += emb_te / n_tot

        # Unbiased inner-OOF tabular anchor (strictly without neural embeddings so residual is pure audio!)
        inner_tab_oof = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            ib = learners["bayes"]().fit(X2_noemb_tr[itr], y_tr[itr])
            il = learners["lgb"]().fit(X2_noemb_tr[itr], y_tr[itr])
            inner_tab_oof[iva] = 0.50 * ib.predict(X2_noemb_tr[iva]) + 0.50 * il.predict(X2_noemb_tr[iva])

        true_resid_tr = y_tr - inner_tab_oof
        res_emb = RidgeCV(alphas=np.logspace(1.0, 5.5, 40), gcv_mode="eigen").fit(Ef_tr[tr_idx], true_resid_tr)
        r_va = res_emb.predict(Ef_tr[va_idx])
        r_te = res_emb.predict(Ef_te)

        # Anchor built from no-emb tabular models + View 2 GBDTs
        m_noemb_b = learners["bayes"]().fit(X2_noemb_tr, y_tr)
        m_noemb_l = learners["lgb"]().fit(X2_noemb_tr, y_tr)
        anch_va = 0.50 * m_noemb_b.predict(X2_noemb_va) + 0.50 * m_noemb_l.predict(X2_noemb_va)
        anch_te = 0.50 * m_noemb_b.predict(X2_noemb_te) + 0.50 * m_noemb_l.predict(X2_noemb_te)

        oof_sum["v3_resid_damped50"][va_idx] += anch_va + 0.55 * r_va
        test_sum["v3_resid_damped50"] += (anch_te + 0.55 * r_te) / n_tot
        oof_sum["v3_resid_damped75"][va_idx] += anch_va + 0.80 * r_va
        test_sum["v3_resid_damped75"] += (anch_te + 0.80 * r_te) / n_tot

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
    _, Ef_tr = build_fused_speech_manifold(tr_sids, w2v_emb_by_sid, pask_emb_by_sid)
    _, Ef_te = build_fused_speech_manifold(te_sids, w2v_emb_by_sid, pask_emb_by_sid)

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    y_train = np.array([label_map[sid] for sid in tr_sids], dtype=np.float64)
    groups = np.array([s.get("school_id") or s["subject_id"] for s in train_students])

    gkf_splits = list(GroupKFold(n_splits=5).split(X_v6_tr, y_train, groups))
    rkf_splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(X_v6_tr, y_train))

    print(f"Fused Audio Manifold dim={Ef_tr.shape[1]} | v6_cols={X_v6_tr.shape[1]} + Top8_Pask={X_p8_tr.shape[1]}", flush=True)

    oof_gkf, te_gkf = run_multiview_cv(
        gkf_splits, True, train_students, test_students, y_train,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, Ef_tr, Ef_te,
        clips_by_subj, audio_map, w2v_map, pask_map,
    )
    oof_rkf, te_rkf = run_multiview_cv(
        rkf_splits, False, train_students, test_students, y_train,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, Ef_tr, Ef_te,
        clips_by_subj, audio_map, w2v_map, pask_map,
    )

    names = list(oof_rkf.keys())
    for n in names:
        print(
            f"  [{n:18s}] GroupKFold R2={r2_score(y_train, oof_gkf[n]):.5f} | 5x5-RKF R2={r2_score(y_train, oof_rkf[n]):.5f}",
            flush=True,
        )

    oof_g_mat = np.column_stack([oof_gkf[n] for n in names])
    oof_r_mat = np.column_stack([oof_rkf[n] for n in names])
    te_g_mat = np.column_stack([te_gkf[n] for n in names])
    te_r_mat = np.column_stack([te_rkf[n] for n in names])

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
    print(f"  >>> v7 SURGICAL 3-VIEW OMNI BLEND: GroupKFold R2={g_r2:.5f} | 5x5-RKF R2={r_r2:.5f}", flush=True)
    print(f"  >>> Active Weights: { {k: round(float(v), 3) for k, v in zip(names, w) if v >= 0.005} }", flush=True)

    blend_test = 0.40 * (te_g_mat @ w) + 0.60 * (te_r_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(te_sids, blend_test)}
    out_csv = data_dir / "submission_v7_multiview.csv"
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
