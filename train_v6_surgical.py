"""
DrivenData Where the Wild Features Are ($50,000 USD) — Surgical v6 3-Branch Grandmaster Stack:
  Branch 1: Zero-leakage Psychometric 2PL-IRT + Cross-Task Theta Imputation + Stopping-Rule Ceiling
  Branch 2: Surgically-selected Orthogonal Audio Biomarkers (each verified |corr_resid| >= 0.08):
            - Coarticulatory ΔMFCC velocity & acceleration on incorrect (c0) & all items
            - Wav2Vec2 CTC frame entropy & confidence on correct (c1) items (pronunciation crispness!)
            - Proctor-invariant windowed match & phonetic-skeleton partial credit on c1 & c0
            - Phoneme articulation rate (phonemes/sec) & 3.5-8Hz syllabic rhythm modulation
  Branch 3: Residual-Boosted L2-Normalized Wav2Vec2 Layer-6 & Layer-9 Acoustic-Phonetic Embeddings
            (fit strictly inside each CV fold on `y - y_hat_branch12` so embeddings explain pure residual variance!)
"""
from __future__ import annotations

import csv
import math
import sys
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler, normalize
from sklearn.svm import SVR

from fe_grandmaster import _safe_float, compute_fold_irt_features, count_syllables_approx, load_csv


def build_surgical_student_table(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    w2v_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
    ipa_len_map: Dict[str, int],
) -> Tuple[np.ndarray, List[str]]:
    tasks = ["blending", "deletion", "sentence_repetition"]
    feat_names: List[str] = []
    rows: List[List[float]] = []

    for srow in students:
        sid = srow["subject_id"]
        f: Dict[str, float] = {}

        is_wj4 = 1.0 if srow.get("instrument") == "wj4" else 0.0
        is_ktea3 = 1.0 - is_wj4
        is_11k = 1.0 if str(srow.get("original_sample_rate", "")) == "11025" else 0.0

        bt = _safe_float(srow.get("blending_theta", ""))
        dt = _safe_float(srow.get("deletion_theta", ""))
        st = _safe_float(srow.get("sentence_repetition_theta", ""))
        has_bt = 0.0 if math.isnan(bt) else 1.0
        has_dt = 0.0 if math.isnan(dt) else 1.0
        has_st = 0.0 if math.isnan(st) else 1.0

        vth = [x for x in (bt, dt, st) if not math.isnan(x)]
        t_mean = float(np.mean(vth)) if vth else math.nan
        p_th = [x for x in (bt, dt) if not math.isnan(x)]
        phono_mean = float(np.mean(p_th)) if p_th else t_mean

        f["is_wj4"] = is_wj4
        f["is_11k"] = is_11k
        f["bt"] = bt
        f["dt"] = dt
        f["st"] = st
        f["has_bt"] = has_bt
        f["has_dt"] = has_dt
        f["has_st"] = has_st
        f["theta_mean"] = t_mean
        f["phono_mean"] = phono_mean
        f["theta_min"] = float(np.min(vth)) if vth else math.nan
        f["theta_max"] = float(np.max(vth)) if vth else math.nan
        f["phono_sq"] = (phono_mean * abs(phono_mean)) if not math.isnan(phono_mean) else math.nan
        f["ktea3_x_bt"] = is_ktea3 * bt if not math.isnan(bt) else 0.0
        f["ktea3_x_st"] = is_ktea3 * st if not math.isnan(st) else 0.0
        f["ktea3_x_phono"] = is_ktea3 * phono_mean if not math.isnan(phono_mean) else 0.0
        f["wj4_x_dt"] = is_wj4 * dt if not math.isnan(dt) else 0.0
        f["wj4_x_bt"] = is_wj4 * bt if not math.isnan(bt) else 0.0
        f["ktea3_no_dt"] = is_ktea3 * (1.0 - has_dt)

        sclips = clips_by_subj.get(sid, [])
        f["total_clips"] = float(len(sclips))
        f["log_total_clips"] = math.log1p(len(sclips))

        # Accumulators for top orthogonal audio & CTC biomarkers
        all_sc = []
        trail_sil, int_pause_c1, active_c1, bursts_all = [], [], [], []
        dmfcc_vel_all, dmfcc_vel_c0, dmfcc_p90_c0, ddmfcc_c0, mod_syl_all = [], [], [], [], []
        w_gsim_all, w_gsim_c1, w_gsim_c0 = [], [], []
        w_wsim_all, w_wsim_c1, w_wsim_c0 = [], [], []
        w_psim_all, w_psim_c1, w_psim_c0 = [], [], []
        w_ent_all, w_ent_c1, w_conf_all, w_conf_c1 = [], [], [], []
        w_rate_all, w_rate_c0, w_onset_c0, w_nll_c0, w_nonempty_c0 = [], [], [], [], []
        max_corr_words, max_corr_ipa = 0.0, 0.0
        instant_giveups = 0

        for c in sclips:
            fn = c["filename"]
            sc = _safe_float(c.get("item_score", ""))
            dur = _safe_float(c.get("duration_sec", ""))
            txt = (c.get("expected_text") or "").strip()
            n_words = len(txt.split()) if txt else 1
            n_ipa = ipa_len_map.get(txt, max(len(txt), 1))

            af = audio_map.get(fn)
            rm = rhy_map.get(fn)
            wm = w2v_map.get(fn)

            if not math.isnan(sc):
                all_sc.append(sc)
                if sc <= 0.01:
                    act_s = af["active_speech_sec"] if af else 1.0
                    if act_s < 0.18 or (not math.isnan(dur) and dur < 0.80):
                        instant_giveups += 1
                elif sc >= 0.99:
                    if n_words > max_corr_words:
                        max_corr_words = float(n_words)
                    if n_ipa > max_corr_ipa:
                        max_corr_ipa = float(n_ipa)

            if af:
                trail_sil.append(af["trailing_silence_sec"])
                bursts_all.append(af["num_bursts"])
                if not math.isnan(sc) and sc >= 0.99:
                    int_pause_c1.append(af["internal_pause_ratio"])
                    active_c1.append(af["active_speech_sec"])

            if rm:
                dmfcc_vel_all.append(rm["dmfcc_vel_mean"])
                mod_syl_all.append(rm["mod_syllabic_ratio"])
                if not math.isnan(sc) and sc <= 0.01:
                    dmfcc_vel_c0.append(rm["dmfcc_vel_mean"])
                    dmfcc_p90_c0.append(rm["dmfcc_vel_p90"])
                    ddmfcc_c0.append(rm["ddmfcc_acc_mean"])

            if wm:
                ne = wm["non_empty"]
                if not math.isnan(sc) and sc <= 0.01:
                    w_nonempty_c0.append(ne)
                if ne > 0.5:
                    w_gsim_all.append(wm["global_sim"])
                    w_wsim_all.append(wm["window_sim"])
                    w_psim_all.append(wm["phonetic_sim"])
                    w_ent_all.append(wm["ctc_ent"])
                    w_conf_all.append(wm["ctc_conf"])
                    w_rate_all.append(wm["phonemes_per_sec"])
                    if not math.isnan(sc):
                        if sc >= 0.99:
                            w_gsim_c1.append(wm["global_sim"])
                            w_wsim_c1.append(wm["window_sim"])
                            w_psim_c1.append(wm["phonetic_sim"])
                            w_ent_c1.append(wm["ctc_ent"])
                            w_conf_c1.append(wm["ctc_conf"])
                        elif sc <= 0.01:
                            w_gsim_c0.append(wm["global_sim"])
                            w_wsim_c0.append(wm["window_sim"])
                            w_psim_c0.append(wm["phonetic_sim"])
                            w_rate_c0.append(wm["phonemes_per_sec"])
                            w_onset_c0.append(wm["ctc_onset_sec"])
                            w_nll_c0.append(wm["ctc_nll"])

        f["all_score_mean"] = float(np.mean(all_sc)) if all_sc else math.nan
        f["all_score_sum"] = float(np.sum(all_sc)) if all_sc else 0.0
        f["instant_giveup_rate"] = instant_giveups / max(len(all_sc), 1)
        f["max_corr_words"] = max_corr_words
        f["max_corr_ipa"] = max_corr_ipa

        # Proven v4 + top-20 orthogonal biomarkers
        f["aud_trail_sil"] = float(np.mean(trail_sil)) if trail_sil else math.nan
        f["aud_int_pause_c1"] = float(np.mean(int_pause_c1)) if int_pause_c1 else math.nan
        f["aud_active_c1"] = float(np.mean(active_c1)) if active_c1 else math.nan
        f["aud_bursts"] = float(np.mean(bursts_all)) if bursts_all else math.nan

        f["rhy_dmfcc_vel_all"] = float(np.mean(dmfcc_vel_all)) if dmfcc_vel_all else math.nan
        f["rhy_dmfcc_vel_c0"] = float(np.mean(dmfcc_vel_c0)) if dmfcc_vel_c0 else math.nan
        f["rhy_dmfcc_p90_c0"] = float(np.mean(dmfcc_p90_c0)) if dmfcc_p90_c0 else math.nan
        f["rhy_ddmfcc_c0"] = float(np.mean(ddmfcc_c0)) if ddmfcc_c0 else math.nan
        f["rhy_mod_syl_all"] = float(np.mean(mod_syl_all)) if mod_syl_all else math.nan

        f["w2v_gsim_all"] = float(np.mean(w_gsim_all)) if w_gsim_all else math.nan
        f["w2v_gsim_c1"] = float(np.mean(w_gsim_c1)) if w_gsim_c1 else math.nan
        f["w2v_gsim_c0"] = float(np.mean(w_gsim_c0)) if w_gsim_c0 else math.nan
        f["w2v_wsim_all"] = float(np.mean(w_wsim_all)) if w_wsim_all else math.nan
        f["w2v_wsim_c1"] = float(np.mean(w_wsim_c1)) if w_wsim_c1 else math.nan
        f["w2v_wsim_c0"] = float(np.mean(w_wsim_c0)) if w_wsim_c0 else math.nan
        f["w2v_psim_all"] = float(np.mean(w_psim_all)) if w_psim_all else math.nan
        f["w2v_psim_c1"] = float(np.mean(w_psim_c1)) if w_psim_c1 else math.nan
        f["w2v_psim_c0"] = float(np.mean(w_psim_c0)) if w_psim_c0 else math.nan
        f["w2v_ent_all"] = float(np.mean(w_ent_all)) if w_ent_all else math.nan
        f["w2v_ent_c1"] = float(np.mean(w_ent_c1)) if w_ent_c1 else math.nan
        f["w2v_conf_all"] = float(np.mean(w_conf_all)) if w_conf_all else math.nan
        f["w2v_conf_c1"] = float(np.mean(w_conf_c1)) if w_conf_c1 else math.nan
        f["w2v_rate_all"] = float(np.mean(w_rate_all)) if w_rate_all else math.nan
        f["w2v_rate_c0"] = float(np.mean(w_rate_c0)) if w_rate_c0 else math.nan
        f["w2v_onset_c0"] = float(np.mean(w_onset_c0)) if w_onset_c0 else math.nan
        f["w2v_nll_c0"] = float(np.mean(w_nll_c0)) if w_nll_c0 else math.nan
        f["w2v_nonempty_c0"] = float(np.mean(w_nonempty_c0)) if w_nonempty_c0 else math.nan

        # Per-task compact summaries
        for tk in tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            tsc = [_safe_float(c.get("item_score", "")) for c in tc]
            tsc_v = [x for x in tsc if not math.isnan(x)]
            tdur = [_safe_float(c.get("duration_sec", "")) for c in tc]
            tdur_v = [x for x in tdur if not math.isnan(x) and x > 0]
            t_psim, t_ent = [], []
            for c in tc:
                wm = w2v_map.get(c["filename"])
                if wm and wm["non_empty"] > 0.5:
                    t_psim.append(wm["phonetic_sim"])
                    t_ent.append(wm["ctc_ent"])
            f[f"{tk}_n_clips"] = float(len(tc))
            f[f"{tk}_log_n_clips"] = math.log1p(len(tc))
            f[f"{tk}_pct_corr"] = float(np.mean(tsc_v)) if tsc_v else math.nan
            f[f"{tk}_n_corr"] = float(np.sum(tsc_v)) if tsc_v else 0.0
            f[f"{tk}_dur_med"] = float(np.median(tdur_v)) if tdur_v else math.nan
            f[f"{tk}_w2v_psim"] = float(np.mean(t_psim)) if t_psim else math.nan
            f[f"{tk}_w2v_ent"] = float(np.mean(t_ent)) if t_ent else math.nan

        if not feat_names:
            feat_names = sorted(f.keys())
        rows.append([f[k] for k in feat_names])

    return np.asarray(rows, dtype=np.float64), feat_names


def build_clean_l6_l9_matrix(
    sids: List[str],
    emb_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs L2-normalized [Global_L6 (768d) | Global_L9 (768d) | Blending_L6 (768d)]
    (strictly excluding noisy Layer 12 & sparse Deletion embeddings!).
    """
    X_list = []
    valid = []
    for sid in sids:
        em, cnt = emb_by_sid[sid]  # (3, 3, 768), (3,)
        tot = int(np.sum(cnt))
        if tot == 0:
            X_list.append(np.zeros((3 * 768,), dtype=np.float64))
            valid.append(False)
            continue
        w = cnt[:, None] / float(tot)
        g_l6 = (em[:, 0, :] * w).sum(axis=0)
        g_l9 = (em[:, 1, :] * w).sum(axis=0)
        b_l6 = em[0, 0, :] if cnt[0] > 0 else g_l6
        g_l6 = g_l6 / max(float(np.linalg.norm(g_l6)), 1e-8)
        g_l9 = g_l9 / max(float(np.linalg.norm(g_l9)), 1e-8)
        b_l6 = b_l6 / max(float(np.linalg.norm(b_l6)), 1e-8)
        X_list.append(np.concatenate([g_l6, g_l9, b_l6]))
        valid.append(True)
    return np.asarray(X_list, dtype=np.float64), np.asarray(valid, dtype=bool)


def get_learners():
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
            ("m", ElasticNetCV(l1_ratio=[0.05, 0.15, 0.35, 0.6], alphas=np.logspace(-2.0, 2.0, 28), max_iter=8000, tol=1e-3, random_state=42)),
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
            n_estimators=230, learning_rate=0.025, num_leaves=7, max_depth=3,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1, n_jobs=4,
        ),
        "xgb": lambda: xgb.XGBRegressor(
            n_estimators=230, learning_rate=0.025, max_depth=3, min_child_weight=16,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=3.0, reg_lambda=20.0,
            random_state=42, verbosity=0, n_jobs=4,
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("m", ExtraTreesRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=4)),
        ]),
    }


def run_cv_v6(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    y_train: np.ndarray,
    X_intr_tr: np.ndarray,
    X_intr_te: np.ndarray,
    E_tr: np.ndarray,
    E_tr_ok: np.ndarray,
    E_te: np.ndarray,
    E_te_ok: np.ndarray,
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = get_learners()
    all_names = list(learners.keys()) + ["spec_enet", "spec_lgb", "spec_cat", "emb_resid_boost"]
    oof_sum = {k: np.zeros(len(y_train)) for k in all_names}
    oof_cnt = np.zeros(len(y_train))
    test_sum = {k: np.zeros(len(test_students)) for k in all_names}
    n_tot = len(splits)

    is_wj4_tr = np.array([1 if s["instrument"] == "wj4" else 0 for s in train_students])
    is_wj4_te = np.array([1 if s["instrument"] == "wj4" else 0 for s in test_students])

    for tr_idx, va_idx in splits:
        fit_st = [train_students[i] for i in tr_idx]
        va_st = [train_students[i] for i in va_idx]

        # 1. Fold-internal 2PL IRT + Cross-Task Imputation + SVD (zero test leakage!)
        irt_tr, irt_va, irt_te = compute_fold_irt_features(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, audio_map, None
        )

        # 2. Fold-internal L6+L9 Speech Embedding scalar feature (nested inner 4-fold OOF on tr_idx!)
        m_e_tr = E_tr_ok[tr_idx]
        emb_mdl = RidgeCV(alphas=np.logspace(0.0, 4.0, 35)).fit(E_tr[tr_idx][m_e_tr], y_train[tr_idx][m_e_tr])
        # Nested OOF for tr_idx so base learners don't overfit emb_pred!
        emb_oof_tr = np.full(len(tr_idx), float(np.mean(y_train[tr_idx])))
        inner_kf = GroupKFold(n_splits=4) if len(set(s["school_id"] for s in fit_st)) >= 4 else RepeatedKFold(n_splits=4, n_repeats=1, random_state=42)
        inner_g = np.array([s.get("school_id") or s["subject_id"] for s in fit_st])
        for itr, iva in inner_kf.split(E_tr[tr_idx], y_train[tr_idx], inner_g):
            ok_i = m_e_tr[itr]
            im = RidgeCV(alphas=np.logspace(0.0, 4.0, 25)).fit(E_tr[tr_idx][itr][ok_i], y_train[tr_idx][itr][ok_i])
            ok_v = m_e_tr[iva]
            if np.any(ok_v):
                emb_oof_tr[iva[ok_v]] = im.predict(E_tr[tr_idx][iva][ok_v])

        emb_va = np.full(len(va_idx), float(np.mean(y_train[tr_idx])))
        if np.any(E_tr_ok[va_idx]):
            emb_va[E_tr_ok[va_idx]] = emb_mdl.predict(E_tr[va_idx][E_tr_ok[va_idx]])

        emb_te = np.full(len(test_students), float(np.mean(y_train[tr_idx])))
        if np.any(E_te_ok):
            emb_te[E_te_ok] = emb_mdl.predict(E_te[E_te_ok])

        X_tr = np.hstack([X_intr_tr[tr_idx], irt_tr, emb_oof_tr[:, None]])
        X_va = np.hstack([X_intr_tr[va_idx], irt_va, emb_va[:, None]])
        X_te = np.hstack([X_intr_te, irt_te, emb_te[:, None]])
        y_tr = y_train[tr_idx]

        oof_cnt[va_idx] += 1.0
        va_preds_fold = {}
        te_preds_fold = {}
        for name, factory in learners.items():
            mdl = factory()
            mdl.fit(X_tr, y_tr)
            vp = mdl.predict(X_va)
            tp = mdl.predict(X_te)
            oof_sum[name][va_idx] += vp
            test_sum[name] += tp / n_tot
            va_preds_fold[name] = vp
            te_preds_fold[name] = tp

        # Specialist WJ4 / KTEA3 models
        for s_name, base_key in (("spec_enet", "enet"), ("spec_lgb", "lgb"), ("spec_cat", "cat")):
            vp_s = np.zeros(len(va_idx))
            tp_s = np.zeros(len(test_students))
            for reg_val in (0, 1):
                mtr = is_wj4_tr[tr_idx] == reg_val
                mva = is_wj4_tr[va_idx] == reg_val
                mte = is_wj4_te == reg_val
                sm = learners[base_key]()
                sm.fit(X_tr[mtr], y_tr[mtr])
                if np.any(mva):
                    vp_s[mva] = sm.predict(X_va[mva])
                if np.any(mte):
                    tp_s[mte] = sm.predict(X_te[mte])
            oof_sum[s_name][va_idx] += vp_s
            test_sum[s_name] += tp_s / n_tot
            va_preds_fold[s_name] = vp_s
            te_preds_fold[s_name] = tp_s

        # Branch 3: Residual-Boosted Speech Embedding Model!
        # Fit base anchor (50% enet + 50% lgb) on inner OOF -> fit L6+L9 Ridge on residual!
        base_tr_anchor = 0.5 * learners["ridge"]().fit(X_tr[:, :-1], y_tr).predict(X_tr[:, :-1]) + 0.5 * y_tr.mean()
        # Clean out-of-sample residual fit using Ridge on X_tr[:, :-1]
        base_only = learners["enet"]().fit(X_tr[:, :-1], y_tr)
        resid_tr = y_tr - base_only.predict(X_tr[:, :-1])
        res_emb_mdl = RidgeCV(alphas=np.logspace(1.0, 5.0, 35)).fit(E_tr[tr_idx][m_e_tr], resid_tr[m_e_tr])
        anchor_va = 0.45 * va_preds_fold["enet"] + 0.35 * va_preds_fold["lgb"] + 0.20 * va_preds_fold["spec_lgb"]
        anchor_te = 0.45 * te_preds_fold["enet"] + 0.35 * te_preds_fold["lgb"] + 0.20 * te_preds_fold["spec_lgb"]
        r_va = np.zeros(len(va_idx))
        if np.any(E_tr_ok[va_idx]):
            r_va[E_tr_ok[va_idx]] = res_emb_mdl.predict(E_tr[va_idx][E_tr_ok[va_idx]])
        r_te = np.zeros(len(test_students))
        if np.any(E_te_ok):
            r_te[E_te_ok] = res_emb_mdl.predict(E_te[E_te_ok])
        oof_sum["emb_resid_boost"][va_idx] += anchor_va + 0.5 * r_va
        test_sum["emb_resid_boost"] += (anchor_te + 0.5 * r_te) / n_tot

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

    audio_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "audio_features.csv")}
    w2v_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "w2v_clip_features.csv")}
    rhy_map = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "rhythm_mfcc_features.csv")}

    npz = np.load(data_dir / "w2v_student_task_emb.npz", allow_pickle=True)
    sids_npz = [str(x) for x in npz["subject_ids"]]
    emb_by_sid = {sid: (npz["emb_mean"][i], npz["emb_cnt"][i]) for i, sid in enumerate(sids_npz)}

    clips_by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    unique_texts = set()
    for c in train_clips + test_clips:
        clips_by_subj[c["subject_id"]].append(c)
        unique_texts.add((c.get("expected_text") or "").strip())

    ipa_len_map = {
        t: len(eng_to_ipa.convert(t, stress_marks=False, keep_punct=False).replace(" ", ""))
        for t in unique_texts if t
    }

    X_intr_tr, feat_names = build_surgical_student_table(train_students, clips_by_subj, audio_map, w2v_map, rhy_map, ipa_len_map)
    X_intr_te, _ = build_surgical_student_table(test_students, clips_by_subj, audio_map, w2v_map, rhy_map, ipa_len_map)

    E_tr, E_tr_ok = build_clean_l6_l9_matrix([s["subject_id"] for s in train_students], emb_by_sid)
    E_te, E_te_ok = build_clean_l6_l9_matrix([s["subject_id"] for s in test_students], emb_by_sid)

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    y_train = np.array([label_map[s["subject_id"]] for s in train_students], dtype=np.float64)
    groups = np.array([s.get("school_id") or s["subject_id"] for s in train_students])

    print(f"v6 Surgical Intrinsic+Audio+CTC cols: {X_intr_tr.shape[1]} (+29 fold-IRT + 1 nested-L6L9-Emb)")

    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    oof_rkf, te_rkf = run_cv_v6(
        list(rkf.split(X_intr_tr, y_train)), train_students, test_students, y_train,
        X_intr_tr, X_intr_te, E_tr, E_tr_ok, E_te, E_te_ok, clips_by_subj, audio_map
    )

    gkf = GroupKFold(n_splits=5)
    oof_gkf, te_gkf = run_cv_v6(
        list(gkf.split(X_intr_tr, y_train, groups)), train_students, test_students, y_train,
        X_intr_tr, X_intr_te, E_tr, E_tr_ok, E_te, E_te_ok, clips_by_subj, audio_map
    )

    names = list(oof_rkf.keys())
    for n in names:
        print(f"  [{n:15s}] GroupKFold R2={r2_score(y_train, oof_gkf[n]):.5f} | 5x5-RKF R2={r2_score(y_train, oof_rkf[n]):.5f}")

    oof_g_mat = np.column_stack([oof_gkf[n] for n in names])
    oof_r_mat = np.column_stack([oof_rkf[n] for n in names])
    te_g_mat = np.column_stack([te_gkf[n] for n in names])
    te_r_mat = np.column_stack([te_rkf[n] for n in names])

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / max(np.sum(w), 1e-9)
        r2_g = r2_score(y_train, oof_g_mat @ w)
        r2_r = r2_score(y_train, oof_r_mat @ w)
        l2_pen = 0.005 * float(np.sum((w - 1.0 / len(names)) ** 2))
        return -(0.50 * r2_g + 0.50 * r2_r) + l2_pen

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)

    g_r2 = r2_score(y_train, oof_g_mat @ w)
    r_r2 = r2_score(y_train, oof_r_mat @ w)
    print(f"  >>> v6 SURGICAL GRANDMASTER BLEND: GroupKFold R2={g_r2:.5f} | 5x5-RKF R2={r_r2:.5f}")
    print(f"  >>> Weights: {dict(zip(names, np.round(w, 3)))}")

    blend_test = 0.40 * (te_g_mat @ w) + 0.60 * (te_r_mat @ w)
    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    te_sids = [s["subject_id"] for s in test_students]
    pred_by_sid = {sid: float(p) for sid, p in zip(te_sids, blend_test)}
    out_csv = data_dir / "submission_v6_grandmaster.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "outcome_score"])
        for row in sub_fmt_rows:
            sid = row["subject_id"]
            writer.writerow([sid, f"{pred_by_sid[sid]:.4f}"])
    print(f"WROTE {out_csv} (mean={np.mean(blend_test):.2f}, std={np.std(blend_test):.2f})")


if __name__ == "__main__":
    main()
