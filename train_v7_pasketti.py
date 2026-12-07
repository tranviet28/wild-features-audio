"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v7 Multi-Backbone Child-ASR Grandmaster Stack.

100% Zero Test-Set Leakage (every IRT parameter, Rank-Gauss quantile, CAT item baseline, SVD, scaler,
and neural speech embedding head is fit STRICTLY inside each training fold `tr_idx`!).

Fuses 5 Orthogonal Branches:
  1. Instrument-Calibrated Psychometrics: Rank-Gauss & Winsorized Z-scores unifying WJ4/KTEA3 scales,
     Instrument x Missingness & Floor-Clamp (-3.0/-5.0) unclamping, and Dual-ASR Continuous Partial-Credit
     Newton-Raphson MAP 2PL-IRT (`0.60 * pasketti_child_ipa + 0.40 * wav2vec2_adult_ctc`, including unscored clips!).
  2. CAT Simpson's-Paradox-Adjusted Biomarkers: Fold-internal Empirical-Bayes `(inst, task, item, score_bin)`
     residuals for child-IPA similarity, phonological skeleton similarity, CTC forced-alignment NLL,
     pronunciation entropy, and band-limited coarticulatory ΔMFCC velocity.
  3. Child-Speech `drivendata/pasketti-phonetic` (24-layer WavLM-Large, 6144d: Global L12/L18/L22 +
     Blending L18 + Correct-c1 L18 + Incorrect-c0 L18) + Adult `Wav2Vec2-Base` (2304d: Global L6/L9 + Blending L6)
     nested 4-fold OOF scalar projections.
  4. True Inner-OOF Residual Neural-Embedding Boosters (`pask_resid_ridge`, `dual_resid_ridge`, `dual_resid_svr`)
     fit on unbiased inner-OOF tabular residuals `y_tr - y_hat_inner_oof`.
  5. Diverse Linear + Robust + Kernel + GBDT + Regime-Specialist Meta-Ensemble evaluated on both
     5-Fold GroupKFold (unseen schools) and 5x5-RepeatedKFold.
"""
from __future__ import annotations

import csv
import math
import sys
import time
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
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from cat_biomarkers import compute_cat_adjusted_biomarkers


def build_v7_intrinsic_student_table(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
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

        all_sc = []
        trail_sil, int_pause_c1, active_c1, bursts_all = [], [], [], []
        dmfcc_vel_all, dmfcc_vel_c0, dmfcc_p90_c0, ddmfcc_c0, mod_syl_all = [], [], [], [], []

        w_gsim_all, w_wsim_all, w_wsim_c1, w_wsim_c0 = [], [], [], []
        w_psim_all, w_psim_c1, w_psim_c0 = [], [], []
        w_ent_all, w_ent_c1, w_conf_c1, w_rate_all, w_nll_c0 = [], [], [], [], []

        p_gsim_all, p_gsim_c1, p_gsim_c0 = [], [], []
        p_wsim_all, p_wsim_c1, p_wsim_c0 = [], [], []
        p_skel_all, p_skel_c1, p_skel_c0 = [], [], []
        p_nll_all, p_nll_c1, p_nll_c0 = [], [], []
        p_ent_all, p_ent_c1, p_ent_c0, p_conf_all, p_conf_c1, p_conf_c0 = [], [], [], [], [], []
        p_rate_all, p_rate_c1, p_blank_all, p_blank_c0, p_vowel_all, p_vowel_c1, p_vowel_c0, p_extra_all = [], [], [], [], [], [], [], []
        dual_wsim_all, dual_wsim_c1, dual_wsim_c0, child_lift_c1, child_lift_c0 = [], [], [], [], []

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
            pm = pask_map.get(fn)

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

            w_ok = wm is not None and wm["non_empty"] > 0.5
            p_ok = pm is not None and pm["pask_non_empty"] > 0.5

            if w_ok:
                w_gsim_all.append(wm["global_sim"])
                w_wsim_all.append(wm["window_sim"])
                w_psim_all.append(wm["phonetic_sim"])
                w_ent_all.append(wm["ctc_ent"])
                w_rate_all.append(wm["phonemes_per_sec"])
                if not math.isnan(sc):
                    if sc >= 0.99:
                        w_wsim_c1.append(wm["window_sim"])
                        w_psim_c1.append(wm["phonetic_sim"])
                        w_ent_c1.append(wm["ctc_ent"])
                        w_conf_c1.append(wm["ctc_conf"])
                    elif sc <= 0.01:
                        w_wsim_c0.append(wm["window_sim"])
                        w_psim_c0.append(wm["phonetic_sim"])
                        w_nll_c0.append(min(wm["ctc_nll"], 12.0))

            if p_ok:
                nll_p = min(pm["pask_ctc_nll"], 12.0)
                p_gsim_all.append(pm["pask_global_sim"])
                p_wsim_all.append(pm["pask_window_sim"])
                p_skel_all.append(pm["pask_skel_sim"])
                p_nll_all.append(nll_p)
                p_ent_all.append(pm["pask_ent"])
                p_conf_all.append(pm["pask_conf"])
                p_rate_all.append(pm["pask_ipa_per_sec"])
                p_blank_all.append(pm["pask_blank_ratio"])
                p_vowel_all.append(pm["pask_vowel_ratio"])
                p_extra_all.append(min(pm["pask_extra_ratio"], 3.0))
                if not math.isnan(sc):
                    if sc >= 0.99:
                        p_gsim_c1.append(pm["pask_global_sim"])
                        p_wsim_c1.append(pm["pask_window_sim"])
                        p_skel_c1.append(pm["pask_skel_sim"])
                        p_nll_c1.append(nll_p)
                        p_ent_c1.append(pm["pask_ent"])
                        p_conf_c1.append(pm["pask_conf"])
                        p_rate_c1.append(pm["pask_ipa_per_sec"])
                        p_vowel_c1.append(pm["pask_vowel_ratio"])
                    elif sc <= 0.01:
                        p_gsim_c0.append(pm["pask_global_sim"])
                        p_wsim_c0.append(pm["pask_window_sim"])
                        p_skel_c0.append(pm["pask_skel_sim"])
                        p_nll_c0.append(nll_p)
                        p_ent_c0.append(pm["pask_ent"])
                        p_conf_c0.append(pm["pask_conf"])
                        p_blank_c0.append(pm["pask_blank_ratio"])
                        p_vowel_c0.append(pm["pask_vowel_ratio"])

            if w_ok and p_ok:
                dw = 0.60 * pm["pask_window_sim"] + 0.40 * wm["window_sim"]
                lift = pm["pask_window_sim"] - wm["window_sim"]
                dual_wsim_all.append(dw)
                if not math.isnan(sc):
                    if sc >= 0.99:
                        dual_wsim_c1.append(dw)
                        child_lift_c1.append(lift)
                    elif sc <= 0.01:
                        dual_wsim_c0.append(dw)
                        child_lift_c0.append(lift)

        def _mn(arr: List[float]) -> float:
            return float(np.mean(arr)) if arr else math.nan

        f["all_score_mean"] = _mn(all_sc)
        f["all_score_sum"] = float(np.sum(all_sc)) if all_sc else 0.0
        f["instant_giveup_rate"] = instant_giveups / max(len(all_sc), 1)
        f["max_corr_words"] = max_corr_words
        f["max_corr_ipa"] = max_corr_ipa

        f["aud_trail_sil"] = _mn(trail_sil)
        f["aud_int_pause_c1"] = _mn(int_pause_c1)
        f["aud_active_c1"] = _mn(active_c1)
        f["aud_bursts"] = _mn(bursts_all)

        f["rhy_dmfcc_vel_all"] = _mn(dmfcc_vel_all)
        f["rhy_dmfcc_vel_c0"] = _mn(dmfcc_vel_c0)
        f["rhy_dmfcc_p90_c0"] = _mn(dmfcc_p90_c0)
        f["rhy_ddmfcc_c0"] = _mn(ddmfcc_c0)
        f["rhy_mod_syl_all"] = _mn(mod_syl_all)

        f["w2v_gsim_all"] = _mn(w_gsim_all)
        f["w2v_wsim_all"] = _mn(w_wsim_all)
        f["w2v_wsim_c1"] = _mn(w_wsim_c1)
        f["w2v_wsim_c0"] = _mn(w_wsim_c0)
        f["w2v_psim_all"] = _mn(w_psim_all)
        f["w2v_psim_c1"] = _mn(w_psim_c1)
        f["w2v_psim_c0"] = _mn(w_psim_c0)
        f["w2v_ent_all"] = _mn(w_ent_all)
        f["w2v_ent_c1"] = _mn(w_ent_c1)
        f["w2v_conf_c1"] = _mn(w_conf_c1)
        f["w2v_rate_all"] = _mn(w_rate_all)
        f["w2v_nll_c0"] = _mn(w_nll_c0)

        f["pask_gsim_all"] = _mn(p_gsim_all)
        f["pask_gsim_c1"] = _mn(p_gsim_c1)
        f["pask_gsim_c0"] = _mn(p_gsim_c0)
        f["pask_wsim_all"] = _mn(p_wsim_all)
        f["pask_wsim_c1"] = _mn(p_wsim_c1)
        f["pask_wsim_c0"] = _mn(p_wsim_c0)
        f["pask_skel_all"] = _mn(p_skel_all)
        f["pask_skel_c1"] = _mn(p_skel_c1)
        f["pask_skel_c0"] = _mn(p_skel_c0)
        f["pask_nll_all"] = _mn(p_nll_all)
        f["pask_nll_c1"] = _mn(p_nll_c1)
        f["pask_nll_c0"] = _mn(p_nll_c0)
        f["pask_ent_all"] = _mn(p_ent_all)
        f["pask_ent_c1"] = _mn(p_ent_c1)
        f["pask_ent_c0"] = _mn(p_ent_c0)
        f["pask_conf_all"] = _mn(p_conf_all)
        f["pask_conf_c1"] = _mn(p_conf_c1)
        f["pask_conf_c0"] = _mn(p_conf_c0)
        f["pask_rate_all"] = _mn(p_rate_all)
        f["pask_rate_c1"] = _mn(p_rate_c1)
        f["pask_blank_all"] = _mn(p_blank_all)
        f["pask_blank_c0"] = _mn(p_blank_c0)
        f["pask_vowel_all"] = _mn(p_vowel_all)
        f["pask_vowel_c1"] = _mn(p_vowel_c1)
        f["pask_vowel_c0"] = _mn(p_vowel_c0)
        f["pask_extra_all"] = _mn(p_extra_all)

        f["dual_wsim_all"] = _mn(dual_wsim_all)
        f["dual_wsim_c1"] = _mn(dual_wsim_c1)
        f["dual_wsim_c0"] = _mn(dual_wsim_c0)
        f["child_lift_c1"] = _mn(child_lift_c1)
        f["child_lift_c0"] = _mn(child_lift_c0)

        for tk in tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            tsc = [_safe_float(c.get("item_score", "")) for c in tc]
            tsc_v = [x for x in tsc if not math.isnan(x)]
            tdur = [_safe_float(c.get("duration_sec", "")) for c in tc]
            tdur_v = [x for x in tdur if not math.isnan(x) and x > 0]
            t_psim, t_pwsim, t_pnll, t_pent = [], [], [], []
            for c in tc:
                wm = w2v_map.get(c["filename"])
                pm = pask_map.get(c["filename"])
                if wm and wm["non_empty"] > 0.5:
                    t_psim.append(wm["phonetic_sim"])
                if pm and pm["pask_non_empty"] > 0.5:
                    t_pwsim.append(pm["pask_window_sim"])
                    t_pnll.append(min(pm["pask_ctc_nll"], 12.0))
                    t_pent.append(pm["pask_ent"])
            f[f"{tk}_n_clips"] = float(len(tc))
            f[f"{tk}_log_n_clips"] = math.log1p(len(tc))
            f[f"{tk}_pct_corr"] = _mn(tsc_v)
            f[f"{tk}_n_corr"] = float(np.sum(tsc_v)) if tsc_v else 0.0
            f[f"{tk}_dur_med"] = float(np.median(tdur_v)) if tdur_v else math.nan
            f[f"{tk}_w2v_psim"] = _mn(t_psim)
            f[f"{tk}_pask_wsim"] = _mn(t_pwsim)
            f[f"{tk}_pask_nll"] = _mn(t_pnll)
            f[f"{tk}_pask_ent"] = _mn(t_pent)

        if not feat_names:
            feat_names = sorted(f.keys())
        rows.append([f[k] for k in feat_names])

    return np.asarray(rows, dtype=np.float64), feat_names


def fit_apply_dual_asr_psychometrics(
    fit_st: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Strictly fold-internal (`fit_st` only):
      1. Instrument-specific Rank-Gauss & Winsorized Z-scores for bt, dt, st
      2. Instrument x Missingness & Floor-Clamp (-3.0 / -5.0) x Dual-ASR Partial-Credit Unclamping
      3. Dual-ASR Continuous Partial-Credit MAP 2PL-IRT (0.60 * Pasketti + 0.40 * Wav2Vec2),
         recovering latent ability on both floor-clamped and unscored clips!
    """
    cols = ("blending_theta", "deletion_theta", "sentence_repetition_theta")
    tasks = ("blending", "deletion", "sentence_repetition")

    inst_sorted_vals: Dict[Tuple[str, str], np.ndarray] = {}
    inst_stats: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for inst in ("wj4", "ktea3"):
        for col in cols:
            arr = np.sort([
                _safe_float(s.get(col, ""))
                for s in fit_st
                if s.get("instrument") == inst and not math.isnan(_safe_float(s.get(col, "")))
            ])
            inst_sorted_vals[(inst, col)] = arr
            m = float(np.mean(arr)) if len(arr) > 0 else 0.0
            sd = max(float(np.std(arr)) if len(arr) > 1 else 1.0, 0.25)
            inst_stats[(inst, col)] = (m, sd)

    def _dual_raw_sim(fn: str) -> Tuple[float, bool]:
        wm = w2v_map.get(fn)
        pm = pask_map.get(fn)
        w_ok = wm is not None and wm["non_empty"] > 0.5
        p_ok = pm is not None and pm["pask_non_empty"] > 0.5
        if p_ok and w_ok:
            p_comp = 0.65 * pm["pask_window_sim"] + 0.35 * pm["pask_skel_sim"]
            w_comp = 0.65 * wm["window_sim"] + 0.35 * wm["phonetic_sim"]
            return 0.62 * p_comp + 0.38 * w_comp, True
        if p_ok:
            return 0.65 * pm["pask_window_sim"] + 0.35 * pm["pask_skel_sim"], True
        if w_ok:
            return 0.65 * wm["window_sim"] + 0.35 * wm["phonetic_sim"], True
        return 0.0, False

    item_sc: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = defaultdict(list)
    asr_x, asr_y = [], []
    for s in fit_st:
        inst = s.get("instrument", "wj4")
        zs = []
        for col in cols:
            v = _safe_float(s.get(col, ""))
            if not math.isnan(v):
                m, sd = inst_stats[(inst, col)]
                zs.append(max(-3.0, min(3.0, (v - m) / sd)))
        prior_z = float(np.mean(zs)) if zs else 0.0
        for c in clips_by_subj.get(s["subject_id"], []):
            tk = c.get("task", "")
            txt = (c.get("expected_text") or "").strip()
            sc = _safe_float(c.get("item_score", ""))
            dsim, ok = _dual_raw_sim(c["filename"])
            if not math.isnan(sc):
                item_sc[(inst, tk, txt)].append((sc, prior_z))
                if ok:
                    asr_x.append(dsim)
                    asr_y.append(sc)

    a_sl, a_in = np.polyfit(np.asarray(asr_x), np.asarray(asr_y), 1) if len(asr_x) >= 20 else (0.85, 0.08)

    irt_params: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    for key, pairs in item_sc.items():
        scs = np.array([p[0] for p in pairs])
        abils = np.array([p[1] for p in pairs])
        p_mean = float(np.clip(np.mean(scs), 0.04, 0.96))
        if len(pairs) >= 10 and np.std(scs) > 1e-4 and np.std(abils) > 1e-4:
            r_pb = float(np.clip(np.corrcoef(scs, abils)[0, 1], 0.05, 0.85))
            a_j = float(np.clip(0.6 + 1.8 * r_pb, 0.5, 2.4))
        else:
            a_j = 0.9
        b_j = -math.log(p_mean / (1.0 - p_mean)) / a_j
        irt_params[key] = (a_j, b_j)

    def _solve_map_2pl(obs: List[Tuple[float, float, float]]) -> float:
        if not obs:
            return math.nan
        th = 0.0
        prior_prec = 1.0 / (1.35 * 1.35)
        for _ in range(7):
            grad = -prior_prec * th
            hess = prior_prec
            for y_j, a_j, b_j in obs:
                z = max(-12.0, min(12.0, a_j * (th - b_j)))
                p = 1.0 / (1.0 + math.exp(-z))
                grad += a_j * (y_j - p)
                hess += (a_j * a_j) * p * (1.0 - p)
            step = grad / max(hess, 1e-6)
            th = max(-3.8, min(3.8, th + step))
            if abs(step) < 1e-4:
                break
        return float(th)

    def _rank_gauss(val: float, inst: str, col: str) -> float:
        if math.isnan(val):
            return math.nan
        arr = inst_sorted_vals[(inst, col)]
        if len(arr) < 4:
            return val
        rank = 0.5 * (np.searchsorted(arr, val, side="left") + np.searchsorted(arr, val, side="right"))
        u = max(0.005, min(0.995, (rank + 0.5) / (len(arr) + 1.0)))
        return float(norm.ppf(u))

    outs: List[np.ndarray] = []
    for st_list in eval_lists:
        rows = []
        for s in st_list:
            inst = s.get("instrument", "wj4")
            is_ktea3 = 1.0 if inst == "ktea3" else 0.0
            is_wj4 = 1.0 - is_ktea3

            raw_vals = [_safe_float(s.get(col, "")) for col in cols]
            rg_vals = [_rank_gauss(v, inst, col) for v, col in zip(raw_vals, cols)]
            wz_vals = [
                math.nan if math.isnan(v) else max(-2.8, min(2.8, (v - inst_stats[(inst, col)][0]) / inst_stats[(inst, col)][1]))
                for v, col in zip(raw_vals, cols)
            ]

            bt, dt, st = raw_vals
            rg_bt, rg_dt, rg_st = rg_vals
            wz_bt, wz_dt, wz_st = wz_vals

            v_rg = [x for x in rg_vals if not math.isnan(x)]
            rg_mean = float(np.mean(v_rg)) if v_rg else math.nan
            p_rg = [x for x in (rg_bt, rg_dt) if not math.isnan(x)]
            rg_phono = float(np.mean(p_rg)) if p_rg else rg_mean

            miss_bt = 1.0 if math.isnan(bt) else 0.0
            miss_st = 1.0 if math.isnan(st) else 0.0
            fl_bt = 1.0 if (not math.isnan(bt) and bt <= -2.95) else 0.0
            fl_dt = 1.0 if (not math.isnan(dt) and dt <= -2.95) else 0.0
            fl_st = 1.0 if (not math.isnan(st) and st <= -4.95) else 0.0

            sclips = clips_by_subj.get(s["subject_id"], [])
            obs_bin_all, obs_cont_all = [], []
            tk_cont = {}
            unscored_preds, c0_sims, hard_acc, basal_acc = [], [], [], []

            for tk in tasks:
                oc_t = []
                for c in sclips:
                    if c.get("task") != tk:
                        continue
                    txt = (c.get("expected_text") or "").strip()
                    a_j, b_j = irt_params.get((inst, tk, txt), (0.9, 0.0))
                    sc = _safe_float(c.get("item_score", ""))
                    dsim, _ = _dual_raw_sim(c["filename"])
                    asr_p = float(np.clip(a_sl * dsim + a_in, 0.0, 1.0))

                    if not math.isnan(sc):
                        obs_bin_all.append((sc, a_j, b_j))
                        y_cont = 0.68 * sc + 0.32 * asr_p
                        oc_t.append((y_cont, a_j, b_j))
                        obs_cont_all.append((y_cont, a_j, b_j))
                        if sc <= 0.01:
                            c0_sims.append(dsim)
                        if b_j >= 0.35:
                            hard_acc.append(sc)
                        elif b_j <= -0.65:
                            basal_acc.append(sc)
                    else:
                        oc_t.append((asr_p, a_j, b_j))
                        obs_cont_all.append((asr_p, a_j, b_j))
                        unscored_preds.append(asr_p)
                tk_cont[tk] = _solve_map_2pl(oc_t)

            th_bin = _solve_map_2pl(obs_bin_all)
            th_cont = _solve_map_2pl(obs_cont_all)
            th_delta = (th_cont - th_bin) if (not math.isnan(th_cont) and not math.isnan(th_bin)) else 0.0
            c0_sim_mean = float(np.mean(c0_sims)) if c0_sims else 0.0

            rows.append([
                rg_bt, rg_dt, rg_st, rg_mean, rg_phono,
                wz_bt, wz_dt, wz_st,
                is_ktea3 * (0.0 if math.isnan(rg_phono) else rg_phono),
                is_ktea3 * miss_st, is_wj4 * miss_st, is_ktea3 * miss_bt,
                fl_bt, fl_dt, fl_st,
                (fl_bt + fl_dt + fl_st) * c0_sim_mean,
                th_bin, th_cont, th_delta,
                tk_cont["blending"], tk_cont["deletion"], tk_cont["sentence_repetition"],
                float(np.mean(unscored_preds)) if unscored_preds else math.nan,
                float(np.mean(hard_acc)) if hard_acc else math.nan,
                float(np.mean(basal_acc)) if basal_acc else math.nan,
            ])
        outs.append(np.asarray(rows, dtype=np.float64))
    return outs


def build_w2v_l6_l9_matrix(
    sids: List[str], w2v_emb_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    X_list = []
    for sid in sids:
        em, cnt = w2v_emb_by_sid[sid]  # (3, 3, 768), (3,)
        tot = max(int(np.sum(cnt)), 1)
        w = cnt[:, None] / float(tot)
        g_l6 = (em[:, 0, :] * w).sum(axis=0).copy()
        g_l9 = (em[:, 1, :] * w).sum(axis=0).copy()
        b_l6 = em[0, 0, :].copy() if cnt[0] > 0 else g_l6.copy()
        s_l6 = em[2, 0, :].copy() if cnt[2] > 0 else g_l6.copy()
        blocks = [vec / max(float(np.linalg.norm(vec)), 1e-8) for vec in (g_l6, g_l9, b_l6, s_l6)]
        X_list.append(np.concatenate(blocks))
    return np.asarray(X_list, dtype=np.float64)


def build_pasketti_child_emb_matrix(
    sids: List[str],
    pask_emb_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """
    Constructs L2-normalized 9216d Child-Phonological Representation from 24-layer WavLM-Large:
      [Global_L12 | Global_L18 | Global_L22 | Blending_L18 | SentRep_L18 | Correct_c1_L12 | Incorrect_c0_L12 | Correct_c1_L18 | Incorrect_c0_L18]
    """
    X_list = []
    for sid in sids:
        et, ct, es, cs = pask_emb_by_sid[sid]  # et:(3,3,1024), ct:(3,), es:(2,3,1024), cs:(2,)
        tot = max(int(np.sum(ct)), 1)
        w = ct[:, None] / float(tot)
        g_l12 = (et[:, 0, :] * w).sum(axis=0).copy()
        g_l18 = (et[:, 1, :] * w).sum(axis=0).copy()
        g_l22 = (et[:, 2, :] * w).sum(axis=0).copy()
        b_l18 = et[0, 1, :].copy() if ct[0] > 0 else g_l18.copy()
        s_l18 = et[2, 1, :].copy() if ct[2] > 0 else g_l18.copy()
        c1_l12 = es[1, 0, :].copy() if cs[1] > 0 else g_l12.copy()
        c0_l12 = es[0, 0, :].copy() if cs[0] > 0 else g_l12.copy()
        c1_l18 = es[1, 1, :].copy() if cs[1] > 0 else g_l18.copy()
        c0_l18 = es[0, 1, :].copy() if cs[0] > 0 else g_l18.copy()
        blocks = [
            vec / max(float(np.linalg.norm(vec)), 1e-8)
            for vec in (g_l12, g_l18, g_l22, b_l18, s_l18, c1_l12, c0_l12, c1_l18, c0_l18)
        ]
        X_list.append(np.concatenate(blocks))
    return np.asarray(X_list, dtype=np.float64)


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
        "huber": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", HuberRegressor(alpha=30.0, max_iter=600)),
        ]),
        "svr_rbf": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", SVR(kernel="rbf", C=10.0, epsilon=1.1, gamma="scale")),
        ]),
        "cat": lambda: CatBoostRegressor(
            iterations=480, learning_rate=0.024, depth=4, l2_leaf_reg=14.0,
            subsample=0.8, random_seed=42, verbose=0, thread_count=4,
        ),
        "lgb": lambda: lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.023, num_leaves=7, max_depth=3,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.60,
            reg_alpha=3.5, reg_lambda=16.0, random_state=42, verbose=-1, n_jobs=4,
        ),
        "xgb": lambda: xgb.XGBRegressor(
            n_estimators=250, learning_rate=0.023, max_depth=3, min_child_weight=16,
            subsample=0.8, colsample_bytree=0.55, reg_alpha=3.5, reg_lambda=22.0,
            random_state=42, verbosity=0, n_jobs=4,
        ),
        "et": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("m", ExtraTreesRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=4)),
        ]),
    }


def run_cv_v7(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    train_students: List[Dict[str, str]],
    test_students: List[Dict[str, str]],
    y_train: np.ndarray,
    X_intr_tr: np.ndarray,
    X_intr_te: np.ndarray,
    Ew_tr: np.ndarray,
    Ew_te: np.ndarray,
    Ep_tr: np.ndarray,
    Ep_te: np.ndarray,
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = get_learners()
    extra_heads = ["spec_bayes", "spec_lgb", "spec_cat", "pask_resid_ridge", "dual_resid_ridge", "dual_resid_svr"]
    all_names = list(learners.keys()) + extra_heads
    oof_sum = {k: np.zeros(len(y_train)) for k in all_names}
    oof_cnt = np.zeros(len(y_train))
    test_sum = {k: np.zeros(len(test_students)) for k in all_names}
    n_tot = len(splits)

    is_wj4_tr = np.array([1 if s["instrument"] == "wj4" else 0 for s in train_students])
    is_wj4_te = np.array([1 if s["instrument"] == "wj4" else 0 for s in test_students])
    Ej_tr = np.hstack([Ep_tr, Ew_tr])
    Ej_te = np.hstack([Ep_te, Ew_te])

    for tr_idx, va_idx in splits:
        fit_st = [train_students[i] for i in tr_idx]
        va_st = [train_students[i] for i in va_idx]
        y_tr = y_train[tr_idx]

        # 1. Fold-internal Psychometrics + Dual-ASR Continuous 2PL-IRT + CAT Residuals
        irt_tr, irt_va, irt_te = compute_fold_irt_features(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, audio_map, None
        )
        cal_tr, cal_va, cal_te = fit_apply_dual_asr_psychometrics(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, w2v_map, pask_map
        )
        cat_tr, cat_va, cat_te = compute_cat_adjusted_biomarkers(
            fit_st, [fit_st, va_st, test_students], clips_by_subj, w2v_map, rhy_map, pask_map
        )

        X_noemb_tr = np.hstack([X_intr_tr[tr_idx], irt_tr, cal_tr, cat_tr])
        X_noemb_va = np.hstack([X_intr_tr[va_idx], irt_va, cal_va, cat_va])
        X_noemb_te = np.hstack([X_intr_te, irt_te, cal_te, cat_te])

        # 2. Outer fold neural speech embedding models (Wav2Vec2, Pasketti Child WavLM, Joint RBF-SVR)
        mw_full = RidgeCV(alphas=np.logspace(0.5, 4.5, 35), gcv_mode="eigen").fit(Ew_tr[tr_idx], y_tr)
        mp_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ep_tr[tr_idx], y_tr)
        ms_full = SVR(kernel="rbf", C=7.0, epsilon=1.0, gamma="scale").fit(Ej_tr[tr_idx], y_tr)

        ew_va, ew_te = mw_full.predict(Ew_tr[va_idx]), mw_full.predict(Ew_te)
        ep_va, ep_te = mp_full.predict(Ep_tr[va_idx]), mp_full.predict(Ep_te)
        es_va, es_te = ms_full.predict(Ej_tr[va_idx]), ms_full.predict(Ej_te)

        # Nested inner 4-fold OOF for both scalar embedding features AND unbiased tabular residual!
        ew_oof = np.zeros(len(tr_idx))
        ep_oof = np.zeros(len(tr_idx))
        es_oof = np.zeros(len(tr_idx))
        inner_anchor_oof = np.zeros(len(tr_idx))

        inner_schools = np.array([s.get("school_id") or s["subject_id"] for s in fit_st])
        if len(set(inner_schools)) >= 4:
            ikf_splits = list(GroupKFold(n_splits=4).split(X_noemb_tr, y_tr, inner_schools))
        else:
            ikf_splits = list(KFold(n_splits=4, shuffle=True, random_state=42).split(X_noemb_tr))

        for itr, iva in ikf_splits:
            ew_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 4.5, 25), gcv_mode="eigen").fit(Ew_tr[tr_idx][itr], y_tr[itr]).predict(Ew_tr[tr_idx][iva])
            ep_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ep_tr[tr_idx][itr], y_tr[itr]).predict(Ep_tr[tr_idx][iva])
            es_oof[iva] = SVR(kernel="rbf", C=7.0, epsilon=1.0, gamma="scale").fit(Ej_tr[tr_idx][itr], y_tr[itr]).predict(Ej_tr[tr_idx][iva])

            ib = learners["bayes"]().fit(X_noemb_tr[itr], y_tr[itr])
            il = learners["lgb"]().fit(X_noemb_tr[itr], y_tr[itr])
            inner_anchor_oof[iva] = 0.50 * ib.predict(X_noemb_tr[iva]) + 0.50 * il.predict(X_noemb_tr[iva])

        X_tr = np.hstack([X_noemb_tr, ew_oof[:, None], ep_oof[:, None], es_oof[:, None]])
        X_va = np.hstack([X_noemb_va, ew_va[:, None], ep_va[:, None], es_va[:, None]])
        X_te = np.hstack([X_noemb_te, ew_te[:, None], ep_te[:, None], es_te[:, None]])

        oof_cnt[va_idx] += 1.0
        va_pf: Dict[str, np.ndarray] = {}
        te_pf: Dict[str, np.ndarray] = {}

        for name, factory in learners.items():
            mdl = factory()
            mdl.fit(X_tr, y_tr)
            vp = mdl.predict(X_va)
            tp = mdl.predict(X_te)
            oof_sum[name][va_idx] += vp
            test_sum[name] += tp / n_tot
            va_pf[name] = vp
            te_pf[name] = tp

        # Regime-Specialist WJ4 / KTEA3 Models
        for s_name, base_key in (("spec_bayes", "bayes"), ("spec_lgb", "lgb"), ("spec_cat", "cat")):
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
            va_pf[s_name] = vp_s
            te_pf[s_name] = tp_s

        # Branch 4: Unbiased Inner-OOF Residual Neural-Embedding Boosters!
        true_resid_tr = y_tr - inner_anchor_oof
        res_pask = RidgeCV(alphas=np.logspace(1.0, 5.5, 40), gcv_mode="eigen").fit(Ep_tr[tr_idx], true_resid_tr)
        res_dual = RidgeCV(alphas=np.logspace(1.0, 5.5, 40), gcv_mode="eigen").fit(Ej_tr[tr_idx], true_resid_tr)
        res_svr = SVR(kernel="rbf", C=3.5, epsilon=0.5, gamma="scale").fit(Ej_tr[tr_idx], true_resid_tr)

        anchor_va = 0.35 * va_pf["bayes"] + 0.35 * va_pf["lgb"] + 0.30 * va_pf["xgb"]
        anchor_te = 0.35 * te_pf["bayes"] + 0.35 * te_pf["lgb"] + 0.30 * te_pf["xgb"]

        for hname, mdl, E_v, E_t in (
            ("pask_resid_ridge", res_pask, Ep_tr[va_idx], Ep_te),
            ("dual_resid_ridge", res_dual, Ej_tr[va_idx], Ej_te),
            ("dual_resid_svr", res_svr, Ej_tr[va_idx], Ej_te),
        ):
            oof_sum[hname][va_idx] += anchor_va + mdl.predict(E_v)
            test_sum[hname] += (anchor_te + mdl.predict(E_t)) / n_tot

    oof_avg = {k: oof_sum[k] / np.maximum(oof_cnt, 1.0) for k in all_names}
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

    X_intr_tr, feat_names = build_v7_intrinsic_student_table(
        train_students, clips_by_subj, audio_map, w2v_map, pask_map, rhy_map, ipa_len_map
    )
    X_intr_te, _ = build_v7_intrinsic_student_table(
        test_students, clips_by_subj, audio_map, w2v_map, pask_map, rhy_map, ipa_len_map
    )

    tr_sids = [s["subject_id"] for s in train_students]
    te_sids = [s["subject_id"] for s in test_students]
    Ew_tr, Ew_te = build_w2v_l6_l9_matrix(tr_sids, w2v_emb_by_sid), build_w2v_l6_l9_matrix(te_sids, w2v_emb_by_sid)
    Ep_tr, Ep_te = build_pasketti_child_emb_matrix(tr_sids, pask_emb_by_sid), build_pasketti_child_emb_matrix(te_sids, pask_emb_by_sid)

    label_map = {r["subject_id"]: float(r["outcome_score"]) for r in train_labels_rows}
    y_train = np.array([label_map[sid] for sid in tr_sids], dtype=np.float64)
    groups = np.array([s.get("school_id") or s["subject_id"] for s in train_students])

    # Quick standalone probe of Pasketti Child WavLM 6144d embeddings alone (zero metadata!)
    gkf_splits = list(GroupKFold(n_splits=5).split(X_intr_tr, y_train, groups))
    rkf_splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(X_intr_tr, y_train))

    p_only_gkf = np.zeros(len(y_train))
    for tri, vai in gkf_splits:
        p_only_gkf[vai] = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ep_tr[tri], y_train[tri]).predict(Ep_tr[vai])
    p_only_rkf = np.zeros(len(y_train))
    p_cnt = np.zeros(len(y_train))
    for tri, vai in rkf_splits:
        p_only_rkf[vai] += RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ep_tr[tri], y_train[tri]).predict(Ep_tr[vai])
        p_cnt[vai] += 1.0
    print(
        f"Standalone Audio-Only Pasketti Child WavLM (6144d, ZERO metadata!): "
        f"GroupKFold R2={r2_score(y_train, p_only_gkf):.5f} | 5x5-RKF R2={r2_score(y_train, p_only_rkf / p_cnt):.5f}",
        flush=True,
    )
    print(
        f"v7 Intrinsic cols: {X_intr_tr.shape[1]} (+29 IRT +25 Dual-Psych +20 CAT-Resid +3 Nested-Emb = {X_intr_tr.shape[1]+77} features)",
        flush=True,
    )

    oof_gkf, te_gkf = run_cv_v7(
        gkf_splits, train_students, test_students, y_train,
        X_intr_tr, X_intr_te, Ew_tr, Ew_te, Ep_tr, Ep_te,
        clips_by_subj, audio_map, w2v_map, pask_map, rhy_map,
    )
    oof_rkf, te_rkf = run_cv_v7(
        rkf_splits, train_students, test_students, y_train,
        X_intr_tr, X_intr_te, Ew_tr, Ew_te, Ep_tr, Ep_te,
        clips_by_subj, audio_map, w2v_map, pask_map, rhy_map,
    )

    names = list(oof_rkf.keys())
    for n in names:
        print(
            f"  [{n:17s}] GroupKFold R2={r2_score(y_train, oof_gkf[n]):.5f} | 5x5-RKF R2={r2_score(y_train, oof_rkf[n]):.5f}",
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
        return -(0.52 * r2_g + 0.48 * r2_r) + l2_pen

    res = minimize(loss, np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names))
    w = np.maximum(res.x, 0)
    w = w / np.sum(w)

    g_pred = oof_g_mat @ w
    r_pred = oof_r_mat @ w
    g_r2 = r2_score(y_train, g_pred)
    r_r2 = r2_score(y_train, r_pred)

    # Test out-of-fold variance slope calibration strictly out-of-fold
    g_cal = np.zeros(len(y_train))
    slopes = []
    for tri, vai in gkf_splits:
        sl, it = np.polyfit(g_pred[tri], y_train[tri], 1)
        slopes.append((sl, it))
        g_cal[vai] = sl * g_pred[vai] + it
    g_cal_r2 = r2_score(y_train, g_cal)

    print(f"  >>> v7 MULTI-BACKBONE CHILD-ASR BLEND: GroupKFold R2={g_r2:.5f} (cal={g_cal_r2:.5f}) | 5x5-RKF R2={r_r2:.5f}", flush=True)
    print(f"  >>> Active Weights: { {k: round(float(v), 3) for k, v in zip(names, w) if v >= 0.005} }", flush=True)

    blend_test = 0.42 * (te_g_mat @ w) + 0.58 * (te_r_mat @ w)
    if g_cal_r2 > g_r2 + 0.0010:
        avg_sl = float(np.mean([s[0] for s in slopes]))
        avg_it = float(np.mean([s[1] for s in slopes]))
        # Apply gentle 50% damped calibration if proven strictly better on unseen schools
        blend_test = 0.5 * blend_test + 0.5 * (avg_sl * blend_test + avg_it)
        print(f"  >>> Applied 50%-damped OOF variance calibration (slope={avg_sl:.3f})", flush=True)

    lo, hi = float(np.min(y_train)) - 3.0, float(np.max(y_train)) + 3.0
    blend_test = np.clip(blend_test, lo, hi)

    pred_by_sid = {sid: float(p) for sid, p in zip(te_sids, blend_test)}
    out_csv = data_dir / "submission_v7_pasketti.csv"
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
