"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v9 Tri-Backbone Grandmaster Stack.

100% Zero Test-Set Leakage (every IRT parameter, Rank-Gauss quantile, De-Prompting basis `M_word`,
Nyquist/Instrument domain centroid, Cross-Modal `deletion_theta` imputer, and neural speech head
is fit STRICTLY inside each training fold `tr_idx`!).

Key Algorithmic Breakthroughs over `v8` (`id-9586`, Public LB R2 = 0.3698, Rank #88):
  1. Prompt-Deconfounded (`E - P @ M_word`, gamma=40) & Codec/Instrument-Centered 10,496d
     `[Wav2Vec2 + Pasketti Child WavLM]` Speech Manifold (`GroupKFold R2: 0.1379 -> 0.15152`!).
  2. Parallel Teacher-Forced `openai/whisper-small.en` Top-8 Lexical & Utterance-Completion Biomarkers
     (`whisp_nll_sum_phono`, `whisp_nll_c0`, `whisp_top1_acc_c0`, `whisp_content_prob`, `whisp_eot_prob`,
     `sentence_repetition` word-recall) + Damped `Whisper Dec-L12` Prompt-Cross-Attention Residual Head.
  3. Tri-ASR Continuous Partial-Credit Newton-Raphson MAP 2PL-IRT (incorporating Whisper word-level
     recall on 8-14 word `sentence_repetition` items) + Grade/Start-Point Administered-Difficulty
     Calibration (`r = -0.4148` with `v8` residuals on KTEA-3 deletion!).
  4. Cross-Modal Latent `deletion_theta` Imputer solving the 43.4%-SSE `ktea3_NO_dt` subgroup bottleneck.
  5. Multi-Link Convex Retransformation Heads (`Linear y`, `Log y` Duan Smearing, and `Inverse-Sqrt y^-0.5`
     Smearing for extreme 125-148 right-tail readers!) + Separate-Instrument Specialist Models (`WJ-4` / `KTEA-3`)
     + 6-Channel Tri-ASR Student x Item Tensor, fused with `v8` OOF cache (`data/v9_tri_oof_cache.npz`).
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
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold

from ablate_v9_breakthroughs import (
    build_top8_whisper_biomarkers,
    build_whisper_dec_manifold,
    clean_audio_fold,
    fit_apply_latent_dt_imputer,
    fit_apply_tri_asr_and_startpoint_psychometrics,
)
from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from train_v6_surgical import build_surgical_student_table
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners


def fit_predict_invsqrt(learner_fn, Xtr: np.ndarray, y_tr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Power-link `z = y^(-0.5)` regression with fold-internal moment-matched smearing retransformation!
    Captures stronger right-tail convexity (`y in 125..148`) than `log(y)`.
    """
    z_tr = 1.0 / np.sqrt(np.maximum(y_tr, 35.0))
    mdl = learner_fn().fit(Xtr, z_tr)
    z_hat_tr = np.clip(mdl.predict(Xtr), 0.055, 0.20)
    raw_tr = 1.0 / (z_hat_tr * z_hat_tr)
    # Exact least-squares multiplicative smearing factor on training fold
    smear = float(np.dot(y_tr, raw_tr) / max(float(np.dot(raw_tr, raw_tr)), 1e-9))
    z_va = np.clip(mdl.predict(Xva), 0.055, 0.20)
    z_te = np.clip(mdl.predict(Xte), 0.055, 0.20)
    return (1.0 / (z_va * z_va)) * smear, (1.0 / (z_te * z_te)) * smear


def fit_predict_logy(learner_fn, Xtr: np.ndarray, y_tr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ly_tr = np.log(np.maximum(y_tr, 35.0))
    mdl = learner_fn().fit(Xtr, ly_tr)
    smear = float(np.mean(np.exp(ly_tr - mdl.predict(Xtr))))
    return np.exp(mdl.predict(Xva)) * smear, np.exp(mdl.predict(Xte)) * smear


def run_v9_cv(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    is_grouped: bool,
    tr_s: List[Dict[str, str]],
    te_s: List[Dict[str, str]],
    y_train: np.ndarray,
    groups: np.ndarray,
    X_v6_tr: np.ndarray,
    X_v6_te: np.ndarray,
    X_p8_tr: np.ndarray,
    X_p8_te: np.ndarray,
    X_wh8_tr: np.ndarray,
    X_wh8_te: np.ndarray,
    E_dual_tr: np.ndarray,
    E_dual_te: np.ndarray,
    E_wdec_tr: np.ndarray,
    E_wdec_te: np.ndarray,
    P_tr: np.ndarray,
    P_te: np.ndarray,
    dom_tr: np.ndarray,
    dom_te: np.ndarray,
    c_by_s: Dict[str, List[Dict[str, str]]],
    amap: Dict[str, Dict[str, float]],
    wmap: Dict[str, Dict[str, float]],
    pmap: Dict[str, Dict[str, float]],
    whmap: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = make_learners()
    heads = [
        "v9_audio_dual_clean",
        "v9_audio_dual_log",
        "v9_core_bayes",
        "v9_core_log_bayes",
        "v9_core_invsqrt_bayes",
        "v9_core_svr",
        "v9_surg_bayes",
        "v9_surg_log_bayes",
        "v9_surg_invsqrt_bayes",
        "v9_surg_ridge",
        "v9_surg_huber",
        "v9_surg_cat",
        "v9_surg_lgb",
        "v9_surg_log_lgb",
        "v9_surg_xgb",
        "v9_spec_inst_bayes",
        "v9_spec_inst_log_bayes",
        "v9_spec_inst_invsqrt_bayes",
        "v9_resid_tri_boost",
        "v9_item_6ch_linear",
        "v9_item_6ch_log",
    ]
    oof = {h: np.zeros(len(y_train)) for h in heads}
    te_pred = {h: np.zeros(len(te_s)) for h in heads}
    cnt = np.zeros(len(y_train))
    n_tot = len(splits)

    is_wj4_tr = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in tr_s])
    is_wj4_te = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in te_s])

    for fi, (tri, vai) in enumerate(splits):
        fit_st = [tr_s[i] for i in tri]
        va_st = [tr_s[i] for i in vai]
        y_tr = y_train[tri]
        ly_tr = np.log(np.maximum(y_tr, 35.0))

        irt_tr, irt_va, irt_te = compute_fold_irt_features(fit_st, [fit_st, va_st, te_s], c_by_s, amap, None)
        cal_tr, cal_va, cal_te = fit_apply_tri_asr_and_startpoint_psychometrics(
            fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap
        )

        # Prompt-Deconfounded + Nyquist/Instrument-Centered Neural Speech Manifolds
        Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(
            E_dual_tr[tri], [E_dual_tr[vai], E_dual_te],
            P_tr[tri], [P_tr[vai], P_te],
            dom_tr[tri], [dom_tr[vai], dom_te],
        )
        Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(
            E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te],
            P_tr[tri], [P_tr[vai], P_te],
            dom_tr[tri], [dom_tr[vai], dom_te],
        )

        if is_grouped:
            in_splits = list(GroupKFold(n_splits=4).split(Ed_tr, y_tr, groups[tri]))
        else:
            in_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fi).split(Ed_tr))

        # Pure De-Prompted 10.5k Audio Heads (Linear + Log-Target Duan Smearing!)
        md_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
        ed_va, ed_te = md_full.predict(Ed_va), md_full.predict(Ed_te)
        oof["v9_audio_dual_clean"][vai] += ed_va
        te_pred["v9_audio_dual_clean"] += ed_te / n_tot

        md_log = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, ly_tr)
        sm_aud = float(np.mean(np.exp(ly_tr - md_log.predict(Ed_tr))))
        ed_log_va = np.exp(md_log.predict(Ed_va)) * sm_aud
        ed_log_te = np.exp(md_log.predict(Ed_te)) * sm_aud
        oof["v9_audio_dual_log"][vai] += ed_log_va
        te_pred["v9_audio_dual_log"] += ed_log_te / n_tot

        # Matched-regime nested OOF for clean `ed_oof` ONLY (no noisy `ew_oof` dilution!)
        ed_oof = np.zeros(len(tri))
        for itr, iva in in_splits:
            ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(
                Ed_tr[itr], y_tr[itr]
            ).predict(Ed_tr[iva])

        # Cross-modal Latent Deletion-Theta Imputer (`ktea3_NO_dt` 43.4% SSE unlock!)
        dt_imp_tr, dt_imp_va, dt_imp_te = fit_apply_latent_dt_imputer(
            [cal_tr, cal_va, cal_te],
            [X_p8_tr[tri], X_p8_tr[vai], X_p8_te],
            [X_wh8_tr[tri], X_wh8_tr[vai], X_wh8_te],
            [ed_oof, ed_va, ed_te],
            [is_wj4_tr[tri], is_wj4_tr[vai], is_wj4_te],
        )

        # Compact Core View (68 high-purity psychometric + Tri-ASR + clean audio cols)
        Xcore_tr = np.hstack([irt_tr[:, :19], cal_tr, dt_imp_tr, X_p8_tr[tri], X_wh8_tr[tri], ed_oof[:, None]])
        Xcore_va = np.hstack([irt_va[:, :19], cal_va, dt_imp_va, X_p8_tr[vai], X_wh8_tr[vai], ed_va[:, None]])
        Xcore_te = np.hstack([irt_te[:, :19], cal_te, dt_imp_te, X_p8_te, X_wh8_te, ed_te[:, None]])

        mc_b = learners["bayes"]().fit(Xcore_tr, y_tr)
        oof["v9_core_bayes"][vai] += mc_b.predict(Xcore_va)
        te_pred["v9_core_bayes"] += mc_b.predict(Xcore_te) / n_tot

        vp, tp = fit_predict_logy(learners["bayes"], Xcore_tr, y_tr, Xcore_va, Xcore_te)
        oof["v9_core_log_bayes"][vai] += vp
        te_pred["v9_core_log_bayes"] += tp / n_tot

        vp, tp = fit_predict_invsqrt(learners["bayes"], Xcore_tr, y_tr, Xcore_va, Xcore_te)
        oof["v9_core_invsqrt_bayes"][vai] += vp
        te_pred["v9_core_invsqrt_bayes"] += tp / n_tot

        mc_svr = learners["svr_rbf"]().fit(Xcore_tr, y_tr)
        oof["v9_core_svr"][vai] += mc_svr.predict(Xcore_va)
        te_pred["v9_core_svr"] += mc_svr.predict(Xcore_te) / n_tot

        # Surgical Full v9 View (clean `ed_oof` without `ew_oof` noise!)
        Xsurg_tr = np.hstack([X_v6_tr[tri], X_p8_tr[tri], X_wh8_tr[tri], irt_tr, cal_tr, dt_imp_tr, ed_oof[:, None]])
        Xsurg_va = np.hstack([X_v6_tr[vai], X_p8_tr[vai], X_wh8_tr[vai], irt_va, cal_va, dt_imp_va, ed_va[:, None]])
        Xsurg_te = np.hstack([X_v6_te, X_p8_te, X_wh8_te, irt_te, cal_te, dt_imp_te, ed_te[:, None]])

        for h_nm, lrn_k in (
            ("v9_surg_bayes", "bayes"),
            ("v9_surg_ridge", "ridge"),
            ("v9_surg_huber", "huber"),
            ("v9_surg_cat", "cat"),
            ("v9_surg_lgb", "lgb"),
            ("v9_surg_xgb", "xgb"),
        ):
            ms = learners[lrn_k]().fit(Xsurg_tr, y_tr)
            oof[h_nm][vai] += ms.predict(Xsurg_va)
            te_pred[h_nm] += ms.predict(Xsurg_te) / n_tot

        vp, tp = fit_predict_logy(learners["bayes"], Xsurg_tr, y_tr, Xsurg_va, Xsurg_te)
        oof["v9_surg_log_bayes"][vai] += vp
        te_pred["v9_surg_log_bayes"] += tp / n_tot

        vp, tp = fit_predict_invsqrt(learners["bayes"], Xsurg_tr, y_tr, Xsurg_va, Xsurg_te)
        oof["v9_surg_invsqrt_bayes"][vai] += vp
        te_pred["v9_surg_invsqrt_bayes"] += tp / n_tot

        vp, tp = fit_predict_logy(learners["lgb"], Xsurg_tr, y_tr, Xsurg_va, Xsurg_te)
        oof["v9_surg_log_lgb"][vai] += vp
        te_pred["v9_surg_log_lgb"] += tp / n_tot

        # Separate-Instrument Specialist Models (Pure WJ-4 vs Pure KTEA-3 — eliminates 4:1 slope shrinkage!)
        for h_nm, mode in (
            ("v9_spec_inst_bayes", "lin"),
            ("v9_spec_inst_log_bayes", "log"),
            ("v9_spec_inst_invsqrt_bayes", "invsqrt"),
        ):
            vp_s = np.zeros(len(vai))
            tp_s = np.zeros(len(te_s))
            for rv in (0.0, 1.0):
                mtr = is_wj4_tr[tri] == rv
                mva = is_wj4_tr[vai] == rv
                mte = is_wj4_te == rv
                if mode == "lin":
                    sm_m = learners["bayes"]().fit(Xcore_tr[mtr], y_tr[mtr])
                    if np.any(mva):
                        vp_s[mva] = sm_m.predict(Xcore_va[mva])
                    if np.any(mte):
                        tp_s[mte] = sm_m.predict(Xcore_te[mte])
                elif mode == "log":
                    v_sub, t_sub = fit_predict_logy(
                        learners["bayes"], Xcore_tr[mtr], y_tr[mtr],
                        Xcore_va[mva] if np.any(mva) else Xcore_tr[:1],
                        Xcore_te[mte] if np.any(mte) else Xcore_tr[:1],
                    )
                    if np.any(mva):
                        vp_s[mva] = v_sub
                    if np.any(mte):
                        tp_s[mte] = t_sub
                else:
                    v_sub, t_sub = fit_predict_invsqrt(
                        learners["bayes"], Xcore_tr[mtr], y_tr[mtr],
                        Xcore_va[mva] if np.any(mva) else Xcore_tr[:1],
                        Xcore_te[mte] if np.any(mte) else Xcore_tr[:1],
                    )
                    if np.any(mva):
                        vp_s[mva] = v_sub
                    if np.any(mte):
                        tp_s[mte] = t_sub
            oof[h_nm][vai] += vp_s
            te_pred[h_nm] += tp_s / n_tot

        # True-OOF Tri-Backbone Residual Booster (Damped DePrompted Dual-Audio + Whisper Dec-L12!)
        X_noemb_tr = np.hstack([X_v6_tr[tri], X_p8_tr[tri], X_wh8_tr[tri], irt_tr, cal_tr, dt_imp_tr])
        X_noemb_va = np.hstack([X_v6_tr[vai], X_p8_tr[vai], X_wh8_tr[vai], irt_va, cal_va, dt_imp_va])
        X_noemb_te = np.hstack([X_v6_te, X_p8_te, X_wh8_te, irt_te, cal_te, dt_imp_te])

        in_tab = np.zeros(len(tri))
        for itr, iva in in_splits:
            ib = learners["bayes"]().fit(X_noemb_tr[itr], y_tr[itr]).predict(X_noemb_tr[iva])
            il = learners["lgb"]().fit(X_noemb_tr[itr], y_tr[itr]).predict(X_noemb_tr[iva])
            in_tab[iva] = 0.55 * ib + 0.45 * il
        res_tr = y_tr - in_tab
        rd_m = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ed_tr, res_tr)
        rw_m = RidgeCV(alphas=np.logspace(1.5, 5.5, 30), gcv_mode="eigen").fit(Ew_tr, res_tr)

        mb_f = learners["bayes"]().fit(X_noemb_tr, y_tr)
        ml_f = learners["lgb"]().fit(X_noemb_tr, y_tr)
        anch_va = 0.55 * mb_f.predict(X_noemb_va) + 0.45 * ml_f.predict(X_noemb_va)
        anch_te = 0.55 * mb_f.predict(X_noemb_te) + 0.45 * ml_f.predict(X_noemb_te)
        oof["v9_resid_tri_boost"][vai] += anch_va + 0.58 * rd_m.predict(Ed_va) + 0.14 * rw_m.predict(Ew_va)
        te_pred["v9_resid_tri_boost"] += (anch_te + 0.58 * rd_m.predict(Ed_te) + 0.14 * rw_m.predict(Ew_te)) / n_tot

        # 6-Channel Tri-ASR Student x Item Routing Tensor (Linear + Log-Target Duan Smearing!)
        items = sorted({(s["instrument"], c["task"], c["expected_text"]) for s in fit_st for c in c_by_s[s["subject_id"]]})
        it_idx = {it: i for i, it in enumerate(items)}
        K = len(items)

        def _mk_6ch(st_list):
            M = np.zeros((len(st_list), 6 * K), dtype=np.float64)
            for ri, s in enumerate(st_list):
                inst = s["instrument"]
                for c in c_by_s[s["subject_id"]]:
                    key = (inst, c["task"], c["expected_text"])
                    if key not in it_idx:
                        continue
                    j = it_idx[key]
                    M[ri, j] = 1.0
                    sc = _safe_float(c.get("item_score", ""))
                    pm = pmap.get(c["filename"])
                    wh = whmap.get(c["filename"])
                    af = amap.get(c["filename"])
                    psim = pm["pask_window_sim"] if (pm and pm["pask_non_empty"] > 0.5) else 0.0
                    wrec = (0.5 * wh["whisp_prob_mean"] + 0.5 * wh["whisp_top1_acc"]) if wh else 0.0
                    act = af["active_speech_sec"] if af else 1.0
                    if not math.isnan(sc):
                        if sc >= 0.5:
                            M[ri, K + j] = 1.0
                            M[ri, 4 * K + j] = 1.0 / (0.5 + act)
                        else:
                            M[ri, 2 * K + j] = 1.0
                    M[ri, 3 * K + j] = psim
                    M[ri, 5 * K + j] = wrec
            return M

        Mtr, Mva, Mte = _mk_6ch(fit_st), _mk_6ch(va_st), _mk_6ch(te_s)
        m_it = RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Mtr, y_tr)
        oof["v9_item_6ch_linear"][vai] += m_it.predict(Mva)
        te_pred["v9_item_6ch_linear"] += m_it.predict(Mte) / n_tot

        m_itl = RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Mtr, ly_tr)
        sm_it = float(np.mean(np.exp(ly_tr - m_itl.predict(Mtr))))
        oof["v9_item_6ch_log"][vai] += np.exp(m_itl.predict(Mva)) * sm_it
        te_pred["v9_item_6ch_log"] += (np.exp(m_itl.predict(Mte)) * sm_it) / n_tot

        cnt[vai] += 1.0

    return {h: oof[h] / np.maximum(cnt, 1.0) for h in heads}, te_pred


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")
    sub_fmt = load_csv(data_dir / "submission_format.csv")
    y_map = {r["subject_id"]: float(r["outcome_score"]) for r in load_csv(data_dir / "train_labels.csv")}

    tr_sids = [s["subject_id"] for s in tr_s]
    te_sids = [s["subject_id"] for s in te_s]
    y = np.array([y_map[sid] for sid in tr_sids], dtype=np.float64)
    groups = np.array([s["school_id"] for s in tr_s])

    amap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "audio_features.csv")}
    wmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "w2v_clip_features.csv")}
    pmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "pasketti_clip_features.csv")}
    rmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "rhythm_mfcc_features.csv")}
    whmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "whisper_clip_features.csv")}

    w_npz = np.load(data_dir / "w2v_student_task_emb.npz", allow_pickle=True)
    w_sids = [str(x) for x in w_npz["subject_ids"]]
    w_em, w_ct = w_npz["emb_mean"], w_npz["emb_cnt"]
    w_by_sid = {sid: (w_em[i], w_ct[i]) for i, sid in enumerate(w_sids)}

    p_npz = np.load(data_dir / "pasketti_student_emb.npz", allow_pickle=True)
    p_sids = [str(x) for x in p_npz["subject_ids"]]
    p_et, p_ct, p_es, p_cs = p_npz["emb_task_mean"], p_npz["emb_task_cnt"], p_npz["emb_score_mean"], p_npz["emb_score_cnt"]
    p_by_sid = {sid: (p_et[i], p_ct[i], p_es[i], p_cs[i]) for i, sid in enumerate(p_sids)}

    wh_npz = np.load(data_dir / "whisper_student_emb.npz", allow_pickle=True)
    wh_sids = [str(x) for x in wh_npz["subject_ids"]]
    wh_et, wh_ct, wh_es, wh_cs = wh_npz["emb_task_mean"], wh_npz["emb_task_cnt"], wh_npz["emb_score_mean"], wh_npz["emb_score_cnt"]
    wh_by_sid = {sid: (wh_et[i], wh_ct[i], wh_es[i], wh_cs[i]) for i, sid in enumerate(wh_sids)}

    c_by_s = defaultdict(list)
    utxt = set()
    for c in tr_c + te_c:
        c_by_s[c["subject_id"]].append(c)
        utxt.add((c.get("expected_text") or "").strip())
    ipa_len = {t: len(eng_to_ipa.convert(t, stress_marks=False, keep_punct=False).replace(" ", "")) for t in utxt if t}

    X_v6_tr, _ = build_surgical_student_table(tr_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_v6_te, _ = build_surgical_student_table(te_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_p8_tr = build_top8_pasketti_biomarkers(tr_s, c_by_s, pmap)
    X_p8_te = build_top8_pasketti_biomarkers(te_s, c_by_s, pmap)
    X_wh8_tr = build_top8_whisper_biomarkers(tr_s, c_by_s, whmap)
    X_wh8_te = build_top8_whisper_biomarkers(te_s, c_by_s, whmap)

    _, E_dual_tr = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    _, E_dual_te = build_fused_speech_manifold(te_sids, w_by_sid, p_by_sid)
    E_wdec_tr = build_whisper_dec_manifold(tr_sids, wh_by_sid)
    E_wdec_te = build_whisper_dec_manifold(te_sids, wh_by_sid)

    vocab_prompts = sorted({(c["task"], (c.get("expected_text") or "").strip()) for c in tr_c + te_c})
    pr_idx = {p: i for i, p in enumerate(vocab_prompts)}
    P_tr = np.zeros((len(tr_s), len(vocab_prompts)), dtype=np.float64)
    P_te = np.zeros((len(te_s), len(vocab_prompts)), dtype=np.float64)
    for i, s in enumerate(tr_s):
        cs = c_by_s[s["subject_id"]]
        for c in cs:
            P_tr[i, pr_idx[(c["task"], (c.get("expected_text") or "").strip())]] += 1.0 / max(len(cs), 1)
    for i, s in enumerate(te_s):
        cs = c_by_s[s["subject_id"]]
        for c in cs:
            P_te[i, pr_idx[(c["task"], (c.get("expected_text") or "").strip())]] += 1.0 / max(len(cs), 1)

    dom_tr = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in tr_s])
    dom_te = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in te_s])

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    print("Training 21-Head Zero-Leakage v9 Tri-Backbone Stack across 30 CV folds...", flush=True)
    og_v9, tg_v9 = run_v9_cv(
        gkf, True, tr_s, te_s, y, groups,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te,
        E_dual_tr, E_dual_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, amap, wmap, pmap, whmap,
    )
    or_v9, tr_v9 = run_v9_cv(
        rkf, False, tr_s, te_s, y, groups,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te,
        E_dual_tr, E_dual_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, amap, wmap, pmap, whmap,
    )

    v9_names = list(og_v9.keys())
    for h in v9_names:
        print(f"  [{h:26s}] GroupKFold R2 = {r2_score(y, og_v9[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_v9[h]):.5f}")

    z8 = np.load(data_dir / "v8_super_oof_cache.npz", allow_pickle=True)
    all_names = [str(x) for x in z8["names"]] + v9_names
    G_all = np.column_stack([z8["oof_g_mat"]] + [og_v9[h] for h in v9_names])
    R_all = np.column_stack([z8["oof_r_mat"]] + [or_v9[h] for h in v9_names])
    TG_all = np.column_stack([z8["te_g_mat"]] + [tg_v9[h] for h in v9_names])
    TR_all = np.column_stack([z8["te_r_mat"]] + [tr_v9[h] for h in v9_names])

    np.savez_compressed(
        data_dir / "v9_tri_oof_cache.npz",
        y_train=y,
        names=np.array(all_names),
        oof_g_mat=G_all,
        oof_r_mat=R_all,
        te_g_mat=TG_all,
        te_r_mat=TR_all,
    )

    def fit_simplex_weights(Gm: np.ndarray, Rm: np.ndarray) -> np.ndarray:
        M = Gm.shape[1]

        def loss(w: np.ndarray) -> float:
            w = np.maximum(w, 0.0)
            w /= max(float(w.sum()), 1e-9)
            return -(0.54 * r2_score(y, Gm @ w) + 0.46 * r2_score(y, Rm @ w)) + 0.0040 * float(
                np.sum((w - 1.0 / M) ** 2)
            )

        res = minimize(loss, np.ones(M) / M, bounds=[(0.0, 1.0)] * M)
        w = np.maximum(res.x, 0.0)
        return w / w.sum()

    w_opt = fit_simplex_weights(G_all, R_all)
    oof_g_ens = G_all @ w_opt
    oof_r_ens = R_all @ w_opt
    print(
        f"\n>>> v9 TRI-BACKBONE SUPER-STACK: GroupKFold R2 = {r2_score(y, oof_g_ens):.5f} | "
        f"5x5-RKF R2 = {r2_score(y, oof_r_ens):.5f} (elapsed={time.time()-t0:.1f}s)"
    )
    print("Active weights:", {k: round(float(v), 3) for k, v in zip(all_names, w_opt) if v >= 0.01})

    # Also verify strictly out-of-fold meta-stacking R2 (zero meta-overfit check!)
    nested_oof = np.zeros(len(y))
    for tri, vai in gkf:
        M = G_all.shape[1]

        def f_fold(wf):
            wf = np.maximum(wf, 0.0)
            wf /= max(float(wf.sum()), 1e-9)
            return -(0.54 * r2_score(y[tri], G_all[tri] @ wf) + 0.46 * r2_score(y[tri], R_all[tri] @ wf)) + 0.0060 * float(
                np.sum((wf - 1.0 / M) ** 2)
            )

        rf = minimize(f_fold, np.ones(M) / M, bounds=[(0.0, 1.0)] * M)
        wf = np.maximum(rf.x, 0.0)
        wf /= wf.sum()
        nested_oof[vai] = G_all[vai] @ wf
    print(f">>> Strictly Nested-OOF Meta GroupKFold R2 = {r2_score(y, nested_oof):.5f}")

    blend_te = np.clip(0.46 * (TG_all @ w_opt) + 0.54 * (TR_all @ w_opt), float(y.min()) - 3.0, float(y.max()) + 3.0)
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_path = data_dir / "submission_v9_tri_backbone.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])
    print(f"WROTE {out_path} ({len(sub_fmt)} rows, mean={blend_te.mean():.2f}, std={blend_te.std():.2f}, min={blend_te.min():.2f}, max={blend_te.max():.2f})")


if __name__ == "__main__":
    main()
