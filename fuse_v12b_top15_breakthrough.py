"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v12b Proper Hexa-Backbone Residual-Boost
& Nested-OOF Calibrated Grandmaster Fusion.

Fixes the `sbin`-centroid wipe discovered in `v12` (`pasketti-word` zero-metadata audio manifold jumps
from -0.0247 -> +0.0818 GKF and +0.0201 -> +0.1368 5x5-RKF!) and builds:
  - `v12b_pword_clean_ridge`       : Proper 20,480d `pasketti-word` [L12 | L24 | Proj2048] De-Prompted Manifold
  - `v12b_hexa_clean_ridge`        : Unified 6-Backbone `[W2V + Pasketti-Phonetic + HuBERT + Pasketti-Word]` Manifold
  - `v12b_hexa_surg_log_bayes`     : Clean 6-Backbone Surgical Psychometric + Prosody + Lexical Log-Smearing Bayes
  - `v12b_hexa_resid_surg_boost`   : Top-Performing `v12b_hexa_surg_log_bayes` + 35k-dim Hexa-Manifold Residual Boost!

Evaluates Strictly Nested-OOF (`5x5-RKF` + `GroupKFold`) including fold-internal ensemble amplitude de-shrinkage,
and exports `data/submission_v12b_hexa_top15.csv` (Forum-Aligned Shared-School `0.85 * TR + 0.15 * TG` per Thread #125).
"""
from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold

from ablate_v9_breakthroughs import build_top8_whisper_biomarkers, build_whisper_dec_manifold, clean_audio_fold
from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from fuse_v10_omni_final import compute_quad_cat_item_residuals
from probe_v10_penta_backbone import build_v10_para_blocks
from train_v10_top15_grandmaster import (
    build_top12_v10_biomarkers,
    fit_apply_quad_asr_psychometrics,
    fit_apply_quad_latent_dt_imputer,
)
from train_v11_tabpfn_grandmaster import DynamicIpaLenDict
from train_v12_clip_mil_hexa_grandmaster import build_pasketti_word_biomarkers
from train_v6_surgical import build_surgical_student_table
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners
from train_v9_tri_backbone import fit_predict_logy


def build_proper_pasketti_word_manifold(
    sids: List[str],
    pw_idx: Dict[str, int],
    et: np.ndarray,
    ct: np.ndarray,
    es: np.ndarray,
    cs: np.ndarray,
) -> np.ndarray:
    """Builds 20,480d per-layer L2-normalized `[L12(1024) | L24(1024) | 0.7*Proj(2048)]` x `(3 tasks + 2 score_bins)`."""
    blocks = []
    for s in sids:
        i = pw_idx[s]
        vecs = []
        for ti in range(3):
            v = et[i, ti]
            if ct[i, ti] > 0:
                v1 = v[:1024] / max(float(np.linalg.norm(v[:1024])), 1e-8)
                v2 = v[1024:2048] / max(float(np.linalg.norm(v[1024:2048])), 1e-8)
                v3 = v[2048:] / max(float(np.linalg.norm(v[2048:])), 1e-8)
                vecs.extend([v1, v2, 0.70 * v3])
            else:
                vecs.extend([np.zeros(1024, dtype=np.float32), np.zeros(1024, dtype=np.float32), np.zeros(2048, dtype=np.float32)])
        for sb in range(2):
            v = es[i, sb]
            if cs[i, sb] > 0:
                v1 = v[:1024] / max(float(np.linalg.norm(v[:1024])), 1e-8)
                v2 = v[1024:2048] / max(float(np.linalg.norm(v[1024:2048])), 1e-8)
                v3 = v[2048:] / max(float(np.linalg.norm(v[2048:])), 1e-8)
                vecs.extend([v1, v2, 0.70 * v3])
            else:
                vecs.extend([np.zeros(1024, dtype=np.float32), np.zeros(1024, dtype=np.float32), np.zeros(2048, dtype=np.float32)])
        blocks.append(np.concatenate(vecs))
    return np.asarray(blocks, dtype=np.float64)


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")
    sub_fmt = load_csv(data_dir / "submission_format.csv")

    z12 = np.load(data_dir / "v12_hexa_mil_oof_cache.npz", allow_pickle=True)
    y = z12["y_train"]
    tr_sids = [s["subject_id"] for s in tr_s]
    te_sids = [s["subject_id"] for s in te_s]
    groups = np.array([s["school_id"] for s in tr_s])

    amap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "audio_features.csv")}
    wmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "w2v_clip_features.csv")}
    pmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "pasketti_clip_features.csv")}
    rmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "rhythm_mfcc_features.csv")}
    whmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "whisper_clip_features.csv")}
    pamap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "paralinguistic_clip_features.csv")}
    pwmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "pasketti_word_clip_features.csv")}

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

    para_npz = np.load(data_dir / "paralinguistic_student_emb.npz", allow_pickle=True)
    pa_sids = [str(x) for x in para_npz["subject_ids"]]
    pa_ht, pa_st = para_npz["hub_task_mean"], para_npz["ser_task_mean"]
    pa_hs, pa_ss = para_npz["hub_score_mean"], para_npz["ser_score_mean"]
    pa_tw, pa_sw = para_npz["task_w_sum"], para_npz["score_w_sum"]
    para_by_sid = {sid: (pa_ht[i], pa_st[i], pa_hs[i], pa_ss[i], pa_tw[i], pa_sw[i]) for i, sid in enumerate(pa_sids)}

    pw_npz = np.load(data_dir / "pasketti_word_student_emb.npz", allow_pickle=True)
    pw_sids = [str(x) for x in pw_npz["subject_ids"]]
    pw_idx = {sid: i for i, sid in enumerate(pw_sids)}
    pw_et, pw_ct, pw_es, pw_cs = pw_npz["emb_task_mean"], pw_npz["emb_task_cnt"], pw_npz["emb_score_mean"], pw_npz["emb_score_cnt"]

    c_by_s = defaultdict(list)
    for c in tr_c:
        c_by_s[c["subject_id"]].append(c)
    for c in te_c:
        c_by_s[c["subject_id"]].append(c)

    ipa_len = DynamicIpaLenDict()
    X_v6_tr, _ = build_surgical_student_table(tr_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_v6_te, _ = build_surgical_student_table(te_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_p8_tr, X_p8_te = build_top8_pasketti_biomarkers(tr_s, c_by_s, pmap), build_top8_pasketti_biomarkers(te_s, c_by_s, pmap)
    X_wh8_tr, X_wh8_te = build_top8_whisper_biomarkers(tr_s, c_by_s, whmap), build_top8_whisper_biomarkers(te_s, c_by_s, whmap)
    X_pa12_tr, X_pa12_te = build_top12_v10_biomarkers(tr_s, c_by_s, pamap), build_top12_v10_biomarkers(te_s, c_by_s, pamap)
    X_pw12_tr, X_pw12_te = build_pasketti_word_biomarkers(tr_s, c_by_s, pwmap), build_pasketti_word_biomarkers(te_s, c_by_s, pwmap)

    _, E_dual_tr = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    _, E_dual_te = build_fused_speech_manifold(te_sids, w_by_sid, p_by_sid)
    E_hub_tr, _ = build_v10_para_blocks(tr_sids, para_by_sid)
    E_hub_te, _ = build_v10_para_blocks(te_sids, para_by_sid)
    E_pw_tr = build_proper_pasketti_word_manifold(tr_sids, pw_idx, pw_et, pw_ct, pw_es, pw_cs)
    E_pw_te = build_proper_pasketti_word_manifold(te_sids, pw_idx, pw_et, pw_ct, pw_es, pw_cs)

    # Unified 6-Backbone Child-Speech Acoustic-Phonetic-Lexical Manifold (~34,800 dims!)
    E_hexa_tr = np.hstack([E_dual_tr, 0.35 * E_hub_tr, 0.35 * E_pw_tr])
    E_hexa_te = np.hstack([E_dual_te, 0.35 * E_hub_te, 0.35 * E_pw_te])
    E_wdec_tr, E_wdec_te = build_whisper_dec_manifold(tr_sids, wh_by_sid), build_whisper_dec_manifold(te_sids, wh_by_sid)

    vocab_prompts = sorted({(c["task"], (c.get("expected_text") or "").strip()) for c in tr_c})
    pr_idx = {p: i for i, p in enumerate(vocab_prompts)}
    P_tr = np.zeros((len(tr_s), len(vocab_prompts)), dtype=np.float64)
    P_te = np.zeros((len(te_s), len(vocab_prompts)), dtype=np.float64)
    for i, s in enumerate(tr_s):
        cs_l = c_by_s[s["subject_id"]]
        for c in cs_l:
            k = (c["task"], (c.get("expected_text") or "").strip())
            if k in pr_idx:
                P_tr[i, pr_idx[k]] += 1.0 / max(len(cs_l), 1)
    for i, s in enumerate(te_s):
        cs_l = c_by_s[s["subject_id"]]
        for c in cs_l:
            k = (c["task"], (c.get("expected_text") or "").strip())
            if k in pr_idx:
                P_te[i, pr_idx[k]] += 1.0 / max(len(cs_l), 1)

    dom_tr = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in tr_s])
    dom_te = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in te_s])
    is_wj4_tr = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in tr_s])
    is_wj4_te = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in te_s])

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))
    learners = make_learners()

    heads_12b = [
        "v12b_pword_clean_ridge",
        "v12b_hexa_clean_ridge",
        "v12b_hexa_surg_log_bayes",
        "v12b_hexa_resid_surg_boost",
    ]

    def run_12b(splits: List[Tuple[np.ndarray, np.ndarray]], is_grouped: bool):
        oof = {h: np.zeros(len(y)) for h in heads_12b}
        te_p = {h: np.zeros(len(te_s)) for h in heads_12b}
        cnt = np.zeros(len(y))
        n_tot = len(splits)

        for fi, (tri, vai) in enumerate(splits):
            fit_st = [tr_s[i] for i in tri]
            va_st = [tr_s[i] for i in vai]
            y_tr = y[tri]

            if is_grouped:
                in_sp = list(GroupKFold(4).split(fit_st, y_tr, groups[tri]))
            else:
                in_sp = list(KFold(4, shuffle=True, random_state=42 + fi).split(fit_st))

            irt_tr, irt_va, irt_te = compute_fold_irt_features(fit_st, [fit_st, va_st, te_s], c_by_s, amap, None)
            cal_tr, cal_va, cal_te = fit_apply_quad_asr_psychometrics(
                fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap, pamap
            )
            cat_tr, cat_va, cat_te = compute_quad_cat_item_residuals(
                fit_st, [fit_st, va_st, te_s], c_by_s, pmap, whmap, pamap, rmap, amap
            )

            Epw_tr, [Epw_va, Epw_te] = clean_audio_fold(
                E_pw_tr[tri], [E_pw_tr[vai], E_pw_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
            )
            Ehx_tr, [Ehx_va, Ehx_te] = clean_audio_fold(
                E_hexa_tr[tri], [E_hexa_tr[vai], E_hexa_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
            )
            Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(
                E_dual_tr[tri], [E_dual_tr[vai], E_dual_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
            )
            Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(
                E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
            )

            mpw = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Epw_tr, y_tr)
            mhx = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ehx_tr, y_tr)
            md = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
            mw = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ew_tr, y_tr)

            epw_va, epw_te = mpw.predict(Epw_va), mpw.predict(Epw_te)
            ehx_va, ehx_te = mhx.predict(Ehx_va), mhx.predict(Ehx_te)
            ed_va, ed_te = md.predict(Ed_va), md.predict(Ed_te)
            ew_va, ew_te = mw.predict(Ew_va), mw.predict(Ew_te)

            oof["v12b_pword_clean_ridge"][vai] += epw_va
            te_p["v12b_pword_clean_ridge"] += epw_te / n_tot
            oof["v12b_hexa_clean_ridge"][vai] += ehx_va
            te_p["v12b_hexa_clean_ridge"] += ehx_te / n_tot

            ed_oof = np.zeros(len(tri))
            ew_oof = np.zeros(len(tri))
            epw_oof = np.zeros(len(tri))
            for itr, iva in in_sp:
                ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
                ew_oof[iva] = RidgeCV(alphas=np.logspace(1.0, 5.5, 25), gcv_mode="eigen").fit(Ew_tr[itr], y_tr[itr]).predict(Ew_tr[iva])
                epw_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Epw_tr[itr], y_tr[itr]).predict(Epw_tr[iva])

            dt_tr, dt_va, dt_te = fit_apply_quad_latent_dt_imputer(
                [cal_tr, cal_va, cal_te],
                [X_p8_tr[tri], X_p8_tr[vai], X_p8_te],
                [X_wh8_tr[tri], X_wh8_tr[vai], X_wh8_te],
                [X_pa12_tr[tri], X_pa12_tr[vai], X_pa12_te],
                [ed_oof, ed_va, ed_te],
                [is_wj4_tr[tri], is_wj4_tr[vai], is_wj4_te],
            )

            Xhs_tr = np.hstack([X_v6_tr[tri], X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], X_pw12_tr[tri], irt_tr, cal_tr, dt_tr, cat_tr, ed_oof[:, None], ew_oof[:, None], epw_oof[:, None]])
            Xhs_va = np.hstack([X_v6_tr[vai], X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], X_pw12_tr[vai], irt_va, cal_va, dt_va, cat_va, ed_va[:, None], ew_va[:, None], epw_va[:, None]])
            Xhs_te = np.hstack([X_v6_te, X_p8_te, X_wh8_te, X_pa12_te, X_pw12_te, irt_te, cal_te, dt_te, cat_te, ed_te[:, None], ew_te[:, None], epw_te[:, None]])

            vp_s, tp_s = fit_predict_logy(learners["bayes"], Xhs_tr, y_tr, Xhs_va, Xhs_te)
            oof["v12b_hexa_surg_log_bayes"][vai] += vp_s
            te_p["v12b_hexa_surg_log_bayes"] += tp_s / n_tot

            # Inner 4-fold OOF of `v12b_hexa_surg_log_bayes` -> Residual-Boosted 35k-dim Hexa Speech Manifold!
            bs_oof = np.zeros(len(tri))
            for itr, iva in in_sp:
                bs_oof[iva], _ = fit_predict_logy(learners["bayes"], Xhs_tr[itr], y_tr[itr], Xhs_tr[iva], Xhs_tr[iva[:1]])
            m_res_hx = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ehx_tr, y_tr - bs_oof)
            oof["v12b_hexa_resid_surg_boost"][vai] += vp_s + 0.65 * m_res_hx.predict(Ehx_va)
            te_p["v12b_hexa_resid_surg_boost"] += (tp_s + 0.65 * m_res_hx.predict(Ehx_te)) / n_tot

            cnt[vai] += 1.0

        return {h: oof[h] / np.maximum(cnt, 1.0) for h in heads_12b}, te_p

    print("Training 4 Proper v12b Hexa-Backbone Heads across 30 folds...", flush=True)
    og_b, tg_b = run_12b(gkf, True)
    or_b, tr_b = run_12b(rkf, False)
    for h in heads_12b:
        print(f"  [{h:28s}] GroupKFold R2 = {r2_score(y, og_b[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_b[h]):.5f}", flush=True)

    all_names = [str(x) for x in z12["names"]] + heads_12b
    G_all = np.column_stack([z12["oof_g_mat"]] + [og_b[h] for h in heads_12b])
    R_all = np.column_stack([z12["oof_r_mat"]] + [or_b[h] for h in heads_12b])
    TG_all = np.column_stack([z12["te_g_mat"]] + [tg_b[h] for h in heads_12b])
    TR_all = np.column_stack([z12["te_r_mat"]] + [tr_b[h] for h in heads_12b])

    np.savez_compressed(
        data_dir / "v12b_full_74_oof_cache.npz",
        y_train=y,
        names=np.array(all_names),
        oof_g_mat=G_all,
        oof_r_mat=R_all,
        te_g_mat=TG_all,
        te_r_mat=TR_all,
    )

    # Curate Sharp Orthogonal Champions across ALL 6 Speech Backbones & ALL 7 Model Families (zero weak heads!):
    v10_15 = [
        "vA_v6_lgb", "vA_v6_xgb", "vB_core_knn", "v9_audio_dual_clean", "v9_surg_log_bayes",
        "v10_audio_quad_clean", "v10_core_log_bayes", "v10_surg_bayes", "v10_surg_log_bayes",
        "v10_surg_lgb", "v10_surg_cat", "v10_gpu_gated_resnet_core", "v10_resid_quad_boost",
        "v10_item_7ch_log", "vG_catadj_log_bayes",
    ]
    v12b_champs = [
        "vA_v6_lgb",
        "vA_v6_xgb",
        "vB_core_knn",
        "v10_surg_cat",
        "v10_core_log_bayes",
        "v10_surg_log_bayes",
        "v10_gpu_gated_resnet_core",
        "v10_resid_quad_boost",
        "v10_item_7ch_log",
        "vG_catadj_log_bayes",
        "v11_tabpfn_resid_audio",
        "v12_hexa_surg_lgb",
        "v12b_hexa_clean_ridge",
        "v12b_hexa_surg_log_bayes",
        "v12b_hexa_resid_surg_boost",
    ]

    def eval_pool(cols: List[str], reg: float, gkf_w: float, calibrate_amp: bool = False):
        idx = [all_names.index(c) for c in cols]
        Gs, Rs = G_all[:, idx], R_all[:, idx]
        TGs, TRs = TG_all[:, idx], TR_all[:, idx]
        M = len(idx)
        u = np.ones(M) / M

        def fit_w(Gt, Rt, yt):
            def loss(w):
                w = np.maximum(w, 0.0)
                w /= max(float(w.sum()), 1e-9)
                return -(gkf_w * r2_score(yt, Gt @ w) + (1.0 - gkf_w) * r2_score(yt, Rt @ w)) + reg * float(np.sum((w - u) ** 2))
            res = minimize(loss, u.copy(), bounds=[(0.0, 1.0)] * M)
            w = np.maximum(res.x, 0.0)
            return w / w.sum()

        ng = np.zeros(len(y))
        for tri, vai in gkf:
            w = fit_w(Gs[tri], Rs[tri], y[tri])
            p_va = Gs[vai] @ w
            if calibrate_amp:
                p_tr = Gs[tri] @ w
                cal = Ridge(alpha=25.0).fit(np.column_stack([p_tr, is_wj4_tr[tri]]), y[tri])
                p_va = cal.predict(np.column_stack([p_va, is_wj4_tr[vai]]))
            ng[vai] = p_va

        nr = np.zeros(len(y))
        cr = np.zeros(len(y))
        for tri, vai in rkf:
            w = fit_w(Gs[tri], Rs[tri], y[tri])
            p_va = Rs[vai] @ w
            if calibrate_amp:
                p_tr = Rs[tri] @ w
                cal = Ridge(alpha=25.0).fit(np.column_stack([p_tr, is_wj4_tr[tri]]), y[tri])
                p_va = cal.predict(np.column_stack([p_va, is_wj4_tr[vai]]))
            nr[vai] += p_va
            cr[vai] += 1.0

        wf = fit_w(Gs, Rs, y)
        return r2_score(y, ng), r2_score(y, nr / cr), wf, Gs, Rs, TGs, TRs

    ng10, nr10, _, _, _, _, _ = eval_pool(v10_15, reg=0.65, gkf_w=0.55, calibrate_amp=False)
    print(f"\n[SUBMITTED v10.5 (id-9729, Public LB = 0.3718)] STRICT NESTED-OOF: GKF={ng10:.5f} | RKF={nr10:.5f}")

    best_comb = -1e9
    best_tuple = None
    for cal_flag in (False, True):
        for reg in (0.15, 0.35, 0.65):
            ng, nr, wf, Gs, Rs, TGs, TRs = eval_pool(v12b_champs, reg=reg, gkf_w=0.35, calibrate_amp=cal_flag)
            comb = 0.30 * ng + 0.70 * nr
            print(
                f"  [v12b 15-Champ reg={reg:4.2f} cal={str(cal_flag):5s}] "
                f"NESTED GKF={ng:.5f} ({ng-ng10:+.5f}) | NESTED RKF={nr:.5f} ({nr-nr10:+.5f})"
            )
            if comb > best_comb:
                best_comb = comb
                best_tuple = (reg, cal_flag, ng, nr, wf, Gs, Rs, TGs, TRs)

    assert best_tuple is not None
    reg_b, cal_b, ng_b, nr_b, wf_b, Gs_b, Rs_b, TGs_b, TRs_b = best_tuple
    print(f"\n>>> WINNER v12b (reg={reg_b:.2f}, cal={cal_b}, Nested GKF={ng_b:.5f}, Nested RKF={nr_b:.5f}):")
    print({v12b_champs[k]: round(float(wf_b[k]), 3) for k in range(len(v12b_champs)) if wf_b[k] >= 0.01})

    # Forum-Aligned Shared-School Test Blend (`0.85 * TR + 0.15 * TG`, eliminating GroupKFold Fold-0 school-5 starvation!)
    raw_te = 0.15 * (TGs_b @ wf_b) + 0.85 * (TRs_b @ wf_b)
    if cal_b:
        raw_oof = 0.15 * (Gs_b @ wf_b) + 0.85 * (Rs_b @ wf_b)
        cal_final = Ridge(alpha=25.0).fit(np.column_stack([raw_oof, is_wj4_tr]), y)
        raw_te = cal_final.predict(np.column_stack([raw_te, is_wj4_te]))
        print(f"    Calibrated slope={cal_final.coef_[0]:.4f}, wj4_adj={cal_final.coef_[1]:+.4f}")

    blend_te = np.clip(raw_te, float(y.min()) - 3.0, float(y.max()) + 3.0)
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_path = data_dir / "submission_v12b_hexa_top15.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])

    # Compare correlation & RMS delta vs id-9729 (`submission_v10_penta_grandmaster.csv`)
    old_rows = load_csv(data_dir / "submission_v10_penta_grandmaster.csv")
    old_p = np.array([float(r["outcome_score"]) for r in old_rows])
    new_p = np.array([pm_out[r["subject_id"]] for r in sub_fmt])
    corr_old = float(np.corrcoef(old_p, new_p)[0, 1])
    rms_diff = float(np.sqrt(np.mean((old_p - new_p) ** 2)))
    print(
        f"WROTE {out_path} ({len(sub_fmt)} rows, mean={new_p.mean():.2f}, std={new_p.std():.2f}, "
        f"range=[{new_p.min():.2f}, {new_p.max():.2f}], corr_vs_v10.5={corr_old:.4f}, rms_delta={rms_diff:.3f}, elapsed={time.time()-t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
