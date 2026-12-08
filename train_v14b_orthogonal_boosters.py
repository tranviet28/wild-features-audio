"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v14b 5 Orthogonal Non-Linear & Clip-Level
Hepta-Backbone Boosters (`88 -> 93` Zero-Leakage Heads in `data/v14b_hepta_93_oof_cache.npz`):

  1. `v14b_tabpfn_resid_hepta_audio`: 7-Backbone Upgrade of `v11_tabpfn_resid_audio` — `PriorLabs-TabPFN v2`
     trained directly on the speech-manifold residual `y - base(E_hepta_55k, E_wdec)` with Top-12 fold-internal
     `E_hepta` SVD axes + Winsorized Hepta Core!
  2. `v14b_spec_inst_hepta_winsor_log_bayes`: Separate Pure-`WJ-4` (`N=286`) & Pure-`KTEA-3` (`N=255`)
     Multi-Form De-Duplicated & Winsorized (`z_cap=3.3`) Log-Smearing Bayes Specialists.
  3. `v14b_clip24k_hepta_eb_boost`: 14,806-Clip Supervised Prompt-Conditioned 7-Backbone Clip-to-Residual
     Empirical-Bayes Booster (`N_clips = 14,806 >> D = 22` clip biomarkers, inner 4-fold student-grouped OOF,
     unique-prompt deduplicated pooling on top of `v14_hepta_core_winsor_log_bayes`).
  4. `v14b_hepta_cosine_knn`: Within-School Correlation-Weighted Multi-K (`k = 16, 26, 38`) Distance-Weighted
     Cosine Neighbor Regressor on Top-34 Winsorized Hepta Core (7-backbone upgrade of `vB_core_knn`!).
  5. `v14b_hepta_svr_rbf`: Winsorized Radial-Basis Kernel `SVR(C=11.0, epsilon=1.2)` on Top-44 Hepta Core
     capturing smooth early-reader ceiling & floor curvature.

Built with PriorLabs-TabPFN (`tabpfn==2.1.3` / `TabPFN v2`, `Prior Labs License 1.1`).
100% Zero Test-Set Leakage & 100% Rule-4 Test-Sample Independent.
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TABPFN_MODEL_CACHE_DIR"] = r"D:\kiem_tien_ai\du an\.cache\tabpfn"
os.environ["HF_HOME"] = r"D:\kiem_tien_ai\du an\.cache\hf"
os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import lightgbm as lgb
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR
from tabpfn import TabPFNRegressor

from ablate_v9_breakthroughs import build_top8_whisper_biomarkers, build_whisper_dec_manifold, clean_audio_fold
from fe_grandmaster import _safe_float, load_csv
from fe_v14_hepta_psychometrics import (
    FoldQuantileWinsorizer,
    build_clean_within_school_contrast_view,
    build_proper_qwen3_llm_manifold,
    build_qwen3_llm_biomarkers,
    compute_fold_dedup_irt_features,
    compute_hepta_cat_item_residuals,
    fit_apply_hepta_asr_psychometrics,
)
from fuse_v12b_top15_breakthrough import build_proper_pasketti_word_manifold
from probe_v10_penta_backbone import build_v10_para_blocks
from train_v10_top15_grandmaster import build_top12_v10_biomarkers
from train_v12_clip_mil_hexa_grandmaster import build_pasketti_word_biomarkers
from train_v14_hepta_top15_grandmaster import (
    _select_topk_fold,
    fit_apply_hepta_latent_dt_imputer,
    fit_predict_winsor_logy,
    make_winsor_linear_learners,
    screen_school_consistent_cols_fold,
)
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers


def build_raw_22d_clip_vector(
    fn: str,
    sc: float,
    amap: Dict[str, Dict[str, float]],
    rmap: Dict[str, Dict[str, float]],
    wmap: Dict[str, Dict[str, float]],
    pmap: Dict[str, Dict[str, float]],
    whmap: Dict[str, Dict[str, float]],
    pamap: Dict[str, Dict[str, float]],
    pwmap: Dict[str, Dict[str, float]],
    qlmap: Dict[str, Dict[str, float]],
) -> np.ndarray:
    af = amap.get(fn)
    rm = rmap.get(fn)
    wm = wmap.get(fn)
    pm = pmap.get(fn)
    wh = whmap.get(fn)
    pa = pamap.get(fn)
    pw = pwmap.get(fn)
    ql = qlmap.get(fn)

    v = np.full(22, np.nan, dtype=np.float64)
    v[0] = 0.5 if math.isnan(sc) else sc
    if ql:
        v[1] = max(-14.0, min(14.0, ql["qllm_logit_margin"]))
        v[2] = max(0.0, min(14.0, ql["qllm_nll_mean"]))
        v[3] = ql["qllm_tok_acc"]
        v[4] = ql["qllm_top5_acc"]
        v[5] = min(10.0, ql["qllm_onset_entropy"])
    if pw:
        v[6] = pw["pword_maxsim_mean"]
        v[7] = pw["pword_mono_sim"]
        v[8] = pw["pword_global_cos"]
    if pm and pm.get("pask_non_empty", 0.0) > 0.5:
        v[9] = pm["pask_window_sim"]
        v[10] = pm["pask_skel_sim"]
        v[11] = min(12.0, pm["pask_ctc_nll"])
    if pa:
        v[12] = pa["f0_child_iqr"]
        v[13] = pa["ser_dominance"]
        if pa.get("hub_non_empty", 1.0) > 0.5:
            v[14] = pa["hub_gsim"]
            v[15] = min(12.0, pa["hub_ctc_nll"])
    if wh:
        v[16] = min(12.0, wh["whisp_nll_mean"])
        v[17] = wh["whisp_prob_mean"]
    if wm and wm.get("non_empty", 0.0) > 0.5:
        v[18] = wm["window_sim"]
        v[19] = wm["ctc_ent"]
    if rm:
        v[20] = rm["dmfcc_vel_mean"]
    if af:
        v[21] = math.log1p(min(af["active_speech_sec"], 6.0))
    return v


def fit_predict_clip24k_eb_residual(
    fit_st: List[Dict[str, str]],
    y_resid_fit: np.ndarray,
    eval_lists: List[List[Dict[str, str]]],
    c_by_s: Dict[str, List[Dict[str, str]]],
    clip_vec_map: Dict[str, np.ndarray],
) -> List[np.ndarray]:
    """
    Fits an overdetermined (`~11,800` clips x `22` prompt-demeaned 7-backbone clip biomarkers)
    RidgeCV + Shallow-LGBM Clip-to-Residual Scorer strictly on `fit_st` ONLY, then pools deduplicated
    prompt predictions per student with Empirical-Bayes shrinkage `n_u / (n_u + 12.0)`.
    """
    by_item: Dict[Tuple[str, str, str, int], List[np.ndarray]] = defaultdict(list)
    by_task: Dict[Tuple[str, str, int], List[np.ndarray]] = defaultdict(list)

    for s in fit_st:
        inst = s["instrument"]
        for c in c_by_s[s["subject_id"]]:
            sc = _safe_float(c.get("item_score", ""))
            sb = -1 if math.isnan(sc) else (1 if sc >= 0.5 else 0)
            tk = c.get("task", "")
            txt = (c.get("expected_text") or "").strip()
            cv = clip_vec_map[c["filename"]]
            by_item[(inst, tk, txt, sb)].append(cv)
            by_task[(inst, tk, sb)].append(cv)

    task_mu: Dict[Tuple[str, str, int], np.ndarray] = {}
    for k, arrs in by_task.items():
        mat = np.vstack(arrs)
        with np.errstate(all="ignore"):
            mu = np.nanmean(mat, axis=0)
        task_mu[k] = np.where(np.isnan(mu), 0.0, mu)

    item_mu: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    shrink = 8.0
    for (inst, tk, txt, sb), arrs in by_item.items():
        mat = np.vstack(arrs)
        cnt = np.sum(~np.isnan(mat), axis=0).astype(np.float64)
        with np.errstate(all="ignore"):
            m_raw = np.nanmean(mat, axis=0)
        m_raw = np.where(np.isnan(m_raw), 0.0, m_raw)
        pr = task_mu.get((inst, tk, sb), np.zeros(22, dtype=np.float64))
        item_mu[(inst, tk, txt, sb)] = (cnt * m_raw + shrink * pr) / (cnt + shrink)

    X_clips_fit: List[np.ndarray] = []
    y_clips_fit: List[float] = []
    w_clips_fit: List[float] = []

    for si, s in enumerate(fit_st):
        inst = s["instrument"]
        cs = c_by_s[s["subject_id"]]
        if not cs:
            continue
        # Weight inversely by prompt duplicate multiplicity & sqrt(n_clips) so 2-form students don't dominate!
        p_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        for c in cs:
            p_counts[(c.get("task", ""), (c.get("expected_text") or "").strip().lower())] += 1
        n_u = max(1, len(p_counts))
        for c in cs:
            sc = _safe_float(c.get("item_score", ""))
            sb = -1 if math.isnan(sc) else (1 if sc >= 0.5 else 0)
            tk = c.get("task", "")
            txt = (c.get("expected_text") or "").strip()
            base = item_mu.get((inst, tk, txt, sb), task_mu.get((inst, tk, sb), np.zeros(22, dtype=np.float64)))
            diff = clip_vec_map[c["filename"]] - base
            tk_oh = np.array([1.0 if tk == "blending" else 0.0, 1.0 if tk == "deletion" else 0.0, float(sb == 1), float(sb == 0)])
            X_clips_fit.append(np.concatenate([diff, tk_oh]))
            y_clips_fit.append(float(y_resid_fit[si]))
            mult = p_counts[(tk, txt.lower())]
            w_clips_fit.append(1.0 / (mult * math.sqrt(n_u)))

    Xc_tr = np.vstack(X_clips_fit)
    yc_tr = np.asarray(y_clips_fit, dtype=np.float64)
    wc_tr = np.asarray(w_clips_fit, dtype=np.float64)

    win_c = FoldQuantileWinsorizer(q_low=0.5, q_high=99.5, z_cap=3.8).fit(Xc_tr)
    Xc_tr_w = win_c.transform(Xc_tr)
    imp_c = SimpleImputer(strategy="median").fit(Xc_tr_w)
    sc_c = StandardScaler().fit(imp_c.transform(Xc_tr_w))
    Zc_tr = sc_c.transform(imp_c.transform(Xc_tr_w))

    m_rdg = RidgeCV(alphas=np.logspace(1.5, 5.0, 25)).fit(Zc_tr, yc_tr, sample_weight=wc_tr)
    m_lgb = lgb.LGBMRegressor(
        n_estimators=110, learning_rate=0.03, num_leaves=7, max_depth=3,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=5.0, reg_lambda=40.0, random_state=42, verbose=-1, n_jobs=4,
    ).fit(Xc_tr_w, yc_tr, sample_weight=wc_tr)

    outs: List[np.ndarray] = []
    for st_list in eval_lists:
        all_rows: List[np.ndarray] = []
        slices: List[Tuple[int, int, List[float]]] = []
        for s in st_list:
            inst = s["instrument"]
            cs = c_by_s[s["subject_id"]]
            st_i = len(all_rows)
            p_counts = defaultdict(int)
            for c in cs:
                p_counts[(c.get("task", ""), (c.get("expected_text") or "").strip().lower())] += 1
            ws_s: List[float] = []
            for c in cs:
                sc = _safe_float(c.get("item_score", ""))
                sb = -1 if math.isnan(sc) else (1 if sc >= 0.5 else 0)
                tk = c.get("task", "")
                txt = (c.get("expected_text") or "").strip()
                base = item_mu.get((inst, tk, txt, sb), task_mu.get((inst, tk, sb), np.zeros(22, dtype=np.float64)))
                diff = clip_vec_map[c["filename"]] - base
                tk_oh = np.array([1.0 if tk == "blending" else 0.0, 1.0 if tk == "deletion" else 0.0, float(sb == 1), float(sb == 0)])
                all_rows.append(np.concatenate([diff, tk_oh]))
                ws_s.append(1.0 / float(p_counts[(tk, txt.lower())]))
            slices.append((st_i, len(cs), ws_s))

        if not all_rows:
            outs.append(np.zeros(len(st_list), dtype=np.float64))
            continue
        Xe = np.vstack(all_rows)
        Xe_w = win_c.transform(Xe)
        Ze = sc_c.transform(imp_c.transform(Xe_w))
        pc = 0.55 * m_rdg.predict(Ze) + 0.45 * m_lgb.predict(Xe_w)

        stu_preds = np.zeros(len(st_list), dtype=np.float64)
        for si, (st_i, n_c, ws_s) in enumerate(slices):
            if n_c == 0:
                continue
            w_arr = np.asarray(ws_s, dtype=np.float64)
            n_eff = float(np.sum(w_arr))
            eb_shrink = n_eff / (n_eff + 10.0)
            stu_preds[si] = eb_shrink * float(np.sum(pc[st_i : st_i + n_c] * w_arr) / max(n_eff, 1e-6))
        outs.append(stu_preds)
    return outs


def fit_predict_weighted_cosine_knn(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    k_top: int = 34,
) -> Tuple[np.ndarray, np.ndarray]:
    win = FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.4).fit(Xtr)
    Xtr_w, Xva_w, Xte_w = win.transform(Xtr), win.transform(Xva), win.transform(Xte)
    idx = _select_topk_fold(Xtr_w, y_tr, k=k_top, always_keep_last=4)

    imp = SimpleImputer(strategy="median").fit(Xtr_w[:, idx])
    sc = StandardScaler().fit(imp.transform(Xtr_w[:, idx]))
    Ztr = sc.transform(imp.transform(Xtr_w[:, idx]))
    Zva = sc.transform(imp.transform(Xva_w[:, idx]))
    Zte = sc.transform(imp.transform(Xte_w[:, idx]))

    # Feature importance weighting `sqrt(|r(z_j, y_tr)|)` sharpens cosine neighborhood geometry!
    yc = y_tr - float(np.mean(y_tr))
    wts = np.zeros(Ztr.shape[1], dtype=np.float64)
    for j in range(Ztr.shape[1]):
        denom = float(np.linalg.norm(Ztr[:, j]) * np.linalg.norm(yc))
        r_j = abs(float(np.dot(Ztr[:, j], yc)) / denom) if denom > 1e-9 else 0.05
        wts[j] = math.sqrt(max(r_j, 0.04))
    Ztr_f = Ztr * wts[None, :]
    Zva_f = Zva * wts[None, :]
    Zte_f = Zte * wts[None, :]

    p_va = np.zeros(len(Xva), dtype=np.float64)
    p_te = np.zeros(len(Xte), dtype=np.float64)
    ks = (16, 26, 38)
    for kv in ks:
        k_eff = min(kv, len(Xtr) - 1)
        knn = KNeighborsRegressor(n_neighbors=k_eff, weights="distance", metric="cosine").fit(Ztr_f, y_tr)
        p_va += knn.predict(Zva_f) / len(ks)
        p_te += knn.predict(Zte_f) / len(ks)
    return p_va, p_te


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")

    z14 = np.load(data_dir / "v14_hepta_oof_cache.npz", allow_pickle=True)
    y = z14["y_train"]
    names_14 = [str(x) for x in z14["names"]]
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
    qlmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "qwen3_llm_clip_features.csv")}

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
    pw_idx = {str(sid): i for i, sid in enumerate(pw_npz["subject_ids"])}
    pw_et, pw_ct, pw_es, pw_cs = pw_npz["emb_task_mean"], pw_npz["emb_task_cnt"], pw_npz["emb_score_mean"], pw_npz["emb_score_cnt"]

    ql_npz = np.load(data_dir / "qwen3_llm_student_emb.npz", allow_pickle=True)
    ql_idx = {str(sid): i for i, sid in enumerate(ql_npz["subject_ids"])}
    ql_et, ql_ct, ql_es, ql_cs = ql_npz["emb_task_mean"], ql_npz["emb_task_cnt"], ql_npz["emb_score_mean"], ql_npz["emb_score_cnt"]

    c_by_s: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    clip_vec_map: Dict[str, np.ndarray] = {}
    for c in tr_c + te_c:
        c_by_s[c["subject_id"]].append(c)
        fn = c["filename"]
        clip_vec_map[fn] = build_raw_22d_clip_vector(
            fn, _safe_float(c.get("item_score", "")), amap, rmap, wmap, pmap, whmap, pamap, pwmap, qlmap
        )

    X_p8_tr, X_p8_te = build_top8_pasketti_biomarkers(tr_s, c_by_s, pmap), build_top8_pasketti_biomarkers(te_s, c_by_s, pmap)
    X_wh8_tr, X_wh8_te = build_top8_whisper_biomarkers(tr_s, c_by_s, whmap), build_top8_whisper_biomarkers(te_s, c_by_s, whmap)
    X_pa12_tr, X_pa12_te = build_top12_v10_biomarkers(tr_s, c_by_s, pamap), build_top12_v10_biomarkers(te_s, c_by_s, pamap)
    X_pw12_tr, X_pw12_te = build_pasketti_word_biomarkers(tr_s, c_by_s, pwmap), build_pasketti_word_biomarkers(te_s, c_by_s, pwmap)
    X_cc8_tr = build_clean_within_school_contrast_view(tr_s, c_by_s, rmap, wmap, pmap, whmap, pamap, pwmap)
    X_cc8_te = build_clean_within_school_contrast_view(te_s, c_by_s, rmap, wmap, pmap, whmap, pamap, pwmap)
    X_qllm20_tr = build_qwen3_llm_biomarkers(tr_s, c_by_s, qlmap)
    X_qllm20_te = build_qwen3_llm_biomarkers(te_s, c_by_s, qlmap)

    _, E_dual_tr = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    _, E_dual_te = build_fused_speech_manifold(te_sids, w_by_sid, p_by_sid)
    E_hub_tr, _ = build_v10_para_blocks(tr_sids, para_by_sid)
    E_hub_te, _ = build_v10_para_blocks(te_sids, para_by_sid)
    E_pw_tr = build_proper_pasketti_word_manifold(tr_sids, pw_idx, pw_et, pw_ct, pw_es, pw_cs)
    E_pw_te = build_proper_pasketti_word_manifold(te_sids, pw_idx, pw_et, pw_ct, pw_es, pw_cs)
    E_qllm_tr = build_proper_qwen3_llm_manifold(tr_sids, ql_idx, ql_et, ql_ct, ql_es, ql_cs)
    E_qllm_te = build_proper_qwen3_llm_manifold(te_sids, ql_idx, ql_et, ql_ct, ql_es, ql_cs)
    E_hepta_tr = np.hstack([E_dual_tr, 0.35 * E_hub_tr, 0.35 * E_pw_tr, 0.35 * E_qllm_tr])
    E_hepta_te = np.hstack([E_dual_te, 0.35 * E_hub_te, 0.35 * E_pw_te, 0.35 * E_qllm_te])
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
    win_learners = make_winsor_linear_learners()

    heads_14b = [
        "v14b_tabpfn_resid_hepta_audio",
        "v14b_spec_inst_hepta_winsor_log_bayes",
        "v14b_clip24k_hepta_eb_boost",
        "v14b_hepta_cosine_knn",
        "v14b_hepta_svr_rbf",
    ]

    def run_14b(splits: List[Tuple[np.ndarray, np.ndarray]], is_grouped: bool):
        oof = {h: np.zeros(len(y)) for h in heads_14b}
        te_p = {h: np.zeros(len(te_s)) for h in heads_14b}
        cnt = np.zeros(len(y))
        n_tot = len(splits)
        n_est_pfn = 8 if is_grouped else 4

        for fi, (tri, vai) in enumerate(splits):
            tf0 = time.time()
            fit_st = [tr_s[i] for i in tri]
            va_st = [tr_s[i] for i in vai]
            y_tr = y[tri]

            if is_grouped:
                in_sp = list(GroupKFold(4).split(fit_st, y_tr, groups[tri]))
            else:
                in_sp = list(KFold(4, shuffle=True, random_state=42 + fi).split(fit_st))

            irt_tr, irt_va, irt_te = compute_fold_dedup_irt_features(fit_st, [fit_st, va_st, te_s], c_by_s, amap)
            cal_tr, cal_va, cal_te = fit_apply_hepta_asr_psychometrics(
                fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap, pamap, pwmap, qlmap, amap
            )
            cat_tr, cat_va, cat_te = compute_hepta_cat_item_residuals(
                fit_st, [fit_st, va_st, te_s], c_by_s, pmap, whmap, pamap, rmap, amap, pwmap, qlmap
            )
            q_keep = screen_school_consistent_cols_fold(X_qllm20_tr[tri], y_tr, groups[tri], min_sign_frac=0.70, min_abs_r=0.05)
            Xql_tr, Xql_va, Xql_te = X_qllm20_tr[tri][:, q_keep], X_qllm20_tr[vai][:, q_keep], X_qllm20_te[:, q_keep]

            Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(E_dual_tr[tri], [E_dual_tr[vai], E_dual_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te])
            Epw_tr, [Epw_va, Epw_te] = clean_audio_fold(E_pw_tr[tri], [E_pw_tr[vai], E_pw_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te])
            Eql_tr, [Eql_va, Eql_te] = clean_audio_fold(E_qllm_tr[tri], [E_qllm_tr[vai], E_qllm_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te])
            Ehp_tr, [Ehp_va, Ehp_te] = clean_audio_fold(E_hepta_tr[tri], [E_hepta_tr[vai], E_hepta_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te])
            Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te])

            md = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
            mpw = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Epw_tr, y_tr)
            mql = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Eql_tr, y_tr)
            mhp = RidgeCV(alphas=np.logspace(0.5, 5.5, 40), gcv_mode="eigen").fit(Ehp_tr, y_tr)
            mw = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ew_tr, y_tr)

            ed_va, ed_te = md.predict(Ed_va), md.predict(Ed_te)
            epw_va, epw_te = mpw.predict(Epw_va), mpw.predict(Epw_te)
            eql_va, eql_te = mql.predict(Eql_va), mql.predict(Eql_te)
            ehp_va, ehp_te = mhp.predict(Ehp_va), mhp.predict(Ehp_te)
            ew_va, ew_te = mw.predict(Ew_va), mw.predict(Ew_te)

            ed_oof = np.zeros(len(tri))
            epw_oof = np.zeros(len(tri))
            eql_oof = np.zeros(len(tri))
            ehp_oof = np.zeros(len(tri))
            ew_oof = np.zeros(len(tri))
            for itr, iva in in_sp:
                ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
                epw_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Epw_tr[itr], y_tr[itr]).predict(Epw_tr[iva])
                eql_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Eql_tr[itr], y_tr[itr]).predict(Eql_tr[iva])
                ehp_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.5, 25), gcv_mode="eigen").fit(Ehp_tr[itr], y_tr[itr]).predict(Ehp_tr[iva])
                ew_oof[iva] = RidgeCV(alphas=np.logspace(1.0, 5.5, 25), gcv_mode="eigen").fit(Ew_tr[itr], y_tr[itr]).predict(Ew_tr[iva])

            dt_tr, dt_va, dt_te = fit_apply_hepta_latent_dt_imputer(
                [cal_tr, cal_va, cal_te],
                [X_p8_tr[tri], X_p8_tr[vai], X_p8_te],
                [X_wh8_tr[tri], X_wh8_tr[vai], X_wh8_te],
                [X_pa12_tr[tri], X_pa12_tr[vai], X_pa12_te],
                [X_pw12_tr[tri], X_pw12_tr[vai], X_pw12_te],
                [ed_oof, ed_va, ed_te],
                [epw_oof, epw_va, epw_te],
                [eql_oof, eql_va, eql_te],
                [is_wj4_tr[tri], is_wj4_tr[vai], is_wj4_te],
            )

            emb_sc_tr = np.column_stack([ed_oof, ew_oof, epw_oof, eql_oof])
            emb_sc_va = np.column_stack([ed_va, ew_va, epw_va, eql_va])
            emb_sc_te = np.column_stack([ed_te, ew_te, epw_te, eql_te])

            Xhcore_tr = np.hstack([irt_tr[:, :19], cal_tr, dt_tr, cat_tr, X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], X_pw12_tr[tri], X_cc8_tr[tri], Xql_tr, emb_sc_tr])
            Xhcore_va = np.hstack([irt_va[:, :19], cal_va, dt_va, cat_va, X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], X_pw12_tr[vai], X_cc8_tr[vai], Xql_va, emb_sc_va])
            Xhcore_te = np.hstack([irt_te[:, :19], cal_te, dt_te, cat_te, X_p8_te, X_wh8_te, X_pa12_te, X_pw12_te, X_cc8_te, Xql_te, emb_sc_te])

            # 1. `v14b_tabpfn_resid_hepta_audio`: TabPFN-v2 on Speech-Manifold Residual + Top-10 Hepta SVD!
            svd10 = TruncatedSVD(n_components=10, random_state=42).fit(Ehp_tr)
            Xpfn_pool_tr = np.hstack([Xhcore_tr, svd10.transform(Ehp_tr)])
            Xpfn_pool_va = np.hstack([Xhcore_va, svd10.transform(Ehp_va)])
            Xpfn_pool_te = np.hstack([Xhcore_te, svd10.transform(Ehp_te)])
            win_p = FoldQuantileWinsorizer(q_low=0.5, q_high=99.5, z_cap=3.8).fit(Xpfn_pool_tr)
            Xp_tr_w, Xp_va_w, Xp_te_w = win_p.transform(Xpfn_pool_tr), win_p.transform(Xpfn_pool_va), win_p.transform(Xpfn_pool_te)

            y_mu = float(np.mean(y_tr))
            anc_tr = 0.78 * ehp_oof + 0.22 * ew_oof
            anc_va = 0.78 * ehp_va + 0.22 * ew_va
            anc_te = 0.78 * ehp_te + 0.22 * ew_te
            base_tr = y_mu + 0.60 * (anc_tr - y_mu)
            base_va = y_mu + 0.60 * (anc_va - y_mu)
            base_te = y_mu + 0.60 * (anc_te - y_mu)
            res_tgt = y_tr - base_tr

            idx_r = _select_topk_fold(Xp_tr_w, res_tgt, k=56, always_keep_last=0)
            X_vt = np.vstack([Xp_va_w[:, idx_r], Xp_te_w[:, idx_r]]).astype(np.float32, copy=False)
            mpfn = TabPFNRegressor(
                device=device,
                n_estimators=n_est_pfn,
                categorical_features_indices=[],
                inference_precision=torch.float32,
                memory_saving_mode=True,
                n_jobs=1,
                random_state=2100 + fi,
            )
            mpfn.fit(Xp_tr_w[:, idx_r].astype(np.float32, copy=False), res_tgt.astype(np.float32, copy=False))
            rp = np.asarray(mpfn.predict(X_vt), dtype=np.float64)
            del mpfn
            if device == "cuda":
                torch.cuda.empty_cache()
            oof["v14b_tabpfn_resid_hepta_audio"][vai] += base_va + rp[: len(vai)]
            te_p["v14b_tabpfn_resid_hepta_audio"] += (base_te + rp[len(vai) :]) / n_tot

            # 2. `v14b_spec_inst_hepta_winsor_log_bayes`: Pure WJ-4 & Pure KTEA-3 De-Duplicated Winsorized Specialists!
            vp_sp, tp_sp = np.zeros(len(vai)), np.zeros(len(te_s))
            for rv in (0.0, 1.0):
                mtr, mva, mte = (is_wj4_tr[tri] == rv), (is_wj4_tr[vai] == rv), (is_wj4_te == rv)
                if np.any(mva) or np.any(mte):
                    Xva_s = Xhcore_va[mva] if np.any(mva) else Xhcore_tr[mtr][:1]
                    Xte_s = Xhcore_te[mte] if np.any(mte) else Xhcore_tr[mtr][:1]
                    sva, ste = fit_predict_winsor_logy(win_learners["win_bayes"], Xhcore_tr[mtr], y_tr[mtr], Xva_s, Xte_s)
                    if np.any(mva):
                        vp_sp[mva] = sva
                    if np.any(mte):
                        tp_sp[mte] = ste
            oof["v14b_spec_inst_hepta_winsor_log_bayes"][vai] += vp_sp
            te_p["v14b_spec_inst_hepta_winsor_log_bayes"] += tp_sp / n_tot

            # 3. `v14b_clip24k_hepta_eb_boost`: 14,806-Clip Supervised 7-Backbone Prompt-Conditioned Residual Booster!
            hc_oof_in = np.zeros(len(tri))
            for itr, iva in in_sp:
                hc_oof_in[iva], _ = fit_predict_winsor_logy(win_learners["win_bayes"], Xhcore_tr[itr], y_tr[itr], Xhcore_tr[iva], Xhcore_tr[iva[:1]])
            vp_hc, tp_hc = fit_predict_winsor_logy(win_learners["win_bayes"], Xhcore_tr, y_tr, Xhcore_va, Xhcore_te)
            [cr_va, cr_te] = fit_predict_clip24k_eb_residual(fit_st, y_tr - hc_oof_in, [va_st, te_s], c_by_s, clip_vec_map)
            oof["v14b_clip24k_hepta_eb_boost"][vai] += vp_hc + 0.55 * cr_va
            te_p["v14b_clip24k_hepta_eb_boost"] += (tp_hc + 0.55 * cr_te) / n_tot

            # 4. `v14b_hepta_cosine_knn`: Metric-Weighted Multi-K Cosine Neighbor Regressor!
            knn_va, knn_te = fit_predict_weighted_cosine_knn(Xhcore_tr, y_tr, Xhcore_va, Xhcore_te, k_top=34)
            oof["v14b_hepta_cosine_knn"][vai] += knn_va
            te_p["v14b_hepta_cosine_knn"] += knn_te / n_tot

            # 5. `v14b_hepta_svr_rbf`: Winsorized Radial-Basis Kernel SVR on Top-44 Hepta Core!
            win_s = FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.4).fit(Xhcore_tr)
            Xtr_ws, Xva_ws, Xte_ws = win_s.transform(Xhcore_tr), win_s.transform(Xhcore_va), win_s.transform(Xhcore_te)
            idx_sv = _select_topk_fold(Xtr_ws, y_tr, k=44, always_keep_last=4)
            svr_pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", RobustScaler()),
                ("m", SVR(kernel="rbf", C=11.0, epsilon=1.2, gamma="scale")),
            ]).fit(Xtr_ws[:, idx_sv], y_tr)
            oof["v14b_hepta_svr_rbf"][vai] += svr_pipe.predict(Xva_ws[:, idx_sv])
            te_p["v14b_hepta_svr_rbf"] += svr_pipe.predict(Xte_ws[:, idx_sv]) / n_tot

            cnt[vai] += 1.0
            if fi == 0 or (fi + 1) % 5 == 0 or (fi + 1) == n_tot:
                print(f"  [{'GKF' if is_grouped else 'RKF'}] fold {fi+1:02d}/{n_tot} ({time.time()-tf0:.1f}s)", flush=True)

        return {h: oof[h] / np.maximum(cnt, 1.0) for h in heads_14b}, te_p

    print("Training 5 Orthogonal v14b Hepta Boosters across 30 folds...", flush=True)
    og_b, tg_b = run_14b(gkf, True)
    or_b, tr_b = run_14b(rkf, False)

    print("\n=== v14b ORTHOGONAL BOOSTERS 30-FOLD SUMMARY ===", flush=True)
    for h in heads_14b:
        te_bl = 0.22 * tg_b[h] + 0.78 * tr_b[h]
        print(
            f"  [{h:38s}] GKF R2 = {r2_score(y, og_b[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_b[h]):.5f} | "
            f"TE_std = {float(np.std(te_bl)):.2f} [{float(np.min(te_bl)):.1f}, {float(np.max(te_bl)):.1f}]",
            flush=True,
        )

    all_names = names_14 + heads_14b
    G_all = np.column_stack([z14["oof_g_mat"]] + [og_b[h] for h in heads_14b])
    R_all = np.column_stack([z14["oof_r_mat"]] + [or_b[h] for h in heads_14b])
    TG_all = np.column_stack([z14["te_g_mat"]] + [tg_b[h] for h in heads_14b])
    TR_all = np.column_stack([z14["te_r_mat"]] + [tr_b[h] for h in heads_14b])

    out_cache = data_dir / "v14b_hepta_93_oof_cache.npz"
    np.savez_compressed(
        out_cache,
        y_train=y,
        names=np.array(all_names),
        oof_g_mat=G_all,
        oof_r_mat=R_all,
        te_g_mat=TG_all,
        te_r_mat=TR_all,
    )
    print(f"\nSAVED {out_cache} ({len(all_names)} zero-leakage heads, elapsed={(time.time()-t0)/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
