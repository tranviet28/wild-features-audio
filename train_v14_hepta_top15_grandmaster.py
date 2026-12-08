"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v14 Hepta-Backbone + Full 28-Layer
`Qwen3-ASR-1.7B` Child-Speech LLM + Multi-Form De-Duplicated & Winsorized Top-15 Grandmaster Stack.

Built with PriorLabs-TabPFN (`tabpfn==2.1.3` / `TabPFN v2`, `Prior Labs License 1.1`).
100% Zero Test-Set Leakage, 100% Rule-4 Test-Sample Independent, & 100% On `D:`:
  - Backbone #1: `drivendata/pasketti-phonetic` (`WavLM-Large` 24L Child-IPA CTC, `bigcode-openrail-m`)
  - Backbone #2: `drivendata/pasketti-word` Audio Tower (`Qwen3AudioTower` 24L Child-Word Encoder, `bigcode-openrail-m`)
  - Backbone #3: `drivendata/pasketti-word` Full 28-Layer `Qwen3-ASR-1.7B` LLM Decoder (Teacher-Forced Child-Speech
                 Logit Margin, Token NLL, Phonological Top-5 Neighborhood, EOS & NonSpeech + `20,480d` Dec-L14/L28!)
  - Backbone #4: `WAV2VEC2_ASR_BASE_960H` (`Wav2Vec2-Base` 12L Adult Orthographic CTC)
  - Backbone #5: `openai/whisper-small.en` (`MIT` Encoder-Decoder Morphosyntactic Scorer)
  - Backbone #6: `Peacockery/hubert-base-phoneme-en` (`Apache-2.0` 12L CMU ARPAbet Phoneme CTC)
  - Backbone #7: `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT` Prosody) + `9kHz` Vocal-Tract Formants

Trains 14 Orthogonal Zero-Leakage Hepta-Backbone Heads across all 30 folds (`5` GroupKFold + `25` `5x5`-RKF)
and saves `data/v14_hepta_oof_cache.npz` (combining the 74 `v12b` heads + 14 `v14` heads = 88 heads).
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

os.environ["TABPFN_MODEL_CACHE_DIR"] = r"D:\kiem_tien_ai\du an\.cache\tabpfn"
os.environ["HF_HOME"] = r"D:\kiem_tien_ai\du an\.cache\hf"
os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from tabpfn import TabPFNRegressor

from ablate_v9_breakthroughs import build_top8_whisper_biomarkers, build_whisper_dec_manifold, clean_audio_fold
from fe_grandmaster import _safe_float, load_csv
from fe_v14_hepta_psychometrics import (
    CLEAN_CONTRAST_COLS,
    QWEN3_LLM_BIOMARKER_COLS,
    FoldQuantileWinsorizer,
    audit_within_school_and_outliers,
    build_clean_within_school_contrast_view,
    build_dedup_surgical_student_table,
    build_proper_qwen3_llm_manifold,
    build_qwen3_llm_biomarkers,
    compute_fold_dedup_irt_features,
    compute_hepta_cat_item_residuals,
    fit_apply_hepta_asr_psychometrics,
)
from fuse_v12b_top15_breakthrough import build_proper_pasketti_word_manifold
from probe_v10_penta_backbone import build_v10_para_blocks
from train_v10_top15_grandmaster import GatedTabAudioResNet, build_top12_v10_biomarkers
from train_v11_tabpfn_grandmaster import DynamicIpaLenDict
from train_v12_clip_mil_hexa_grandmaster import build_pasketti_word_biomarkers
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners


def make_winsor_linear_learners() -> Dict[str, Callable[[], Pipeline]]:
    return {
        "win_bayes": lambda: Pipeline([
            ("win", FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.5)),
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("m", BayesianRidge()),
        ]),
        "win_huber": lambda: Pipeline([
            ("win", FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.5)),
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", RobustScaler()),
            ("m", HuberRegressor(epsilon=1.38, alpha=22.0, max_iter=600)),
        ]),
        "win_ridge": lambda: Pipeline([
            ("win", FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.5)),
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(0.8, 4.5, 40))),
        ]),
    }


def fit_predict_winsor_logy(
    builder: Callable[[], Pipeline],
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits `builder()` on `log(y_tr)` with fold-internal Winsorization, Duan smearing, and safe tail bounding."""
    ly_tr = np.log(np.maximum(y_tr, 35.0))
    mdl = builder().fit(Xtr, ly_tr)
    p_tr = mdl.predict(Xtr)
    smear = float(np.clip(np.mean(np.exp(ly_tr - p_tr)), 0.96, 1.06))
    lo_y = float(np.min(y_tr)) - 4.0
    hi_y = float(np.max(y_tr)) + 4.0
    p_va = np.clip(np.exp(np.clip(mdl.predict(Xva), 3.4, 5.15)) * smear, lo_y, hi_y)
    p_te = np.clip(np.exp(np.clip(mdl.predict(Xte), 3.4, 5.15)) * smear, lo_y, hi_y)
    return p_va, p_te


def screen_school_consistent_cols_fold(
    X_tr_f: np.ndarray,
    y_tr_f: np.ndarray,
    schools_tr_f: np.ndarray,
    min_sign_frac: float = 0.70,
    min_abs_r: float = 0.05,
) -> np.ndarray:
    """
    Strictly fold-internal within-school sign-consistency screener:
    Selects columns whose correlation with `y_tr_f` shares the same sign across `>= min_sign_frac`
    of training schools AND achieves `|r_within_school| >= min_abs_r`.
    """
    n_cols = X_tr_f.shape[1]
    uniq_s = sorted({str(s) for s in schools_tr_f})
    keep: List[int] = []
    for j in range(n_cols):
        col = X_tr_f[:, j]
        m = ~np.isnan(col)
        if int(m.sum()) < 24 or float(np.std(col[m])) < 1e-8:
            continue
        pos_s, neg_s, tot_s = 0, 0, 0
        dx_all, dy_all = [], []
        for sid in uniq_s:
            ms = m & (schools_tr_f == sid)
            if int(ms.sum()) >= 7 and float(np.std(col[ms])) > 1e-8 and float(np.std(y_tr_f[ms])) > 1e-8:
                tot_s += 1
                cx = col[ms] - float(np.mean(col[ms]))
                cy = y_tr_f[ms] - float(np.mean(y_tr_f[ms]))
                dx_all.append(cx)
                dy_all.append(cy)
                rs = float(np.dot(cx, cy))
                if rs > 0.0:
                    pos_s += 1
                elif rs < 0.0:
                    neg_s += 1
        if tot_s < 4:
            r_ov = abs(float(np.corrcoef(col[m], y_tr_f[m])[0, 1]))
            if r_ov >= min_abs_r:
                keep.append(j)
            continue
        dx_cat = np.concatenate(dx_all)
        dy_cat = np.concatenate(dy_all)
        denom = float(np.linalg.norm(dx_cat) * np.linalg.norm(dy_cat))
        r_within = abs(float(np.dot(dx_cat, dy_cat)) / denom) if denom > 1e-9 else 0.0
        sign_frac = max(pos_s, neg_s) / float(tot_s)
        if sign_frac >= min_sign_frac and r_within >= min_abs_r:
            keep.append(j)
    if not keep:
        # Fallback to top-6 by |Pearson r| on fold train
        rs = []
        for j in range(n_cols):
            col = X_tr_f[:, j]
            m = ~np.isnan(col)
            r_v = abs(float(np.corrcoef(col[m], y_tr_f[m])[0, 1])) if (int(m.sum()) >= 20 and np.std(col[m]) > 1e-8) else 0.0
            rs.append(r_v)
        keep = list(np.sort(np.argsort(rs)[::-1][: min(6, n_cols)]))
    return np.asarray(keep, dtype=np.int64)


def fit_apply_hepta_latent_dt_imputer(
    cal_list: List[np.ndarray],
    p8_list: List[np.ndarray],
    wh8_list: List[np.ndarray],
    pa12_list: List[np.ndarray],
    pw12_list: List[np.ndarray],
    eaud_list: List[np.ndarray],
    epw_list: List[np.ndarray],
    eqllm_list: List[np.ndarray],
    is_wj4_list: List[np.ndarray],
) -> List[np.ndarray]:
    """Upgraded 7-Backbone Latent `deletion_theta` Imputer for the 47% KTEA-3 missing-DT students."""

    def _mk_u(cal, p8, wh8, pa12, pw12, eaud, epw, eqllm, iwj):
        return np.column_stack([
            iwj, cal[:, 0], cal[:, 2], cal[:, 17], cal[:, 19], cal[:, 21],
            p8, wh8, pa12, pw12, eaud, epw, eqllm,
        ])

    U_tr = _mk_u(
        cal_list[0], p8_list[0], wh8_list[0], pa12_list[0], pw12_list[0],
        eaud_list[0], epw_list[0], eqllm_list[0], is_wj4_list[0],
    )
    tgt = cal_list[0][:, 1]
    m = ~np.isnan(tgt)
    pipe = Pipeline([
        ("win", FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.5)),
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", RidgeCV(alphas=np.logspace(0.5, 3.8, 30))),
    ]).fit(U_tr[m], tgt[m])

    outs = []
    for cal, p8, wh8, pa12, pw12, eaud, epw, eqllm, iwj in zip(
        cal_list, p8_list, wh8_list, pa12_list, pw12_list, eaud_list, epw_list, eqllm_list, is_wj4_list
    ):
        dt_p = np.clip(pipe.predict(_mk_u(cal, p8, wh8, pa12, pw12, eaud, epw, eqllm, iwj)), -3.0, 3.0)
        dt_c = np.where(np.isnan(cal[:, 1]), dt_p, cal[:, 1])
        bt_c = np.where(np.isnan(cal[:, 0]), dt_c, cal[:, 0])
        outs.append(np.column_stack([dt_c, dt_p, 0.52 * bt_c + 0.48 * dt_c]))
    return outs


def fit_predict_winsor_gated_resnet(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    device: str = "cuda",
    seeds: Tuple[int, ...] = (17, 42, 89),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Outlier-Proof Winsorized (`[-3.5, +3.5]`) 3-Seed SWA Dual `[y, log(y)]` PyTorch CUDA GatedTabAudioResNet
    with stronger weight decay (`7.5e-2`) and safe fold-range prediction bounding.
    """
    prep = Pipeline([
        ("win", FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.5)),
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", RobustScaler()),
    ])
    Ztr = np.clip(prep.fit_transform(Xtr), -3.5, 3.5).astype(np.float32)
    Zva = np.clip(prep.transform(Xva), -3.5, 3.5).astype(np.float32)
    Zte = np.clip(prep.transform(Xte), -3.5, 3.5).astype(np.float32)

    mu_y, sd_y = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1.0)
    ly_tr = np.log(np.maximum(y_tr, 35.0))
    mu_ly, sd_ly = float(np.mean(ly_tr)), max(float(np.std(ly_tr)), 0.02)
    tgt_mat = np.column_stack([(y_tr - mu_y) / sd_y, (ly_tr - mu_ly) / sd_ly]).astype(np.float32)

    xt = torch.from_numpy(Ztr).to(device)
    yt = torch.from_numpy(tgt_mat).to(device)
    xva = torch.from_numpy(Zva).to(device)
    xte = torch.from_numpy(Zte).to(device)

    huber = nn.SmoothL1Loss(beta=0.75)
    mse = nn.MSELoss()
    lo_y = float(np.min(y_tr)) - 3.0
    hi_y = float(np.max(y_tr)) + 3.0

    va_acc = np.zeros(len(Xva), dtype=np.float64)
    te_acc = np.zeros(len(Xte), dtype=np.float64)

    for sd in seeds:
        torch.manual_seed(sd)
        net = GatedTabAudioResNet(Ztr.shape[1], hidden_dim=56).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.4e-3, weight_decay=7.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-4)

        swa_va = np.zeros((len(Xva), 2), dtype=np.float64)
        swa_te = np.zeros((len(Xte), 2), dtype=np.float64)
        swa_tr = np.zeros((len(Xtr), 2), dtype=np.float64)
        n_swa = 0

        for ep in range(80):
            net.train()
            opt.zero_grad()
            noise = 0.05 * torch.randn_like(xt)
            out = net(xt + noise)
            loss = 0.50 * mse(out, yt) + 0.50 * huber(out, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            sched.step()

            if ep >= 60:
                net.eval()
                with torch.inference_mode():
                    swa_tr += net(xt).cpu().numpy()
                    swa_va += net(xva).cpu().numpy()
                    swa_te += net(xte).cpu().numpy()
                n_swa += 1

        swa_tr /= max(n_swa, 1)
        swa_va /= max(n_swa, 1)
        swa_te /= max(n_swa, 1)

        py_va = swa_va[:, 0] * sd_y + mu_y
        py_te = swa_te[:, 0] * sd_y + mu_y

        ply_tr = swa_tr[:, 1] * sd_ly + mu_ly
        smear = float(np.clip(np.mean(np.exp(ly_tr - ply_tr)), 0.96, 1.06))
        plog_va = np.exp(np.clip(swa_va[:, 1] * sd_ly + mu_ly, 3.4, 5.15)) * smear
        plog_te = np.exp(np.clip(swa_te[:, 1] * sd_ly + mu_ly, 3.4, 5.15)) * smear

        va_acc += np.clip(0.48 * py_va + 0.52 * plog_va, lo_y, hi_y) / len(seeds)
        te_acc += np.clip(0.48 * py_te + 0.52 * plog_te, lo_y, hi_y) / len(seeds)

    return va_acc, te_acc


def _select_topk_fold(X_tr_f: np.ndarray, target_tr: np.ndarray, k: int, always_keep_last: int = 4) -> np.ndarray:
    n_cols = X_tr_f.shape[1]
    if n_cols <= k:
        return np.arange(n_cols)
    yc = target_tr - float(np.mean(target_tr))
    scores = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        col = X_tr_f[:, j]
        m = ~np.isnan(col)
        if int(m.sum()) < 14:
            continue
        xc = col[m] - float(np.mean(col[m]))
        denom = float(np.linalg.norm(xc) * np.linalg.norm(yc[m]))
        if denom > 1e-9:
            scores[j] = abs(float(np.dot(xc, yc[m])) / denom)
    if always_keep_last > 0:
        scores[-always_keep_last:] += 10.0
    return np.sort(np.argsort(scores)[::-1][:k])


def run_v14_hepta_cv(
    splits: List[Tuple[np.ndarray, np.ndarray]],
    is_grouped: bool,
    tr_s: List[Dict[str, str]],
    te_s: List[Dict[str, str]],
    y_train: np.ndarray,
    groups: np.ndarray,
    X_v6d_tr: np.ndarray,
    X_v6d_te: np.ndarray,
    X_p8_tr: np.ndarray,
    X_p8_te: np.ndarray,
    X_wh8_tr: np.ndarray,
    X_wh8_te: np.ndarray,
    X_pa12_tr: np.ndarray,
    X_pa12_te: np.ndarray,
    X_pw12_tr: np.ndarray,
    X_pw12_te: np.ndarray,
    X_cc8_tr: np.ndarray,
    X_cc8_te: np.ndarray,
    X_qllm20_tr: np.ndarray,
    X_qllm20_te: np.ndarray,
    E_dual_tr: np.ndarray,
    E_dual_te: np.ndarray,
    E_pw_tr: np.ndarray,
    E_pw_te: np.ndarray,
    E_qllm_tr: np.ndarray,
    E_qllm_te: np.ndarray,
    E_hepta_tr: np.ndarray,
    E_hepta_te: np.ndarray,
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
    rmap: Dict[str, Dict[str, float]],
    whmap: Dict[str, Dict[str, float]],
    pamap: Dict[str, Dict[str, float]],
    pwmap: Dict[str, Dict[str, float]],
    qlmap: Dict[str, Dict[str, float]],
    device: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    tree_learners = make_learners()
    win_learners = make_winsor_linear_learners()

    heads = [
        "v14_qllm_dec_clean_ridge",
        "v14_hepta_clean_ridge",
        "v14_hepta_core_winsor_bayes",
        "v14_hepta_core_winsor_log_bayes",
        "v14_hepta_core_winsor_huber",
        "v14_hepta_surg_dedup_log_bayes",
        "v14_hepta_catadj_winsor_log_bayes",
        "v14_hepta_resid_surg_boost",
        "v14_hepta_item_9ch_log",
        "v14_hepta_surg_lgb",
        "v14_hepta_surg_cat",
        "v14_hepta_surg_xgb",
        "v14_hepta_tabpfn_v2",
        "v14_hepta_winsor_gated_resnet",
    ]
    oof = {h: np.zeros(len(y_train)) for h in heads}
    te_pred = {h: np.zeros(len(te_s)) for h in heads}
    cnt = np.zeros(len(y_train))
    n_tot = len(splits)
    n_est_pfn = 8 if is_grouped else 4

    is_wj4_tr = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in tr_s])
    is_wj4_te = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in te_s])

    for fi, (tri, vai) in enumerate(splits):
        tf0 = time.time()
        fit_st = [tr_s[i] for i in tri]
        va_st = [tr_s[i] for i in vai]
        y_tr = y_train[tri]
        ly_tr = np.log(np.maximum(y_tr, 35.0))

        if is_grouped:
            in_sp = list(GroupKFold(4).split(fit_st, y_tr, groups[tri]))
        else:
            in_sp = list(KFold(4, shuffle=True, random_state=42 + fi).split(fit_st))

        # 1. Zero-Leakage Multi-Form De-Duplicated IRT + Hepta-ASR 2PL-IRT + Ceiling/Floor + Hepta CAT Residuals
        irt_tr, irt_va, irt_te = compute_fold_dedup_irt_features(fit_st, [fit_st, va_st, te_s], c_by_s, amap)
        cal_tr, cal_va, cal_te = fit_apply_hepta_asr_psychometrics(
            fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap, pamap, pwmap, qlmap, amap
        )
        cat_tr, cat_va, cat_te = compute_hepta_cat_item_residuals(
            fit_st, [fit_st, va_st, te_s], c_by_s, pmap, whmap, pamap, rmap, amap, pwmap, qlmap
        )

        # 2. Fold-Internal Within-School Sign-Consistency Screening of Qwen3-LLM Biomarkers!
        q_keep = screen_school_consistent_cols_fold(X_qllm20_tr[tri], y_tr, groups[tri], min_sign_frac=0.70, min_abs_r=0.05)
        Xql_tr = X_qllm20_tr[tri][:, q_keep]
        Xql_va = X_qllm20_tr[vai][:, q_keep]
        Xql_te = X_qllm20_te[:, q_keep]

        # 3. De-Prompted & Domain-Cleaned 7-Backbone Speech Manifolds
        Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(
            E_dual_tr[tri], [E_dual_tr[vai], E_dual_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Epw_tr, [Epw_va, Epw_te] = clean_audio_fold(
            E_pw_tr[tri], [E_pw_tr[vai], E_pw_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Eql_tr, [Eql_va, Eql_te] = clean_audio_fold(
            E_qllm_tr[tri], [E_qllm_tr[vai], E_qllm_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Ehp_tr, [Ehp_va, Ehp_te] = clean_audio_fold(
            E_hepta_tr[tri], [E_hepta_tr[vai], E_hepta_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(
            E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )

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

        oof["v14_qllm_dec_clean_ridge"][vai] += eql_va
        te_pred["v14_qllm_dec_clean_ridge"] += eql_te / n_tot
        oof["v14_hepta_clean_ridge"][vai] += ehp_va
        te_pred["v14_hepta_clean_ridge"] += ehp_te / n_tot

        ed_oof = np.zeros(len(tri))
        epw_oof = np.zeros(len(tri))
        eql_oof = np.zeros(len(tri))
        ew_oof = np.zeros(len(tri))
        for itr, iva in in_sp:
            ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
            epw_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Epw_tr[itr], y_tr[itr]).predict(Epw_tr[iva])
            eql_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Eql_tr[itr], y_tr[itr]).predict(Eql_tr[iva])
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

        # View G+: Dedicated Hepta CAT-Adjusted Psychometric View
        Xcat_tr = np.hstack([irt_tr[:, :19], cal_tr, dt_tr, cat_tr, emb_sc_tr])
        Xcat_va = np.hstack([irt_va[:, :19], cal_va, dt_va, cat_va, emb_sc_va])
        Xcat_te = np.hstack([irt_te[:, :19], cal_te, dt_te, cat_te, emb_sc_te])
        vp_cat, tp_cat = fit_predict_winsor_logy(win_learners["win_bayes"], Xcat_tr, y_tr, Xcat_va, Xcat_te)
        oof["v14_hepta_catadj_winsor_log_bayes"][vai] += vp_cat
        te_pred["v14_hepta_catadj_winsor_log_bayes"] += tp_cat / n_tot

        # Compact Hepta Core View (Zero Proctor Tail Shortcuts, Within-School Consistent!)
        Xhcore_tr = np.hstack([
            irt_tr[:, :19], cal_tr, dt_tr, cat_tr,
            X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], X_pw12_tr[tri], X_cc8_tr[tri], Xql_tr,
            emb_sc_tr,
        ])
        Xhcore_va = np.hstack([
            irt_va[:, :19], cal_va, dt_va, cat_va,
            X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], X_pw12_tr[vai], X_cc8_tr[vai], Xql_va,
            emb_sc_va,
        ])
        Xhcore_te = np.hstack([
            irt_te[:, :19], cal_te, dt_te, cat_te,
            X_p8_te, X_wh8_te, X_pa12_te, X_pw12_te, X_cc8_te, Xql_te,
            emb_sc_te,
        ])

        mb_hc = win_learners["win_bayes"]().fit(Xhcore_tr, y_tr)
        oof["v14_hepta_core_winsor_bayes"][vai] += mb_hc.predict(Xhcore_va)
        te_pred["v14_hepta_core_winsor_bayes"] += mb_hc.predict(Xhcore_te) / n_tot

        vp_hcl, tp_hcl = fit_predict_winsor_logy(win_learners["win_bayes"], Xhcore_tr, y_tr, Xhcore_va, Xhcore_te)
        oof["v14_hepta_core_winsor_log_bayes"][vai] += vp_hcl
        te_pred["v14_hepta_core_winsor_log_bayes"] += tp_hcl / n_tot

        m_hub = win_learners["win_huber"]().fit(Xhcore_tr, y_tr)
        oof["v14_hepta_core_winsor_huber"][vai] += m_hub.predict(Xhcore_va)
        te_pred["v14_hepta_core_winsor_huber"] += m_hub.predict(Xhcore_te) / n_tot

        # Full De-Duplicated Hepta Surgical View
        Xhsurg_tr = np.hstack([
            X_v6d_tr[tri], X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], X_pw12_tr[tri],
            X_cc8_tr[tri], Xql_tr, irt_tr, cal_tr, dt_tr, cat_tr, emb_sc_tr,
        ])
        Xhsurg_va = np.hstack([
            X_v6d_tr[vai], X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], X_pw12_tr[vai],
            X_cc8_tr[vai], Xql_va, irt_va, cal_va, dt_va, cat_va, emb_sc_va,
        ])
        Xhsurg_te = np.hstack([
            X_v6d_te, X_p8_te, X_wh8_te, X_pa12_te, X_pw12_te,
            X_cc8_te, Xql_te, irt_te, cal_te, dt_te, cat_te, emb_sc_te,
        ])

        vp_hsl, tp_hsl = fit_predict_winsor_logy(win_learners["win_bayes"], Xhsurg_tr, y_tr, Xhsurg_va, Xhsurg_te)
        oof["v14_hepta_surg_dedup_log_bayes"][vai] += vp_hsl
        te_pred["v14_hepta_surg_dedup_log_bayes"] += tp_hsl / n_tot

        # Non-Linear GBDT Trio on Winsorized De-Duplicated Hepta Surgical View
        win_tree = FoldQuantileWinsorizer(q_low=0.5, q_high=99.5, z_cap=4.0).fit(Xhsurg_tr)
        Xtr_wt, Xva_wt, Xte_wt = win_tree.transform(Xhsurg_tr), win_tree.transform(Xhsurg_va), win_tree.transform(Xhsurg_te)
        lgb_va_fold = np.zeros(len(vai), dtype=np.float64)
        lgb_te_fold = np.zeros(len(te_s), dtype=np.float64)
        for h_nm, lk in (
            ("v14_hepta_surg_lgb", "lgb"),
            ("v14_hepta_surg_cat", "cat"),
            ("v14_hepta_surg_xgb", "xgb"),
        ):
            mt = tree_learners[lk]().fit(Xtr_wt, y_tr)
            p_va_t, p_te_t = mt.predict(Xva_wt), mt.predict(Xte_wt)
            oof[h_nm][vai] += p_va_t
            te_pred[h_nm] += p_te_t / n_tot
            if lk == "lgb":
                lgb_va_fold = p_va_t
                lgb_te_fold = p_te_t

        # True-OOF 55,296d Hepta Speech Manifold + Whisper-Dec Residual Booster!
        bs_oof = np.zeros(len(tri))
        for itr, iva in in_sp:
            b_in, _ = fit_predict_winsor_logy(win_learners["win_bayes"], Xhsurg_tr[itr], y_tr[itr], Xhsurg_tr[iva], Xhsurg_tr[iva[:1]])
            l_in = tree_learners["lgb"]().fit(Xtr_wt[itr], y_tr[itr]).predict(Xtr_wt[iva])
            bs_oof[iva] = 0.68 * b_in + 0.32 * l_in
        res_tr = y_tr - bs_oof
        m_res_hp = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ehp_tr, res_tr)
        m_res_wd = RidgeCV(alphas=np.logspace(1.5, 5.5, 30), gcv_mode="eigen").fit(Ew_tr, res_tr)

        anch_va = 0.68 * vp_hsl + 0.32 * lgb_va_fold
        anch_te = 0.68 * tp_hsl + 0.32 * lgb_te_fold
        oof["v14_hepta_resid_surg_boost"][vai] += anch_va + 0.62 * m_res_hp.predict(Ehp_va) + 0.12 * m_res_wd.predict(Ew_va)
        te_pred["v14_hepta_resid_surg_boost"] += (anch_te + 0.62 * m_res_hp.predict(Ehp_te) + 0.12 * m_res_wd.predict(Ew_te)) / n_tot

        # 9-Channel Hepta-ASR Student x Prompt Item Tensor (Deduplicated per Student x Prompt!)
        items = sorted({(s["instrument"], c["task"], (c.get("expected_text") or "").strip()) for s in fit_st for c in c_by_s[s["subject_id"]]})
        it_idx = {it: i for i, it in enumerate(items)}
        K = len(items)

        def _mk_9ch(st_list: List[Dict[str, str]]) -> np.ndarray:
            M = np.zeros((len(st_list), 9 * K), dtype=np.float64)
            for ri, s in enumerate(st_list):
                inst = s["instrument"]
                for c in c_by_s[s["subject_id"]]:
                    key = (inst, c["task"], (c.get("expected_text") or "").strip())
                    if key not in it_idx:
                        continue
                    j = it_idx[key]
                    M[ri, j] = 1.0
                    sc = _safe_float(c.get("item_score", ""))
                    fn = c["filename"]
                    pm = pmap.get(fn)
                    wh = whmap.get(fn)
                    pa = pamap.get(fn)
                    af = amap.get(fn)
                    pw = pwmap.get(fn)
                    ql = qlmap.get(fn)

                    psim = pm["pask_window_sim"] if (pm and pm["pask_non_empty"] > 0.5) else 0.0
                    wrec = (0.5 * wh["whisp_prob_mean"] + 0.5 * wh["whisp_top1_acc"]) if wh else 0.0
                    hsim = pa["hub_gsim"] if (pa and pa.get("hub_non_empty", 1.0) > 0.5) else 0.0
                    pwsim = float(np.clip(0.5 + 2.0 * pw["pword_mono_sim"], 0.0, 1.0)) if pw else 0.0
                    qprob = (1.0 / (1.0 + math.exp(-0.35 * max(-12.0, min(12.0, ql["qllm_logit_margin"]))))) if ql else 0.0
                    act = min(af["active_speech_sec"], 6.0) if af else 1.0

                    if not math.isnan(sc):
                        if sc >= 0.5:
                            M[ri, K + j] = 1.0
                            M[ri, 4 * K + j] = 1.0 / (0.5 + act)
                        else:
                            M[ri, 2 * K + j] = 1.0
                    M[ri, 3 * K + j] = psim
                    M[ri, 5 * K + j] = wrec
                    M[ri, 6 * K + j] = hsim
                    M[ri, 7 * K + j] = pwsim
                    M[ri, 8 * K + j] = qprob
            return M

        Mtr, Mva, Mte = _mk_9ch(fit_st), _mk_9ch(va_st), _mk_9ch(te_s)
        m_itl = RidgeCV(alphas=np.logspace(0.8, 4.8, 40), gcv_mode="eigen").fit(Mtr, ly_tr)
        sm_it = float(np.clip(np.mean(np.exp(ly_tr - m_itl.predict(Mtr))), 0.96, 1.06))
        oof["v14_hepta_item_9ch_log"][vai] += np.exp(np.clip(m_itl.predict(Mva), 3.4, 5.15)) * sm_it
        te_pred["v14_hepta_item_9ch_log"] += (np.exp(np.clip(m_itl.predict(Mte), 3.4, 5.15)) * sm_it) / n_tot

        # PriorLabs-TabPFN v2 on Top-56 Winsorized Hepta Core
        win_pfn = FoldQuantileWinsorizer(q_low=0.5, q_high=99.5, z_cap=3.8).fit(Xhcore_tr)
        Xhc_tr_w = win_pfn.transform(Xhcore_tr)
        Xhc_va_w = win_pfn.transform(Xhcore_va)
        Xhc_te_w = win_pfn.transform(Xhcore_te)

        idx_pfn = _select_topk_fold(Xhc_tr_w, y_tr, k=56, always_keep_last=4)
        X_vt = np.vstack([Xhc_va_w[:, idx_pfn], Xhc_te_w[:, idx_pfn]]).astype(np.float32, copy=False)
        mpfn = TabPFNRegressor(
            device=device,
            n_estimators=n_est_pfn,
            categorical_features_indices=[],
            inference_precision=torch.float32,
            memory_saving_mode=True,
            n_jobs=1,
            random_state=1400 + fi,
        )
        mpfn.fit(Xhc_tr_w[:, idx_pfn].astype(np.float32, copy=False), y_tr.astype(np.float32, copy=False))
        pfn_preds = np.asarray(mpfn.predict(X_vt), dtype=np.float64)
        del mpfn
        if device == "cuda":
            torch.cuda.empty_cache()
        oof["v14_hepta_tabpfn_v2"][vai] += pfn_preds[: len(vai)]
        te_pred["v14_hepta_tabpfn_v2"] += pfn_preds[len(vai) :] / n_tot

        # Winsorized & Bounded PyTorch CUDA 3-Seed SWA GatedTabAudioResNet
        rn_va, rn_te = fit_predict_winsor_gated_resnet(
            Xhcore_tr, y_tr, Xhcore_va, Xhcore_te, device=device, seeds=(1500 + fi, 1600 + fi, 1700 + fi)
        )
        oof["v14_hepta_winsor_gated_resnet"][vai] += rn_va
        te_pred["v14_hepta_winsor_gated_resnet"] += rn_te / n_tot

        cnt[vai] += 1.0
        if fi == 0 or (fi + 1) % 5 == 0 or (fi + 1) == n_tot:
            vram = torch.cuda.max_memory_reserved() / 1e6 if device == "cuda" else 0.0
            print(
                f"  [{'GKF' if is_grouped else 'RKF'}] fold {fi+1:02d}/{n_tot} "
                f"(q_keep={len(q_keep)}, {time.time()-tf0:.1f}s, resvVRAM={vram:.0f}MB)",
                flush=True,
            )

    return {h: oof[h] / np.maximum(cnt, 1.0) for h in heads}, te_pred


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")

    z12b = np.load(data_dir / "v12b_full_74_oof_cache.npz", allow_pickle=True)
    y = z12b["y_train"]
    names_12b = [str(x) for x in z12b["names"]]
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
    pw_sids = [str(x) for x in pw_npz["subject_ids"]]
    pw_idx = {sid: i for i, sid in enumerate(pw_sids)}
    pw_et, pw_ct, pw_es, pw_cs = pw_npz["emb_task_mean"], pw_npz["emb_task_cnt"], pw_npz["emb_score_mean"], pw_npz["emb_score_cnt"]

    ql_npz = np.load(data_dir / "qwen3_llm_student_emb.npz", allow_pickle=True)
    ql_sids = [str(x) for x in ql_npz["subject_ids"]]
    ql_idx = {sid: i for i, sid in enumerate(ql_sids)}
    ql_et, ql_ct, ql_es, ql_cs = ql_npz["emb_task_mean"], ql_npz["emb_task_cnt"], ql_npz["emb_score_mean"], ql_npz["emb_score_cnt"]

    c_by_s: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for c in tr_c:
        c_by_s[c["subject_id"]].append(c)
    for c in te_c:
        c_by_s[c["subject_id"]].append(c)

    ipa_len = DynamicIpaLenDict()
    X_v6d_tr, v6d_cols = build_dedup_surgical_student_table(tr_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_v6d_te, _ = build_dedup_surgical_student_table(te_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_p8_tr, X_p8_te = build_top8_pasketti_biomarkers(tr_s, c_by_s, pmap), build_top8_pasketti_biomarkers(te_s, c_by_s, pmap)
    X_wh8_tr, X_wh8_te = build_top8_whisper_biomarkers(tr_s, c_by_s, whmap), build_top8_whisper_biomarkers(te_s, c_by_s, whmap)
    X_pa12_tr, X_pa12_te = build_top12_v10_biomarkers(tr_s, c_by_s, pamap), build_top12_v10_biomarkers(te_s, c_by_s, pamap)
    X_pw12_tr, X_pw12_te = build_pasketti_word_biomarkers(tr_s, c_by_s, pwmap), build_pasketti_word_biomarkers(te_s, c_by_s, pwmap)
    X_cc8_tr = build_clean_within_school_contrast_view(tr_s, c_by_s, rmap, wmap, pmap, whmap, pamap, pwmap)
    X_cc8_te = build_clean_within_school_contrast_view(te_s, c_by_s, rmap, wmap, pmap, whmap, pamap, pwmap)
    X_qllm20_tr = build_qwen3_llm_biomarkers(tr_s, c_by_s, qlmap)
    X_qllm20_te = build_qwen3_llm_biomarkers(te_s, c_by_s, qlmap)

    # Print Empirical Within-School & Test-Outlier Forensic Report for all new Qwen3-LLM & Clean Contrast features!
    idx_12b_best = names_12b.index("v12b_hexa_resid_surg_boost")
    v12b_ref_oof = 0.22 * z12b["oof_g_mat"][:, idx_12b_best] + 0.78 * z12b["oof_r_mat"][:, idx_12b_best]
    rep = audit_within_school_and_outliers(
        np.hstack([X_qllm20_tr, X_cc8_tr]),
        np.hstack([X_qllm20_te, X_cc8_te]),
        QWEN3_LLM_BIOMARKER_COLS + CLEAN_CONTRAST_COLS,
        y,
        v12b_ref_oof,
        groups,
    )
    print("\n=== WITHIN-SCHOOL SIGN CONSISTENCY & TEST OUTLIER AUDIT (v14 New Biomarkers) ===", flush=True)
    for row in sorted(rep, key=lambda d: abs(float(d["r_y"])), reverse=True):
        print(
            f"  {str(row['name']):22s} | r_y={float(row['r_y']):+.4f} | r_res12b={float(row['r_res']):+.4f} | "
            f"schools(+/-)={row['pos_schools']:2d}/{row['neg_schools']:2d} ({float(row['sign_consistency'])*100:4.0f}%) | "
            f"max_te_z: raw={float(row['max_te_z_raw']):.2f} -> win={float(row['max_te_z_win']):.2f}",
            flush=True,
        )

    _, E_dual_tr = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    _, E_dual_te = build_fused_speech_manifold(te_sids, w_by_sid, p_by_sid)
    E_hub_tr, _ = build_v10_para_blocks(tr_sids, para_by_sid)
    E_hub_te, _ = build_v10_para_blocks(te_sids, para_by_sid)
    E_pw_tr = build_proper_pasketti_word_manifold(tr_sids, pw_idx, pw_et, pw_ct, pw_es, pw_cs)
    E_pw_te = build_proper_pasketti_word_manifold(te_sids, pw_idx, pw_et, pw_ct, pw_es, pw_cs)
    E_qllm_tr = build_proper_qwen3_llm_manifold(tr_sids, ql_idx, ql_et, ql_ct, ql_es, ql_cs)
    E_qllm_te = build_proper_qwen3_llm_manifold(te_sids, ql_idx, ql_et, ql_ct, ql_es, ql_cs)

    # Unified 55,296-dim 7-Backbone Child-Speech Acoustic-Phonetic-Lexical-LLM Manifold!
    E_hepta_tr = np.hstack([E_dual_tr, 0.35 * E_hub_tr, 0.35 * E_pw_tr, 0.35 * E_qllm_tr])
    E_hepta_te = np.hstack([E_dual_te, 0.35 * E_hub_te, 0.35 * E_pw_te, 0.35 * E_qllm_te])
    E_wdec_tr, E_wdec_te = build_whisper_dec_manifold(tr_sids, wh_by_sid), build_whisper_dec_manifold(te_sids, wh_by_sid)
    print(f"\nUnified 7-Backbone Hepta Manifold shape: train={E_hepta_tr.shape}, test={E_hepta_te.shape}", flush=True)

    # Strictly Train-Only Prompt Vocabulary (`tr_c` ONLY — 100% Rule-4 Test-Sample Independent!)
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

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    print(f"\nTraining 14 Orthogonal v14 Hepta-Backbone Heads across 30 folds on {device}...", flush=True)
    og_14, tg_14 = run_v14_hepta_cv(
        gkf, True, tr_s, te_s, y, groups,
        X_v6d_tr, X_v6d_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te, X_pa12_tr, X_pa12_te,
        X_pw12_tr, X_pw12_te, X_cc8_tr, X_cc8_te, X_qllm20_tr, X_qllm20_te,
        E_dual_tr, E_dual_te, E_pw_tr, E_pw_te, E_qllm_tr, E_qllm_te, E_hepta_tr, E_hepta_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, amap, wmap, pmap, rmap, whmap, pamap, pwmap, qlmap, device,
    )
    or_14, tr_14 = run_v14_hepta_cv(
        rkf, False, tr_s, te_s, y, groups,
        X_v6d_tr, X_v6d_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te, X_pa12_tr, X_pa12_te,
        X_pw12_tr, X_pw12_te, X_cc8_tr, X_cc8_te, X_qllm20_tr, X_qllm20_te,
        E_dual_tr, E_dual_te, E_pw_tr, E_pw_te, E_qllm_tr, E_qllm_te, E_hepta_tr, E_hepta_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, amap, wmap, pmap, rmap, whmap, pamap, pwmap, qlmap, device,
    )

    v14_names = list(og_14.keys())
    print("\n=== v14 HEPTA-BACKBONE STANDALONE 30-FOLD ZERO-LEAKAGE SUMMARY ===", flush=True)
    for h in v14_names:
        te_bl = 0.22 * tg_14[h] + 0.78 * tr_14[h]
        print(
            f"  [{h:34s}] GKF R2 = {r2_score(y, og_14[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_14[h]):.5f} | "
            f"TE_std = {float(np.std(te_bl)):.2f} [{float(np.min(te_bl)):.1f}, {float(np.max(te_bl)):.1f}]",
            flush=True,
        )

    all_names = names_12b + v14_names
    G_all = np.column_stack([z12b["oof_g_mat"]] + [og_14[h] for h in v14_names])
    R_all = np.column_stack([z12b["oof_r_mat"]] + [or_14[h] for h in v14_names])
    TG_all = np.column_stack([z12b["te_g_mat"]] + [tg_14[h] for h in v14_names])
    TR_all = np.column_stack([z12b["te_r_mat"]] + [tr_14[h] for h in v14_names])

    out_cache = data_dir / "v14_hepta_oof_cache.npz"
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
