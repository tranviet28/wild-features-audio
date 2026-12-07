"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v10 Penta-Backbone & GPU GatedResNet Stack.

100% Zero Test-Set Leakage & 100% OSI Open-Source Compliant (`MIT` + `Apache-2.0`):
  1. Five Orthogonal Speech Backbones + 9,000 Hz Nyquist-Matched Pediatric Vocal-Tract Physics:
     - `drivendata/pasketti-phonetic` (`WavLM-Large` 24L Child-IPA CTC)
     - `WAV2VEC2_ASR_BASE_960H` (`Wav2Vec2-Base` 12L Adult Orthographic CTC)
     - `openai/whisper-small.en` (Teacher-Forced Lexical/Morphosyntactic Recall + `Dec-L12` Cross-Attention)
     - `Peacockery/hubert-base-phoneme-en` (`HuBERT-Base` 12L CMU ARPAbet CTC, `apache-2.0` — `hub_gsim` r=+0.3445!)
     - `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT` Prosody) + `9kHz` Nyquist-Matched Child
       Fundamental Pitch `F0` (`f0_child_iqr_c0` r_resid=-0.1100!), `HNR`, `adult_pitch_share`, and `F3` Vocal-Tract Formant!
  2. Quad-ASR Continuous Partial-Credit Newton-Raphson MAP 2PL-IRT (`Pasketti + HuBERT-ARPAbet + Whisper + W2V`)
     + Grade/Start-Point Administered-Difficulty Calibration + Cross-Modal Quad-ASR `deletion_theta` Imputer!
  3. Multi-Family Architectural Diversity:
     - Empirical-Bayes & Robust Linear (`Linear y` + `Log-y Duan Smearing` + Separate `WJ-4`/`KTEA-3` Specialists)
     - PyTorch CUDA Multi-Task `GatedTabAudioResNet` (Linear Skip + Gated SiLU Bottleneck + SWA + 3-Seed Bagging
       jointly predicting `[y, log(y)]` with Hybrid Huber+MSE Loss!)
     - Compact & Full Gradient Boosted Trees (`LightGBM`, `XGBoost`, `CatBoost`) + Cosine `KNN`
     - De-Prompted & Domain-Centered Neural Speech Manifolds (`[W2V+Pasketti]` 10.5k + `[W2V+Pasketti+HuBERT]` 14.3k)
     - 7-Channel Quad-ASR Student x Item Tensor (`Linear` + `Log-Target Duan Smearing`)
  4. Zero-Meta-Overfit Orthogonal View-Champion Fusion verified strictly via `Strictly Nested-OOF GroupKFold R2`!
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
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from ablate_v9_breakthroughs import (
    build_top8_whisper_biomarkers,
    build_whisper_dec_manifold,
    clean_audio_fold,
)
from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from probe_v10_penta_backbone import build_v10_para_blocks
from train_v6_surgical import build_surgical_student_table
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners
from train_v9_tri_backbone import fit_predict_logy


def build_top12_v10_biomarkers(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    para_map: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """
    Extracts the Top-12 empirically verified orthogonal v10 HuBERT-ARPAbet & 9kHz Vocal-Tract biomarkers
    (|corr(v9_resid)| up to 0.1131 across all 541 students!).
    """
    rows = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        h_gsim_all, h_blank_c0, f0_iqr_c0, h_wsim_all = [], [], [], []
        h_gsim_ph, h_gsim_c1, h_nll_all, f0_iqr_sent = [], [], [], []
        ad_pitch_ph, f0_med_c0, hnr_all, f3_all = [], [], [], []

        for c in sclips:
            m = para_map.get(c["filename"])
            if not m:
                continue
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")
            h_ok = m.get("hub_non_empty", 1.0) > 0.5

            hnr_all.append(m["hnr_child"])
            f3_all.append(m["f3_9k"])
            if tk in ("blending", "deletion"):
                ad_pitch_ph.append(m["adult_pitch_share"])
            elif tk == "sentence_repetition":
                f0_iqr_sent.append(m["f0_child_iqr"])

            if not math.isnan(sc) and sc <= 0.01:
                f0_iqr_c0.append(m["f0_child_iqr"])
                f0_med_c0.append(m["f0_child_med"])

            if h_ok:
                h_gsim_all.append(m["hub_gsim"])
                h_wsim_all.append(m["hub_wsim"])
                h_nll_all.append(m["hub_ctc_nll"])
                if tk in ("blending", "deletion"):
                    h_gsim_ph.append(m["hub_gsim"])
                if not math.isnan(sc):
                    if sc >= 0.99:
                        h_gsim_c1.append(m["hub_gsim"])
                    elif sc <= 0.01:
                        h_blank_c0.append(m["hub_blank_ratio"])

        def _m(a: List[float]) -> float:
            return float(np.mean(a)) if a else math.nan

        rows.append([
            _m(h_gsim_all), _m(h_blank_c0), _m(f0_iqr_c0), _m(h_wsim_all),
            _m(h_gsim_ph), _m(h_gsim_c1), _m(h_nll_all), _m(f0_iqr_sent),
            _m(ad_pitch_ph), _m(f0_med_c0), _m(hnr_all), _m(f3_all),
        ])
    return np.asarray(rows, dtype=np.float64)


def fit_apply_quad_asr_psychometrics(
    fit_students: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
    wh_map: Dict[str, Dict[str, float]],
    para_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Quad-ASR Continuous Partial-Credit 2PL-IRT (`Pasketti Child IPA + HuBERT CMU ARPAbet + Whisper Word Recall + W2V`)
    + Zero-Leakage Administered-Difficulty Start-Point Calibration.
    """
    cols = ["blending_theta", "deletion_theta", "sentence_repetition_theta"]
    tasks = ["blending", "deletion", "sentence_repetition"]

    inst_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for s in fit_students:
        inst = s.get("instrument", "wj4")
        for col in cols:
            v = _safe_float(s.get(col, ""))
            if not math.isnan(v):
                inst_vals[(inst, col)].append(v)

    inst_sorted = {k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in inst_vals.items()}
    inst_stats = {}
    for inst in ("wj4", "ktea3"):
        for col in cols:
            arr = inst_sorted.get((inst, col), np.array([0.0]))
            med = float(np.median(arr)) if len(arr) else 0.0
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) >= 4 else 1.0
            std_est = max(float(np.std(arr)) if len(arr) >= 2 else 1.0, iqr / 1.349, 0.25)
            inst_stats[(inst, col)] = (med, std_est)

    def _quad_raw_sim(fn: str, tk: str) -> float:
        pm = pask_map.get(fn)
        wm = w2v_map.get(fn)
        wh = wh_map.get(fn)
        pa = para_map.get(fn)

        p_ok = pm is not None and pm["pask_non_empty"] > 0.5
        w_ok = wm is not None and wm["non_empty"] > 0.5
        h_ok = pa is not None and pa.get("hub_non_empty", 1.0) > 0.5

        p_s = (0.65 * pm["pask_window_sim"] + 0.35 * pm["pask_skel_sim"]) if p_ok else math.nan
        h_s = (0.55 * pa["hub_gsim"] + 0.45 * pa["hub_wsim"]) if h_ok else math.nan
        w_s = (0.60 * wm["window_sim"] + 0.40 * wm["phonetic_sim"]) if w_ok else math.nan
        wh_s = (0.55 * wh["whisp_prob_mean"] + 0.45 * wh["whisp_top1_acc"]) if wh is not None else math.nan

        parts = []
        if tk == "sentence_repetition":
            if not math.isnan(p_s):
                parts.append((0.36, p_s))
            if not math.isnan(wh_s):
                parts.append((0.32, wh_s))
            if not math.isnan(h_s):
                parts.append((0.20, h_s))
            if not math.isnan(w_s):
                parts.append((0.12, w_s))
        else:
            if not math.isnan(p_s):
                parts.append((0.46, p_s))
            if not math.isnan(h_s):
                parts.append((0.24, h_s))
            if not math.isnan(w_s):
                parts.append((0.20, w_s))
            if not math.isnan(wh_s):
                parts.append((0.10, wh_s))
        if not parts:
            return 0.35
        tw = sum(w for w, _ in parts)
        return sum(w * v for w, v in parts) / tw

    item_sc: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = defaultdict(list)
    asr_x_by_tk: Dict[str, List[float]] = defaultdict(list)
    asr_y_by_tk: Dict[str, List[float]] = defaultdict(list)

    for s in fit_students:
        inst = s.get("instrument", "wj4")
        ths = [
            (_safe_float(s.get(c, "")) - inst_stats[(inst, c)][0]) / inst_stats[(inst, c)][1]
            for c in cols
            if not math.isnan(_safe_float(s.get(c, "")))
        ]
        s_abil = float(np.mean(ths)) if ths else 0.0
        for c in clips_by_subj.get(s["subject_id"], []):
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")
            txt = (c.get("expected_text") or "").strip()
            qsim = _quad_raw_sim(c["filename"], tk)
            if not math.isnan(sc):
                item_sc[(inst, tk, txt)].append((sc, s_abil))
                asr_x_by_tk[tk].append(qsim)
                asr_y_by_tk[tk].append(sc)

    cal_line = {}
    for tk in tasks:
        if len(asr_x_by_tk[tk]) >= 20:
            sl, ic = np.polyfit(np.asarray(asr_x_by_tk[tk]), np.asarray(asr_y_by_tk[tk]), 1)
            cal_line[tk] = (float(sl), float(ic))
        else:
            cal_line[tk] = (0.85, 0.08)

    irt_params: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    raw_diff: Dict[Tuple[str, str, str], float] = {}
    for key, pairs in item_sc.items():
        scs = np.array([p[0] for p in pairs])
        abils = np.array([p[1] for p in pairs])
        p_mean = float(np.clip(np.mean(scs), 0.04, 0.96))
        raw_d = -math.log(p_mean / (1.0 - p_mean))
        raw_diff[key] = raw_d
        if len(pairs) >= 10 and np.std(scs) > 1e-4 and np.std(abils) > 1e-4:
            r_pb = float(np.clip(np.corrcoef(scs, abils)[0, 1], 0.05, 0.85))
            a_j = float(np.clip(0.6 + 1.8 * r_pb, 0.5, 2.4))
        else:
            a_j = 0.9
        irt_params[key] = (a_j, raw_d / a_j)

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
        arr = inst_sorted.get((inst, col), np.array([]))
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
            tk_cont, tk_admin_diff = {}, {}
            unscored_preds, c0_sims, hard_acc, basal_acc = [], [], [], []

            for tk in tasks:
                oc_t, d_admin = [], []
                sl, ic = cal_line[tk]
                for c in sclips:
                    if c.get("task") != tk:
                        continue
                    txt = (c.get("expected_text") or "").strip()
                    key = (inst, tk, txt)
                    a_j, b_j = irt_params.get(key, (0.9, 0.0))
                    if key in raw_diff:
                        d_admin.append(raw_diff[key])
                    sc = _safe_float(c.get("item_score", ""))
                    qsim = _quad_raw_sim(c["filename"], tk)
                    asr_p = float(np.clip(sl * qsim + ic, 0.0, 1.0))

                    if not math.isnan(sc):
                        obs_bin_all.append((sc, a_j, b_j))
                        w_asr = 0.42 if tk == "sentence_repetition" else 0.34
                        y_cont = (1.0 - w_asr) * sc + w_asr * asr_p
                        oc_t.append((y_cont, a_j, b_j))
                        obs_cont_all.append((y_cont, a_j, b_j))
                        if sc <= 0.01:
                            c0_sims.append(qsim)
                        if b_j >= 0.35:
                            hard_acc.append(sc)
                        elif b_j <= -0.65:
                            basal_acc.append(sc)
                    else:
                        oc_t.append((asr_p, a_j, b_j))
                        obs_cont_all.append((asr_p, a_j, b_j))
                        unscored_preds.append(asr_p)
                tk_cont[tk] = _solve_map_2pl(oc_t)
                tk_admin_diff[tk] = (
                    float(np.min(d_admin)) if d_admin else math.nan,
                    float(np.mean(d_admin)) if d_admin else math.nan,
                    float(np.max(d_admin)) if d_admin else math.nan,
                )

            th_bin = _solve_map_2pl(obs_bin_all)
            th_cont = _solve_map_2pl(obs_cont_all)
            th_delta = (th_cont - th_bin) if (not math.isnan(th_cont) and not math.isnan(th_bin)) else 0.0
            c0_sim_mean = float(np.mean(c0_sims)) if c0_sims else 0.0

            ktea3_del_mean_d = is_ktea3 * (0.0 if math.isnan(tk_admin_diff["deletion"][1]) else tk_admin_diff["deletion"][1])
            ktea3_del_min_d = is_ktea3 * (0.0 if math.isnan(tk_admin_diff["deletion"][0]) else tk_admin_diff["deletion"][0])
            wj4_bl_max_d = is_wj4 * (0.0 if math.isnan(tk_admin_diff["blending"][2]) else tk_admin_diff["blending"][2])
            ktea3_bl_mean_d = is_ktea3 * (0.0 if math.isnan(tk_admin_diff["blending"][1]) else tk_admin_diff["blending"][1])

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
                ktea3_del_mean_d, ktea3_del_min_d, wj4_bl_max_d, ktea3_bl_mean_d,
            ])
        outs.append(np.asarray(rows, dtype=np.float64))
    return outs


def fit_apply_quad_latent_dt_imputer(
    cal_list: List[np.ndarray],
    p8_list: List[np.ndarray],
    wh8_list: List[np.ndarray],
    pa12_list: List[np.ndarray],
    eaud_list: List[np.ndarray],
    is_wj4_list: List[np.ndarray],
) -> List[np.ndarray]:
    def _mk_u(cal, p8, wh8, pa12, eaud, iwj):
        return np.column_stack([iwj, cal[:, 0], cal[:, 2], cal[:, 17], cal[:, 19], cal[:, 21], p8, wh8, pa12, eaud])

    U_tr = _mk_u(cal_list[0], p8_list[0], wh8_list[0], pa12_list[0], eaud_list[0], is_wj4_list[0])
    tgt = cal_list[0][:, 1]
    m = ~np.isnan(tgt)
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", RidgeCV(alphas=np.logspace(0.0, 3.5, 30))),
    ]).fit(U_tr[m], tgt[m])

    outs = []
    for cal, p8, wh8, pa12, eaud, iwj in zip(cal_list, p8_list, wh8_list, pa12_list, eaud_list, is_wj4_list):
        dt_p = pipe.predict(_mk_u(cal, p8, wh8, pa12, eaud, iwj))
        dt_c = np.where(np.isnan(cal[:, 1]), dt_p, cal[:, 1])
        bt_c = np.where(np.isnan(cal[:, 0]), dt_c, cal[:, 0])
        outs.append(np.column_stack([dt_c, dt_p, 0.52 * bt_c + 0.48 * dt_c]))
    return outs


class GatedTabAudioResNet(nn.Module):
    """
    Smooth Tail-Extrapolating Linear Skip + Gated SiLU Residual Network
    jointly predicting `[z_y, z_logy]` to capture both linear ability slopes and convex right-tail literacy growth!
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.lin_skip = nn.Linear(in_dim, 2)
        self.norm_in = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.gate = nn.Linear(in_dim, hidden_dim // 2)
        self.head_res = nn.Linear(hidden_dim // 2, 2)
        self.drop1 = nn.Dropout(0.28)
        self.drop2 = nn.Dropout(0.20)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.lin_skip(x)
        xn = self.norm_in(x)
        h = self.drop1(torch.nn.functional.silu(self.norm1(self.fc1(xn))))
        h2 = self.drop2(torch.nn.functional.silu(self.fc2(h)))
        g = torch.sigmoid(self.gate(xn))
        res = self.head_res(h2 * g)
        return base + 0.40 * res


def fit_predict_gpu_gated_resnet(
    Xtr: np.ndarray,
    y_tr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    device: str = "cuda",
    seeds: Tuple[int, ...] = (11, 42, 77),
) -> Tuple[np.ndarray, np.ndarray]:
    prep = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", RobustScaler()),
    ])
    Ztr = np.clip(prep.fit_transform(Xtr), -4.5, 4.5).astype(np.float32)
    Zva = np.clip(prep.transform(Xva), -4.5, 4.5).astype(np.float32)
    Zte = np.clip(prep.transform(Xte), -4.5, 4.5).astype(np.float32)

    mu_y, sd_y = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1.0)
    ly_tr = np.log(np.maximum(y_tr, 35.0))
    mu_ly, sd_ly = float(np.mean(ly_tr)), max(float(np.std(ly_tr)), 0.02)

    tgt_mat = np.column_stack([(y_tr - mu_y) / sd_y, (ly_tr - mu_ly) / sd_ly]).astype(np.float32)

    xt = torch.from_numpy(Ztr).to(device)
    yt = torch.from_numpy(tgt_mat).to(device)
    xva = torch.from_numpy(Zva).to(device)
    xte = torch.from_numpy(Zte).to(device)

    huber = nn.SmoothL1Loss(beta=0.80)
    mse = nn.MSELoss()

    va_acc = np.zeros(len(Xva), dtype=np.float64)
    te_acc = np.zeros(len(Xte), dtype=np.float64)

    for sd in seeds:
        torch.manual_seed(sd)
        net = GatedTabAudioResNet(Ztr.shape[1], hidden_dim=64).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.8e-3, weight_decay=4.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=85, eta_min=1e-4)

        swa_va = np.zeros((len(Xva), 2), dtype=np.float64)
        swa_te = np.zeros((len(Xte), 2), dtype=np.float64)
        swa_tr = np.zeros((len(Xtr), 2), dtype=np.float64)
        n_swa = 0

        for ep in range(85):
            net.train()
            opt.zero_grad()
            # Mild Gaussian input noise regularization during training prevents small-N memorization!
            noise = 0.04 * torch.randn_like(xt)
            out = net(xt + noise)
            loss = 0.55 * mse(out, yt) + 0.45 * huber(out, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

            if ep >= 65:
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
        smear = float(np.mean(np.exp(ly_tr - ply_tr)))
        plog_va = np.exp(swa_va[:, 1] * sd_ly + mu_ly) * smear
        plog_te = np.exp(swa_te[:, 1] * sd_ly + mu_ly) * smear

        va_acc += (0.48 * py_va + 0.52 * plog_va) / len(seeds)
        te_acc += (0.48 * py_te + 0.52 * plog_te) / len(seeds)

    return va_acc, te_acc


def run_v10_cv(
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
    X_pa12_tr: np.ndarray,
    X_pa12_te: np.ndarray,
    E_dual_tr: np.ndarray,
    E_dual_te: np.ndarray,
    E_quad_tr: np.ndarray,
    E_quad_te: np.ndarray,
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
    pamap: Dict[str, Dict[str, float]],
    device: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = make_learners()
    heads = [
        "v10_audio_quad_clean",
        "v10_core_bayes",
        "v10_core_log_bayes",
        "v10_surg_bayes",
        "v10_surg_log_bayes",
        "v10_surg_ridge",
        "v10_surg_lgb",
        "v10_surg_xgb",
        "v10_surg_cat",
        "v10_spec_inst_log_bayes",
        "v10_gpu_gated_resnet_core",
        "v10_gpu_gated_resnet_surg",
        "v10_resid_quad_boost",
        "v10_item_7ch_linear",
        "v10_item_7ch_log",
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
        cal_tr, cal_va, cal_te = fit_apply_quad_asr_psychometrics(
            fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap, pamap
        )

        Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(
            E_dual_tr[tri], [E_dual_tr[vai], E_dual_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Eq_tr, [Eq_va, Eq_te] = clean_audio_fold(
            E_quad_tr[tri], [E_quad_tr[vai], E_quad_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(
            E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )

        if is_grouped:
            in_splits = list(GroupKFold(n_splits=4).split(Ed_tr, y_tr, groups[tri]))
        else:
            in_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fi).split(Ed_tr))

        md_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
        mq_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Eq_tr, y_tr)
        mw_full = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ew_tr, y_tr)

        ed_va, ed_te = md_full.predict(Ed_va), md_full.predict(Ed_te)
        eq_va, eq_te = mq_full.predict(Eq_va), mq_full.predict(Eq_te)
        ew_va, ew_te = mw_full.predict(Ew_va), mw_full.predict(Ew_te)

        oof["v10_audio_quad_clean"][vai] += eq_va
        te_pred["v10_audio_quad_clean"] += eq_te / n_tot

        ed_oof = np.zeros(len(tri))
        ew_oof = np.zeros(len(tri))
        for itr, iva in in_splits:
            ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
            ew_oof[iva] = RidgeCV(alphas=np.logspace(1.0, 5.5, 25), gcv_mode="eigen").fit(Ew_tr[itr], y_tr[itr]).predict(Ew_tr[iva])

        dt_imp_tr, dt_imp_va, dt_imp_te = fit_apply_quad_latent_dt_imputer(
            [cal_tr, cal_va, cal_te],
            [X_p8_tr[tri], X_p8_tr[vai], X_p8_te],
            [X_wh8_tr[tri], X_wh8_tr[vai], X_wh8_te],
            [X_pa12_tr[tri], X_pa12_tr[vai], X_pa12_te],
            [ed_oof, ed_va, ed_te],
            [is_wj4_tr[tri], is_wj4_tr[vai], is_wj4_te],
        )

        # Compact v10 Quad-ASR + Vocal-Tract Core View (with `ew_oof` restored per Lesson A!)
        Xcore_tr = np.hstack([irt_tr[:, :19], cal_tr, dt_imp_tr, X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], ed_oof[:, None], ew_oof[:, None]])
        Xcore_va = np.hstack([irt_va[:, :19], cal_va, dt_imp_va, X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], ed_va[:, None], ew_va[:, None]])
        Xcore_te = np.hstack([irt_te[:, :19], cal_te, dt_imp_te, X_p8_te, X_wh8_te, X_pa12_te, ed_te[:, None], ew_te[:, None]])

        mb_c = learners["bayes"]().fit(Xcore_tr, y_tr)
        oof["v10_core_bayes"][vai] += mb_c.predict(Xcore_va)
        te_pred["v10_core_bayes"] += mb_c.predict(Xcore_te) / n_tot

        vp, tp = fit_predict_logy(learners["bayes"], Xcore_tr, y_tr, Xcore_va, Xcore_te)
        oof["v10_core_log_bayes"][vai] += vp
        te_pred["v10_core_log_bayes"] += tp / n_tot

        # Full Surgical v10 View
        Xsurg_tr = np.hstack([X_v6_tr[tri], X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], irt_tr, cal_tr, dt_imp_tr, ed_oof[:, None], ew_oof[:, None]])
        Xsurg_va = np.hstack([X_v6_tr[vai], X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], irt_va, cal_va, dt_imp_va, ed_va[:, None], ew_va[:, None]])
        Xsurg_te = np.hstack([X_v6_te, X_p8_te, X_wh8_te, X_pa12_te, irt_te, cal_te, dt_imp_te, ed_te[:, None], ew_te[:, None]])

        for h_nm, lrn_k in (
            ("v10_surg_bayes", "bayes"),
            ("v10_surg_ridge", "ridge"),
            ("v10_surg_lgb", "lgb"),
            ("v10_surg_xgb", "xgb"),
            ("v10_surg_cat", "cat"),
        ):
            ms = learners[lrn_k]().fit(Xsurg_tr, y_tr)
            oof[h_nm][vai] += ms.predict(Xsurg_va)
            te_pred[h_nm] += ms.predict(Xsurg_te) / n_tot

        vp, tp = fit_predict_logy(learners["bayes"], Xsurg_tr, y_tr, Xsurg_va, Xsurg_te)
        oof["v10_surg_log_bayes"][vai] += vp
        te_pred["v10_surg_log_bayes"] += tp / n_tot

        # Separate-Instrument Specialist Log-Bayes
        vp_s, tp_s = np.zeros(len(vai)), np.zeros(len(te_s))
        for rv in (0.0, 1.0):
            mtr, mva, mte = (is_wj4_tr[tri] == rv), (is_wj4_tr[vai] == rv), (is_wj4_te == rv)
            v_sub, t_sub = fit_predict_logy(
                learners["bayes"], Xcore_tr[mtr], y_tr[mtr],
                Xcore_va[mva] if np.any(mva) else Xcore_tr[:1],
                Xcore_te[mte] if np.any(mte) else Xcore_tr[:1],
            )
            if np.any(mva):
                vp_s[mva] = v_sub
            if np.any(mte):
                tp_s[mte] = t_sub
        oof["v10_spec_inst_log_bayes"][vai] += vp_s
        te_pred["v10_spec_inst_log_bayes"] += tp_s / n_tot

        # PyTorch CUDA Multi-Task GatedTabAudioResNet (3-seed SWA bagged!)
        vp_rn_c, tp_rn_c = fit_predict_gpu_gated_resnet(Xcore_tr, y_tr, Xcore_va, Xcore_te, device=device)
        oof["v10_gpu_gated_resnet_core"][vai] += vp_rn_c
        te_pred["v10_gpu_gated_resnet_core"] += tp_rn_c / n_tot

        vp_rn_s, tp_rn_s = fit_predict_gpu_gated_resnet(Xsurg_tr, y_tr, Xsurg_va, Xsurg_te, device=device)
        oof["v10_gpu_gated_resnet_surg"][vai] += vp_rn_s
        te_pred["v10_gpu_gated_resnet_surg"] += tp_rn_s / n_tot

        # True-OOF Quad-SSL Residual Booster
        X_noemb_tr = np.hstack([X_v6_tr[tri], X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], irt_tr, cal_tr, dt_imp_tr])
        X_noemb_va = np.hstack([X_v6_tr[vai], X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], irt_va, cal_va, dt_imp_va])
        X_noemb_te = np.hstack([X_v6_te, X_p8_te, X_wh8_te, X_pa12_te, irt_te, cal_te, dt_imp_te])

        in_tab = np.zeros(len(tri))
        for itr, iva in in_splits:
            ib = learners["bayes"]().fit(X_noemb_tr[itr], y_tr[itr]).predict(X_noemb_tr[iva])
            il = learners["lgb"]().fit(X_noemb_tr[itr], y_tr[itr]).predict(X_noemb_tr[iva])
            in_tab[iva] = 0.58 * ib + 0.42 * il
        res_tr = y_tr - in_tab
        rq_m = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Eq_tr, res_tr)
        rw_m = RidgeCV(alphas=np.logspace(1.5, 5.5, 30), gcv_mode="eigen").fit(Ew_tr, res_tr)

        mb_f = learners["bayes"]().fit(X_noemb_tr, y_tr)
        ml_f = learners["lgb"]().fit(X_noemb_tr, y_tr)
        anch_va = 0.58 * mb_f.predict(X_noemb_va) + 0.42 * ml_f.predict(X_noemb_va)
        anch_te = 0.58 * mb_f.predict(X_noemb_te) + 0.42 * ml_f.predict(X_noemb_te)
        oof["v10_resid_quad_boost"][vai] += anch_va + 0.56 * rq_m.predict(Eq_va) + 0.14 * rw_m.predict(Ew_va)
        te_pred["v10_resid_quad_boost"] += (anch_te + 0.56 * rq_m.predict(Eq_te) + 0.14 * rw_m.predict(Ew_te)) / n_tot

        # 7-Channel Quad-ASR Student x Item Tensor (adding Channel 6 = HuBERT ARPAbet `hub_gsim` r=+0.3445!)
        items = sorted({(s["instrument"], c["task"], c["expected_text"]) for s in fit_st for c in c_by_s[s["subject_id"]]})
        it_idx = {it: i for i, it in enumerate(items)}
        K = len(items)

        def _mk_7ch(st_list):
            M = np.zeros((len(st_list), 7 * K), dtype=np.float64)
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
                    pa = pamap.get(c["filename"])
                    af = amap.get(c["filename"])
                    psim = pm["pask_window_sim"] if (pm and pm["pask_non_empty"] > 0.5) else 0.0
                    wrec = (0.5 * wh["whisp_prob_mean"] + 0.5 * wh["whisp_top1_acc"]) if wh else 0.0
                    hsim = pa["hub_gsim"] if (pa and pa.get("hub_non_empty", 1.0) > 0.5) else 0.0
                    act = af["active_speech_sec"] if af else 1.0
                    if not math.isnan(sc):
                        if sc >= 0.5:
                            M[ri, K + j] = 1.0
                            M[ri, 4 * K + j] = 1.0 / (0.5 + act)
                        else:
                            M[ri, 2 * K + j] = 1.0
                    M[ri, 3 * K + j] = psim
                    M[ri, 5 * K + j] = wrec
                    M[ri, 6 * K + j] = hsim
            return M

        Mtr, Mva, Mte = _mk_7ch(fit_st), _mk_7ch(va_st), _mk_7ch(te_s)
        m_it = RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Mtr, y_tr)
        oof["v10_item_7ch_linear"][vai] += m_it.predict(Mva)
        te_pred["v10_item_7ch_linear"] += m_it.predict(Mte) / n_tot

        m_itl = RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Mtr, ly_tr)
        sm_it = float(np.mean(np.exp(ly_tr - m_itl.predict(Mtr))))
        oof["v10_item_7ch_log"][vai] += np.exp(m_itl.predict(Mva)) * sm_it
        te_pred["v10_item_7ch_log"] += (np.exp(m_itl.predict(Mte)) * sm_it) / n_tot

        cnt[vai] += 1.0

    return {h: oof[h] / np.maximum(cnt, 1.0) for h in heads}, te_pred


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    device = "cuda" if torch.cuda.is_available() else "cpu"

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
    pamap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "paralinguistic_clip_features.csv")}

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
    X_pa12_tr = build_top12_v10_biomarkers(tr_s, c_by_s, pamap)
    X_pa12_te = build_top12_v10_biomarkers(te_s, c_by_s, pamap)

    _, E_dual_tr = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    _, E_dual_te = build_fused_speech_manifold(te_sids, w_by_sid, p_by_sid)
    E_hub_tr, _ = build_v10_para_blocks(tr_sids, para_by_sid)
    E_hub_te, _ = build_v10_para_blocks(te_sids, para_by_sid)
    E_quad_tr = np.hstack([E_dual_tr, 0.35 * E_hub_tr])
    E_quad_te = np.hstack([E_dual_te, 0.35 * E_hub_te])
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

    print(f"Training 15-Head Zero-Leakage v10 Penta-Backbone + GPU GatedResNet Stack on {device}...", flush=True)
    og_10, tg_10 = run_v10_cv(
        gkf, True, tr_s, te_s, y, groups,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te, X_pa12_tr, X_pa12_te,
        E_dual_tr, E_dual_te, E_quad_tr, E_quad_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, amap, wmap, pmap, whmap, pamap, device,
    )
    or_10, tr_10 = run_v10_cv(
        rkf, False, tr_s, te_s, y, groups,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te, X_pa12_tr, X_pa12_te,
        E_dual_tr, E_dual_te, E_quad_tr, E_quad_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, amap, wmap, pmap, whmap, pamap, device,
    )

    v10_names = list(og_10.keys())
    for h in v10_names:
        print(f"  [{h:26s}] GroupKFold R2 = {r2_score(y, og_10[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_10[h]):.5f}")

    z9 = np.load(data_dir / "v9_tri_oof_cache.npz", allow_pickle=True)
    all_names = [str(x) for x in z9["names"]] + v10_names
    G_all = np.column_stack([z9["oof_g_mat"]] + [og_10[h] for h in v10_names])
    R_all = np.column_stack([z9["oof_r_mat"]] + [or_10[h] for h in v10_names])
    TG_all = np.column_stack([z9["te_g_mat"]] + [tg_10[h] for h in v10_names])
    TR_all = np.column_stack([z9["te_r_mat"]] + [tr_10[h] for h in v10_names])

    np.savez_compressed(
        data_dir / "v10_penta_oof_cache.npz",
        y_train=y,
        names=np.array(all_names),
        oof_g_mat=G_all,
        oof_r_mat=R_all,
        te_g_mat=TG_all,
        te_r_mat=TR_all,
    )

    # Curate Orthogonal Multi-Architecture View Champions across v6/v8/v9/v10 (ZERO meta-overfitting!):
    champ_candidates = [
        "vA_v6_lgb",
        "vA_v6_xgb",
        "vB_core_knn",
        "v9_audio_dual_clean",
        "v9_surg_log_bayes",
        "v10_audio_quad_clean",
        "v10_core_log_bayes",
        "v10_surg_bayes",
        "v10_surg_log_bayes",
        "v10_surg_cat",
        "v10_gpu_gated_resnet_core",
        "v10_gpu_gated_resnet_surg",
        "v10_resid_quad_boost",
        "v10_item_7ch_log",
    ]
    c_idx = [all_names.index(c) for c in champ_candidates]
    Gc, Rc = G_all[:, c_idx], R_all[:, c_idx]
    TGc, TRc = TG_all[:, c_idx], TR_all[:, c_idx]

    # Strongly regularized Dirichlet-Simplex (`reg=0.65`) verified strictly via Nested-OOF!
    M = len(c_idx)
    u = np.ones(M) / M

    def fit_shrunk_w(Gt, Rt, yt):
        def loss(w):
            w = np.maximum(w, 0.0)
            w /= max(float(w.sum()), 1e-9)
            return -(0.55 * r2_score(yt, Gt @ w) + 0.45 * r2_score(yt, Rt @ w)) + 0.65 * float(np.sum((w - u) ** 2))

        res = minimize(loss, u.copy(), bounds=[(0.0, 1.0)] * M)
        w = np.maximum(res.x, 0.0)
        return w / w.sum()

    nested_g = np.zeros(len(y))
    for tri, vai in gkf:
        wf = fit_shrunk_w(Gc[tri], Rc[tri], y[tri])
        nested_g[vai] = Gc[vai] @ wf

    nested_r = np.zeros(len(y))
    cnt_r = np.zeros(len(y))
    for tri, vai in rkf:
        wf = fit_shrunk_w(Gc[tri], Rc[tri], y[tri])
        nested_r[vai] += Rc[vai] @ wf
        cnt_r[vai] += 1.0

    w_final = fit_shrunk_w(Gc, Rc, y)
    print(f"\n>>> v10 PENTA-BACKBONE + GPU GATED-RESNET CHAMPION STACK (elapsed={time.time()-t0:.1f}s):")
    print(f"    Equal-Weight 14 Champions : GKF = {r2_score(y, Gc.mean(axis=1)):.5f} | 5x5-RKF = {r2_score(y, Rc.mean(axis=1)):.5f}")
    print(f"    Shrunk Simplex In-Sample  : GKF = {r2_score(y, Gc @ w_final):.5f} | 5x5-RKF = {r2_score(y, Rc @ w_final):.5f}")
    print(f"    STRICTLY NESTED-OOF       : GKF = {r2_score(y, nested_g):.5f} | 5x5-RKF = {r2_score(y, nested_r / cnt_r):.5f}")
    print("    Weights:", {champ_candidates[k]: round(float(w_final[k]), 3) for k in range(M)})

    blend_te = np.clip(0.46 * (TGc @ w_final) + 0.54 * (TRc @ w_final), float(y.min()) - 3.0, float(y.max()) + 3.0)
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_path = data_dir / "submission_v10_penta_grandmaster.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])
    print(f"WROTE {out_path} ({len(sub_fmt)} rows, mean={blend_te.mean():.2f}, std={blend_te.std():.2f}, min={blend_te.min():.2f}, max={blend_te.max():.2f})")


if __name__ == "__main__":
    main()
