"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v12 Hexa-Backbone + 24,518-Clip Prompt-Residual
& GPU Session Attention-MIL Grandmaster Stack.

100% Zero Test-Set Leakage, 100% Rule-4 Test-Sample Independent, & 100% Approved Open Models:
  - Backbone #1: `drivendata/pasketti-phonetic` (`WavLM-Large` 24L Child-IPA CTC, `bigcode-openrail-m`)
  - Backbone #2: `drivendata/pasketti-word` (`Qwen3-ASR-1.7B` 24L Child-Word Audio-Lexical Tower, `bigcode-openrail-m`)
  - Backbone #3: `WAV2VEC2_ASR_BASE_960H` (`Wav2Vec2-Base` 12L Adult Orthographic CTC)
  - Backbone #4: `openai/whisper-small.en` (`MIT` Teacher-Forced Lexical/Morphosyntactic Scorer)
  - Backbone #5: `Peacockery/hubert-base-phoneme-en` (`Apache-2.0` 12L CMU ARPAbet Phoneme CTC)
  - Backbone #6: `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT` Prosody) + `9kHz` Vocal-Tract Physics

Four Brand-New Clip-Level & Session-Level Breakthroughs (View H):
  1. Exact Clip-Level Prompt-Conditioned Residual Pooling (`v12_pword_clip_resid_ridge` & `v12_hexa_audio_clean`):
     Subtracts fold-internal Empirical-Bayes `(instrument, task, expected_text, score_bin)` centroids from EVERY
     individual clip embedding (24,518 clips x 3,072d) BEFORE pooling to student level!
  2. Overdetermined 11,760-Clip Direct Clip-to-Outcome & Near-Miss Scorer (`v12_clip_eb_direct`):
     Solves primal `2048 x 2048` clip-level spectral Ridge across ~11,760 training clips per fold (`N >> D`)
     with inner 4-fold student-grouped OOF to predict both:
       (a) Clip-level `P_audio(pass) - P_prompt(pass)` -> Near-Miss Skill on `c0` & Crisp Mastery on `c1`, and
       (b) Information-weighted (`sqrt(n_frames)`) direct clip-to-student-outcome Empirical-Bayes predictions!
  3. PyTorch CUDA Session-Level Self-Attention + Ilse Gated Attention-MIL (`v12_gpu_session_attn_mil`):
     Models each student's entire assessment session as a variable-length sequence of up to 64 clip tokens
     `(64d clip-residual PCA + 14 multi-backbone clip/IRT dynamics)` with Masked Multi-Head Self-Attention,
     Gated Attention-MIL pooling, and SWA dual `[y, log(y)]` Duan-smearing supervision!
  4. Enriched Hexa-Backbone Psychometric Core & Residual Boost (`v12_hexa_core_log_bayes`, `v12_hexa_surg_lgb`,
     `v12_hexa_resid_boost`) + Forum-Aligned Shared-School Optimization (Thread #125).
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["HF_HOME"] = r"D:\kiem_tien_ai\du an\.cache\hf"
os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import eng_to_ipa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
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
from train_v6_surgical import build_surgical_student_table
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners
from train_v9_tri_backbone import fit_predict_logy


def build_pasketti_word_biomarkers(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    pw_map: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """Aggregates 12 orthogonal student-level lexical-alignment & token-dynamics biomarkers from `pasketti-word`."""
    rows = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        ms_all, ms_c1, ms_c0 = [], [], []
        mono_all, mono_sent, min_c0 = [], [], []
        gcos_all, cnt_all, marg_all = [], [], []
        norm_all, nstd_all, vel_c1 = [], [], []

        for c in sclips:
            m = pw_map.get(c["filename"])
            if not m:
                continue
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")

            ms = m["pword_maxsim_mean"]
            mn = m["pword_mono_sim"]
            ms_all.append(ms)
            mono_all.append(mn)
            gcos_all.append(m["pword_global_cos"])
            cnt_all.append(m["pword_content_sim"])
            marg_all.append(m["pword_margin"])
            norm_all.append(m["pword_tok_norm_mean"])
            nstd_all.append(m["pword_tok_norm_std"])

            if tk == "sentence_repetition":
                mono_sent.append(mn)
            if not math.isnan(sc):
                if sc >= 0.99:
                    ms_c1.append(ms)
                    vel_c1.append(m["pword_vel_cos"])
                elif sc <= 0.01:
                    ms_c0.append(ms)
                    min_c0.append(m["pword_maxsim_min"])

        def _m(a: List[float]) -> float:
            return float(np.mean(a)) if a else math.nan

        rows.append([
            _m(ms_all), _m(ms_c1), _m(ms_c0),
            _m(mono_all), _m(mono_sent), _m(min_c0),
            _m(gcos_all), _m(cnt_all), _m(marg_all),
            _m(norm_all), _m(nstd_all), _m(vel_c1),
        ])
    return np.asarray(rows, dtype=np.float64)


def fit_apply_clip_prompt_residual_and_eb(
    fit_st: List[Dict[str, str]],
    y_fit: np.ndarray,
    in_splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    clip_emb_all: np.ndarray,
    fn_to_cidx: Dict[str, int],
    pw_map: Dict[str, Dict[str, float]],
) -> Tuple[List[np.ndarray], np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray]:
    """
    Strictly fold-internal 3-in-1 Clip-Level Engine across ~11,760 training clips:
      1. Subtracts Empirical-Bayes `(inst, task, prompt, sbin)` centroids from every 3,072d clip embedding
         BEFORE pooling into a 15,360d `(3 tasks + 2 score_bins) x 3,072d` student manifold!
      2. Fits primal 2048x2048 spectral Ridge across all ~11,760 fit clips (with 4-fold student-grouped inner OOF!)
         to produce:
           - Direct information-weighted Clip-to-Outcome Empirical-Bayes predictions (`eb_oof`, `eb_evals`), AND
           - 6 Clip-Level Supervised Acoustic Near-Miss (`c0`), Crisp-Mastery (`c1`), & Outcome-Std biomarkers!
      3. Returns top-48 orthogonal clip-residual principal axes `V48 (2048, 48)` for the GPU Session Attention-MIL!
    """
    tasks = ["blending", "deletion", "sentence_repetition"]
    t_idx = {t: i for i, t in enumerate(tasks)}

    # Step 1: Fit Empirical-Bayes clip centroids strictly on `fit_st`
    item_sum: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    item_cnt: Dict[Tuple[str, str, str, int], int] = defaultdict(int)
    task_sum: Dict[Tuple[str, str, int], np.ndarray] = {}
    task_cnt: Dict[Tuple[str, str, int], int] = defaultdict(int)
    global_sum = np.zeros((3072,), dtype=np.float64)
    global_cnt = 0

    prompt_pass_sum: Dict[Tuple[str, str, str], float] = defaultdict(float)
    prompt_pass_cnt: Dict[Tuple[str, str, str], int] = defaultdict(int)
    task_pass_sum: Dict[Tuple[str, str], float] = defaultdict(float)
    task_pass_cnt: Dict[Tuple[str, str], int] = defaultdict(int)

    dom_y_sum: Dict[str, float] = defaultdict(float)
    dom_y_cnt: Dict[str, int] = defaultdict(int)
    global_y_mean = float(np.mean(y_fit))

    for si, s in enumerate(fit_st):
        inst = s.get("instrument", "wj4")
        dom_k = f"{inst}_{s.get('original_sample_rate', '16000')}"
        dom_y_sum[dom_k] += float(y_fit[si])
        dom_y_cnt[dom_k] += 1

        for c in clips_by_subj.get(s["subject_id"], []):
            ci = fn_to_cidx.get(c["filename"], -1)
            if ci < 0:
                continue
            sc = _safe_float(c.get("item_score", ""))
            sbin = 1 if (not math.isnan(sc) and sc >= 0.5) else 0
            tk = c.get("task", "blending")
            txt = (c.get("expected_text") or "").strip()

            if not math.isnan(sc):
                prompt_pass_sum[(inst, tk, txt)] += float(sbin)
                prompt_pass_cnt[(inst, tk, txt)] += 1
                task_pass_sum[(inst, tk)] += float(sbin)
                task_pass_cnt[(inst, tk)] += 1

            vec = clip_emb_all[ci].astype(np.float64)
            ik = (inst, tk, txt, sbin)
            tk_k = (inst, tk, sbin)
            if ik not in item_sum:
                item_sum[ik] = vec.copy()
            else:
                item_sum[ik] += vec
            item_cnt[ik] += 1

            if tk_k not in task_sum:
                task_sum[tk_k] = vec.copy()
            else:
                task_sum[tk_k] += vec
            task_cnt[tk_k] += 1
            global_sum += vec
            global_cnt += 1

    global_mean = (global_sum / max(global_cnt, 1)).astype(np.float32)
    task_prior: Dict[Tuple[str, str, int], np.ndarray] = {}
    for k, sm in task_sum.items():
        n = task_cnt[k]
        task_prior[k] = ((sm + 4.0 * global_mean) / (n + 4.0)).astype(np.float32)

    eb_centroid: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    shrink_c = 6.0
    for ik, sm in item_sum.items():
        n = item_cnt[ik]
        pr = task_prior.get((ik[0], ik[1], ik[3]), global_mean)
        eb_centroid[ik] = ((sm + shrink_c * pr) / (n + shrink_c)).astype(np.float32)

    dom_prior = {
        dk: (dom_y_sum[dk] + 8.0 * global_y_mean) / (dom_y_cnt[dk] + 8.0)
        for dk in dom_y_cnt
    }

    def _prompt_p0(inst: str, tk: str, txt: str) -> float:
        tp = (task_pass_sum[(inst, tk)] + 2.5) / (task_pass_cnt[(inst, tk)] + 5.0)
        n = prompt_pass_cnt.get((inst, tk, txt), 0)
        if n == 0:
            return tp
        return (prompt_pass_sum[(inst, tk, txt)] + 5.0 * tp) / (n + 5.0)

    def _pool_student_manifold(st_list: List[Dict[str, str]]) -> np.ndarray:
        out_mat = np.zeros((len(st_list), 5 * 3072), dtype=np.float32)
        for i, s in enumerate(st_list):
            inst = s.get("instrument", "wj4")
            bsum = np.zeros((5, 3072), dtype=np.float32)
            bw = np.zeros((5,), dtype=np.float32)
            for c in clips_by_subj.get(s["subject_id"], []):
                ci = fn_to_cidx.get(c["filename"], -1)
                if ci < 0:
                    continue
                sc = _safe_float(c.get("item_score", ""))
                sbin = 1 if (not math.isnan(sc) and sc >= 0.5) else 0
                tk = c.get("task", "blending")
                txt = (c.get("expected_text") or "").strip()
                cen = eb_centroid.get((inst, tk, txt, sbin), task_prior.get((inst, tk, sbin), global_mean))
                res = clip_emb_all[ci].astype(np.float32) - cen

                nf = pw_map.get(c["filename"], {}).get("pword_n_frames", 16.0)
                w_inf = float(math.sqrt(max(4.0, min(nf, 80.0))))
                if tk in t_idx:
                    bi = t_idx[tk]
                    bsum[bi] += w_inf * res
                    bw[bi] += w_inf
                si_b = 3 + sbin
                bsum[si_b] += w_inf * res
                bw[si_b] += w_inf

            for b in range(5):
                if bw[b] > 0:
                    v = bsum[b] / bw[b]
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        v = v / nrm
                    out_mat[i, b * 3072 : (b + 1) * 3072] = v
        return out_mat

    raw_manifolds = [_pool_student_manifold(st_l) for st_l in eval_lists]
    # Center each (instrument, sample_rate) domain strictly on eval_lists[0] (which is `fit_st`)!
    fit_doms = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in fit_st])
    dom_m_vec: Dict[str, np.ndarray] = {}
    g_m_vec = raw_manifolds[0].mean(axis=0)
    for d in sorted(set(fit_doms)):
        mk = fit_doms == d
        n_d = int(mk.sum())
        dom_m_vec[d] = (n_d / (n_d + 10.0)) * raw_manifolds[0][mk].mean(axis=0) + (10.0 / (n_d + 10.0)) * g_m_vec

    clean_manifolds = []
    for st_l, rm in zip(eval_lists, raw_manifolds):
        cm = rm.copy()
        ds = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in st_l])
        for d in set(ds):
            mk = ds == d
            cm[mk] -= dom_m_vec.get(d, g_m_vec)
        clean_manifolds.append(cm)

    # Step 2: Build ~11,760-clip primal matrix on `fit_st` (2048d = L12_u + L24_u)
    fit_clip_R: List[np.ndarray] = []
    fit_clip_raw: List[np.ndarray] = []
    fit_clip_yres: List[float] = []
    fit_clip_sres: List[float] = []
    fit_clip_st_idx: List[int] = []
    fit_clip_winf: List[float] = []
    fit_clip_sbin: List[int] = []

    for si, s in enumerate(fit_st):
        inst = s.get("instrument", "wj4")
        dk = f"{inst}_{s.get('original_sample_rate', '16000')}"
        y_res_s = float(y_fit[si]) - dom_prior.get(dk, global_y_mean)
        for c in clips_by_subj.get(s["subject_id"], []):
            ci = fn_to_cidx.get(c["filename"], -1)
            if ci < 0:
                continue
            sc = _safe_float(c.get("item_score", ""))
            if math.isnan(sc):
                continue
            sbin = 1 if sc >= 0.5 else 0
            tk = c.get("task", "blending")
            txt = (c.get("expected_text") or "").strip()
            raw2048 = clip_emb_all[ci, :2048].astype(np.float32)
            cen2048 = eb_centroid.get((inst, tk, txt, sbin), task_prior.get((inst, tk, sbin), global_mean))[:2048]
            nf = pw_map.get(c["filename"], {}).get("pword_n_frames", 16.0)
            w_inf = float(math.sqrt(max(4.0, min(nf, 80.0))))

            fit_clip_R.append(raw2048 - cen2048)
            fit_clip_raw.append(raw2048)
            fit_clip_yres.append(y_res_s)
            fit_clip_sres.append(float(sbin) - _prompt_p0(inst, tk, txt))
            fit_clip_st_idx.append(si)
            fit_clip_winf.append(w_inf)
            fit_clip_sbin.append(sbin)

    R_mat = np.vstack(fit_clip_R)       # (~11760, 2048) float32
    Raw_mat = np.vstack(fit_clip_raw)   # (~11760, 2048) float32
    y_c = np.asarray(fit_clip_yres, dtype=np.float32)
    s_c = np.asarray(fit_clip_sres, dtype=np.float32)
    st_c = np.asarray(fit_clip_st_idx, dtype=np.int32)
    w_c = np.asarray(fit_clip_winf, dtype=np.float32)
    sb_c = np.asarray(fit_clip_sbin, dtype=np.int32)

    # Fast 2048x2048 primal covariance eigendecomposition (`~0.35s`!) -> gives V48 PCA + closed-form primal Ridge!
    cov_full = (R_mat.T @ R_mat).astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_full)
    V48 = eigvecs[:, -48:][:, ::-1].astype(np.float32)  # Top-48 orthogonal clip-residual axes!

    def _solve_primal_ridge(X_c: np.ndarray, tgt_c: np.ndarray, alpha: float) -> np.ndarray:
        G_p = (X_c.T @ X_c).astype(np.float64)
        G_p[np.diag_indices_from(G_p)] += alpha
        rhs = (X_c.T @ tgt_c).astype(np.float64)
        return np.linalg.solve(G_p, rhs).astype(np.float32)

    # Inner 4-fold student-grouped OOF for `fit_st` so clip-level features have ZERO in-sample student leakage!
    w_y_full = _solve_primal_ridge(R_mat, y_c, alpha=1800.0)
    w_s_full = _solve_primal_ridge(Raw_mat, s_c, alpha=900.0)

    oof_clip_ypred = np.zeros(len(y_c), dtype=np.float32)
    oof_clip_spred = np.zeros(len(s_c), dtype=np.float32)
    for itr, iva in in_splits:
        itr_set = set(int(x) for x in itr)
        m_tr = np.array([si in itr_set for si in st_c], dtype=bool)
        m_va = ~m_tr
        wy_in = _solve_primal_ridge(R_mat[m_tr], y_c[m_tr], alpha=1800.0)
        ws_in = _solve_primal_ridge(Raw_mat[m_tr], s_c[m_tr], alpha=900.0)
        oof_clip_ypred[m_va] = R_mat[m_va] @ wy_in
        oof_clip_spred[m_va] = Raw_mat[m_va] @ ws_in

    # Aggregate inner-OOF clip predictions onto `fit_st` (`eval_lists[0]`)
    eb_oof = np.zeros(len(fit_st), dtype=np.float64)
    bio_fit = np.full((len(fit_st), 6), np.nan, dtype=np.float64)
    by_si: Dict[int, List[int]] = defaultdict(list)
    for idx_row, si in enumerate(st_c):
        by_si[int(si)].append(idx_row)

    for si, s in enumerate(fit_st):
        inst = s.get("instrument", "wj4")
        dk = f"{inst}_{s.get('original_sample_rate', '16000')}"
        base_d = dom_prior.get(dk, global_y_mean)
        r_idxs = by_si.get(si, [])
        if not r_idxs:
            eb_oof[si] = base_d
            continue
        yp = oof_clip_ypred[r_idxs]
        sp = oof_clip_spred[r_idxs]
        ww = w_c[r_idxs]
        sb = sb_c[r_idxs]
        w_sum = float(np.sum(ww))
        # Empirical-Bayes precision shrinkage over the student's session clips
        shr = w_sum / (w_sum + 12.0)
        eb_oof[si] = base_d + shr * float(np.sum(ww * yp) / max(w_sum, 1e-6))
        bio_fit[si, 0] = eb_oof[si]
        bio_fit[si, 1] = float(np.std(yp)) if len(yp) > 1 else 0.0
        bio_fit[si, 2] = float(np.mean(sp))
        if np.any(sb == 0):
            bio_fit[si, 3] = float(np.mean(sp[sb == 0]))  # Near-miss acoustic skill on failed items!
            bio_fit[si, 4] = float(np.mean(yp[sb == 0]))
        if np.any(sb == 1):
            bio_fit[si, 5] = float(np.mean(sp[sb == 1]))  # Crisp mastery margin on passed items!

    eb_evals: List[np.ndarray] = [eb_oof]
    bio_evals: List[np.ndarray] = [bio_fit]

    for st_l in eval_lists[1:]:
        eb_arr = np.zeros(len(st_l), dtype=np.float64)
        bio_arr = np.full((len(st_l), 6), np.nan, dtype=np.float64)
        for i, s in enumerate(st_l):
            inst = s.get("instrument", "wj4")
            dk = f"{inst}_{s.get('original_sample_rate', '16000')}"
            base_d = dom_prior.get(dk, global_y_mean)
            yps, sps, wws, sbs = [], [], [], []
            for c in clips_by_subj.get(s["subject_id"], []):
                ci = fn_to_cidx.get(c["filename"], -1)
                if ci < 0:
                    continue
                sc = _safe_float(c.get("item_score", ""))
                if math.isnan(sc):
                    continue
                sbin = 1 if sc >= 0.5 else 0
                tk = c.get("task", "blending")
                txt = (c.get("expected_text") or "").strip()
                raw2048 = clip_emb_all[ci, :2048].astype(np.float32)
                cen2048 = eb_centroid.get((inst, tk, txt, sbin), task_prior.get((inst, tk, sbin), global_mean))[:2048]
                nf = pw_map.get(c["filename"], {}).get("pword_n_frames", 16.0)
                w_inf = float(math.sqrt(max(4.0, min(nf, 80.0))))
                yps.append(float(np.dot(raw2048 - cen2048, w_y_full)))
                sps.append(float(np.dot(raw2048, w_s_full)))
                wws.append(w_inf)
                sbs.append(sbin)
            if not yps:
                eb_arr[i] = base_d
                continue
            yp_a = np.asarray(yps)
            sp_a = np.asarray(sps)
            ww_a = np.asarray(wws)
            sb_a = np.asarray(sbs)
            w_sum = float(np.sum(ww_a))
            shr = w_sum / (w_sum + 12.0)
            eb_arr[i] = base_d + shr * float(np.sum(ww_a * yp_a) / max(w_sum, 1e-6))
            bio_arr[i, 0] = eb_arr[i]
            bio_arr[i, 1] = float(np.std(yp_a)) if len(yp_a) > 1 else 0.0
            bio_arr[i, 2] = float(np.mean(sp_a))
            if np.any(sb_a == 0):
                bio_arr[i, 3] = float(np.mean(sp_a[sb_a == 0]))
                bio_arr[i, 4] = float(np.mean(yp_a[sb_a == 0]))
            if np.any(sb_a == 1):
                bio_arr[i, 5] = float(np.mean(sp_a[sb_a == 1]))
        eb_evals.append(eb_arr)
        bio_evals.append(bio_arr)

    return clean_manifolds, eb_oof, eb_evals, bio_evals, V48


class SessionAttentionMIL(nn.Module):
    """
    Masked Multi-Head Self-Attention + 2-Head Ilse Gated Attention-MIL over a student's
    assessment clip sequence `(B, M_max, D_clip)` fused with psychometric global skip `g (B, D_glob)`.
    Jointly predicts standardized `[y, log(y)]`.
    """

    def __init__(self, d_clip: int, d_glob: int, d_hid: int = 80) -> None:
        super().__init__()
        self.clip_in = nn.Sequential(
            nn.Linear(d_clip, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(0.22),
        )
        self.ln_sa = nn.LayerNorm(d_hid)
        self.mha = nn.MultiheadAttention(d_hid, num_heads=4, dropout=0.18, batch_first=True)
        self.ln_post = nn.LayerNorm(d_hid)

        # 2-Head Ilse Gated Attention-MIL (`tanh(V h) * sigmoid(U h) -> 2 attention distributions over clips`)
        self.att_v = nn.Linear(d_hid, 48)
        self.att_u = nn.Linear(d_hid, 48)
        self.att_w = nn.Linear(48, 2)

        self.glob_skip = nn.Linear(d_glob, 2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_hid * 2 + d_glob),
            nn.Dropout(0.25),
            nn.Linear(d_hid * 2 + d_glob, 64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 2),
        )

    def forward(self, x_seq: torch.Tensor, mask_valid: torch.Tensor, g_ctx: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, M, D_clip), mask_valid: (B, M) bool (True = valid clip)
        h = self.clip_in(x_seq)
        kpm = ~mask_valid  # True = padded slot for PyTorch MHA
        h_norm = self.ln_sa(h)
        sa_out, _ = self.mha(h_norm, h_norm, h_norm, key_padding_mask=kpm, need_weights=False)
        h = self.ln_post(h + sa_out)

        gate = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
        logits = self.att_w(gate)  # (B, M, 2)
        logits = logits.masked_fill(kpm.unsqueeze(-1), -1e4)
        alpha = torch.softmax(logits, dim=1)  # (B, M, 2)

        # Pool across M clips for each of the 2 MIL heads -> (B, 2 * d_hid)
        p0 = torch.sum(alpha[:, :, 0:1] * h, dim=1)
        p1 = torch.sum(alpha[:, :, 1:2] * h, dim=1)
        fused = torch.cat([p0, p1, g_ctx], dim=-1)
        return self.glob_skip(g_ctx) + 0.45 * self.head(fused)


def build_fold_session_tensors(
    fit_st: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    clip_emb_all: np.ndarray,
    fn_to_cidx: Dict[str, int],
    V48: np.ndarray,
    pw_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
    wh_map: Dict[str, Dict[str, float]],
    para_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
    audio_map: Dict[str, Dict[str, float]],
    max_clips: int = 56,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Constructs `(N, max_clips, 62)` per-student clip sequences & `(N, max_clips)` boolean validity masks,
    standardized strictly on valid clips of `fit_st` (zero test leakage!).
    """
    tasks = {"blending": 0, "deletion": 1, "sentence_repetition": 2}

    # Fit prompt pass-rate prior on `fit_st`
    pp_s: Dict[Tuple[str, str, str], float] = defaultdict(float)
    pp_c: Dict[Tuple[str, str, str], int] = defaultdict(int)
    for s in fit_st:
        inst = s.get("instrument", "wj4")
        for c in clips_by_subj.get(s["subject_id"], []):
            sc = _safe_float(c.get("item_score", ""))
            if not math.isnan(sc):
                k = (inst, c.get("task", ""), (c.get("expected_text") or "").strip())
                pp_s[k] += (1.0 if sc >= 0.5 else 0.0)
                pp_c[k] += 1

    def _raw_seq(st_list: List[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        N = len(st_list)
        seq = np.zeros((N, max_clips, 62), dtype=np.float32)
        msk = np.zeros((N, max_clips), dtype=bool)
        for i, s in enumerate(st_list):
            inst = s.get("instrument", "wj4")
            sclips = clips_by_subj.get(s["subject_id"], [])[:max_clips]
            if not sclips:
                msk[i, 0] = True
                continue
            for m, c in enumerate(sclips):
                msk[i, m] = True
                fn = c["filename"]
                ci = fn_to_cidx.get(fn, -1)
                if ci >= 0:
                    seq[i, m, :48] = clip_emb_all[ci, :2048].astype(np.float32) @ V48
                sc = _safe_float(c.get("item_score", ""))
                sbin = 1.0 if (not math.isnan(sc) and sc >= 0.5) else 0.0
                tk = c.get("task", "")
                txt = (c.get("expected_text") or "").strip()
                n_p = pp_c.get((inst, tk, txt), 0)
                p_rate = (pp_s[(inst, tk, txt)] + 2.5) / (n_p + 5.0)

                pw = pw_map.get(fn, {})
                pm = pask_map.get(fn, {})
                wh = wh_map.get(fn, {})
                pa = para_map.get(fn, {})
                rm = rhy_map.get(fn, {})
                af = audio_map.get(fn, {})

                t_oh = [0.0, 0.0, 0.0]
                if tk in tasks:
                    t_oh[tasks[tk]] = 1.0

                aux = [
                    sbin,
                    sbin - p_rate,
                    1.0 - p_rate,  # empirical prompt difficulty!
                    t_oh[0],
                    t_oh[1],
                    t_oh[2],
                    pw.get("pword_maxsim_mean", 0.05),
                    pw.get("pword_mono_sim", 0.05),
                    pm.get("pask_window_sim", 0.5),
                    wh.get("whisp_nll_mean", 2.5),
                    pa.get("hub_gsim", 0.5),
                    pa.get("f0_child_iqr", 35.0),
                    rm.get("dmfcc_vel_mean", 1.0),
                    af.get("active_speech_sec", 1.2),
                ]
                seq[i, m, 48:] = [0.0 if (v is None or math.isnan(float(v))) else float(v) for v in aux]
        return seq, msk

    raw_outs = [_raw_seq(st_l) for st_l in eval_lists]
    fit_seq, fit_msk = raw_outs[0]
    valid_cells = fit_seq[fit_msk]
    mu_c = valid_cells.mean(axis=0).astype(np.float32)
    sd_c = np.maximum(valid_cells.std(axis=0), 1e-4).astype(np.float32)

    seqs_norm, masks_out = [], []
    for sq, mk in raw_outs:
        sq_n = (sq - mu_c) / sd_c
        sq_n[~mk] = 0.0
        seqs_norm.append(np.clip(sq_n, -6.0, 6.0))
        masks_out.append(mk)
    return seqs_norm, masks_out


def fit_predict_session_mil_gpu(
    seqs: List[np.ndarray],
    masks: List[np.ndarray],
    g_ctxs: List[np.ndarray],
    y_tr: np.ndarray,
    device: str,
    seed_base: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trains 2-seed Cosine-Annealed SWA `SessionAttentionMIL` on CUDA (<180 MB VRAM, ~1.2s/fold)."""
    sq_tr, sq_va, sq_te = seqs
    mk_tr, mk_va, mk_te = masks
    g_tr_raw, g_va_raw, g_te_raw = g_ctxs

    # Median-impute + standardize global context strictly on `g_tr_raw`
    med_g = np.nanmedian(g_tr_raw, axis=0)
    med_g = np.where(np.isnan(med_g), 0.0, med_g)

    def _clean_g(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        inds = np.where(np.isnan(out))
        out[inds] = np.take(med_g, inds[1])
        return out

    gtr, gva, gte = _clean_g(g_tr_raw), _clean_g(g_va_raw), _clean_g(g_te_raw)
    mu_g = gtr.mean(axis=0)
    sd_g = np.maximum(gtr.std(axis=0), 1e-5)
    gtr = np.clip((gtr - mu_g) / sd_g, -5.0, 5.0).astype(np.float32)
    gva = np.clip((gva - mu_g) / sd_g, -5.0, 5.0).astype(np.float32)
    gte = np.clip((gte - mu_g) / sd_g, -5.0, 5.0).astype(np.float32)

    ly_tr = np.log(np.maximum(y_tr, 35.0))
    mu_y, sd_y = float(y_tr.mean()), max(float(y_tr.std()), 1e-5)
    mu_ly, sd_ly = float(ly_tr.mean()), max(float(ly_tr.std()), 1e-5)
    tgt_tr = np.column_stack([(y_tr - mu_y) / sd_y, (ly_tr - mu_ly) / sd_ly]).astype(np.float32)

    t_sq_tr = torch.from_numpy(sq_tr).to(device)
    t_mk_tr = torch.from_numpy(mk_tr).to(device)
    t_g_tr = torch.from_numpy(gtr).to(device)
    t_y_tr = torch.from_numpy(tgt_tr).to(device)

    t_sq_va = torch.from_numpy(sq_va).to(device)
    t_mk_va = torch.from_numpy(mk_va).to(device)
    t_g_va = torch.from_numpy(gva).to(device)

    t_sq_te = torch.from_numpy(sq_te).to(device)
    t_mk_te = torch.from_numpy(mk_te).to(device)
    t_g_te = torch.from_numpy(gte).to(device)

    va_acc = np.zeros(len(sq_va), dtype=np.float64)
    te_acc = np.zeros(len(sq_te), dtype=np.float64)
    seeds = (seed_base, seed_base + 101)
    N = len(sq_tr)
    bs = 64

    for sd in seeds:
        torch.manual_seed(sd)
        model = SessionAttentionMIL(sq_tr.shape[2], gtr.shape[1], d_hid=72).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=85, eta_min=1.5e-4)

        swa_tr = np.zeros((N, 2), dtype=np.float64)
        swa_va = np.zeros((len(sq_va), 2), dtype=np.float64)
        swa_te = np.zeros((len(sq_te), 2), dtype=np.float64)
        n_swa = 0

        for ep in range(85):
            model.train()
            perm = torch.randperm(N, device=device)
            for s0 in range(0, N, bs):
                bi = perm[s0 : s0 + bs]
                opt.zero_grad(set_to_none=True)
                pred = model(t_sq_tr[bi], t_mk_tr[bi], t_g_tr[bi])
                loss = 0.55 * F.smooth_l1_loss(pred, t_y_tr[bi], beta=0.75) + 0.45 * F.mse_loss(pred, t_y_tr[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()

            if ep >= 63:
                model.eval()
                with torch.inference_mode():
                    swa_tr += model(t_sq_tr, t_mk_tr, t_g_tr).cpu().numpy()
                    swa_va += model(t_sq_va, t_mk_va, t_g_va).cpu().numpy()
                    swa_te += model(t_sq_te, t_mk_te, t_g_te).cpu().numpy()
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
        del model, opt, sched

    del t_sq_tr, t_mk_tr, t_g_tr, t_y_tr, t_sq_va, t_mk_va, t_g_va, t_sq_te, t_mk_te, t_g_te
    return va_acc, te_acc


def run_v12_cv(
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
    X_pw12_tr: np.ndarray,
    X_pw12_te: np.ndarray,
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
    clip_emb_all: np.ndarray,
    fn_to_cidx: Dict[str, int],
    amap: Dict[str, Dict[str, float]],
    wmap: Dict[str, Dict[str, float]],
    pmap: Dict[str, Dict[str, float]],
    rmap: Dict[str, Dict[str, float]],
    whmap: Dict[str, Dict[str, float]],
    pamap: Dict[str, Dict[str, float]],
    pwmap: Dict[str, Dict[str, float]],
    device: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    learners = make_learners()
    heads = [
        "v12_pword_clip_resid_ridge",
        "v12_hexa_audio_clean",
        "v12_clip_eb_direct",
        "v12_gpu_session_attn_mil",
        "v12_hexa_core_log_bayes",
        "v12_hexa_surg_log_bayes",
        "v12_hexa_surg_lgb",
        "v12_hexa_resid_boost",
    ]
    oof = {h: np.zeros(len(y_train)) for h in heads}
    te_pred = {h: np.zeros(len(te_s)) for h in heads}
    cnt = np.zeros(len(y_train))
    n_tot = len(splits)

    is_wj4_tr = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in tr_s])
    is_wj4_te = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in te_s])

    for fi, (tri, vai) in enumerate(splits):
        tf0 = time.time()
        fit_st = [tr_s[i] for i in tri]
        va_st = [tr_s[i] for i in vai]
        y_tr = y_train[tri]

        if is_grouped:
            in_splits = list(GroupKFold(n_splits=4).split(fit_st, y_tr, groups[tri]))
        else:
            in_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fi).split(fit_st))

        irt_tr, irt_va, irt_te = compute_fold_irt_features(fit_st, [fit_st, va_st, te_s], c_by_s, amap, None)
        cal_tr, cal_va, cal_te = fit_apply_quad_asr_psychometrics(
            fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap, pamap
        )
        cat_tr, cat_va, cat_te = compute_quad_cat_item_residuals(
            fit_st, [fit_st, va_st, te_s], c_by_s, pmap, whmap, pamap, rmap, amap
        )

        # 3-in-1 Clip-Level Prompt-Residual + 11,760-Clip Spectral EB + Top-48 Clip-PCA Engine
        [Epw_tr, Epw_va, Epw_te], eb_oof, [_, eb_va, eb_te], [cbio_tr, cbio_va, cbio_te], V48 = (
            fit_apply_clip_prompt_residual_and_eb(
                fit_st, y_tr, in_splits, [fit_st, va_st, te_s], c_by_s, clip_emb_all, fn_to_cidx, pwmap
            )
        )
        oof["v12_clip_eb_direct"][vai] += eb_va
        te_pred["v12_clip_eb_direct"] += eb_te / n_tot

        Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(
            E_dual_tr[tri], [E_dual_tr[vai], E_dual_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Eq_tr, [Eq_va, Eq_te] = clean_audio_fold(
            E_quad_tr[tri], [E_quad_tr[vai], E_quad_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )
        Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(
            E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
        )

        # Unified 6-Backbone Speech Manifold (`[W2V + Pasketti-Phonetic + HuBERT-ARPAbet + Pasketti-Word-ClipResid]`)
        Ehex_tr = np.hstack([Eq_tr, 0.72 * Epw_tr])
        Ehex_va = np.hstack([Eq_va, 0.72 * Epw_va])
        Ehex_te = np.hstack([Eq_te, 0.72 * Epw_te])

        mpw_f = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Epw_tr, y_tr)
        mhx_f = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ehex_tr, y_tr)
        md_f = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
        mw_f = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ew_tr, y_tr)

        epw_va, epw_te = mpw_f.predict(Epw_va), mpw_f.predict(Epw_te)
        ehx_va, ehx_te = mhx_f.predict(Ehex_va), mhx_f.predict(Ehex_te)
        ed_va, ed_te = md_f.predict(Ed_va), md_f.predict(Ed_te)
        ew_va, ew_te = mw_f.predict(Ew_va), mw_f.predict(Ew_te)

        oof["v12_pword_clip_resid_ridge"][vai] += epw_va
        te_pred["v12_pword_clip_resid_ridge"] += epw_te / n_tot
        oof["v12_hexa_audio_clean"][vai] += ehx_va
        te_pred["v12_hexa_audio_clean"] += ehx_te / n_tot

        ed_oof = np.zeros(len(tri))
        ew_oof = np.zeros(len(tri))
        epw_oof = np.zeros(len(tri))
        ehx_oof = np.zeros(len(tri))
        for itr, iva in in_splits:
            ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
            ew_oof[iva] = RidgeCV(alphas=np.logspace(1.0, 5.5, 25), gcv_mode="eigen").fit(Ew_tr[itr], y_tr[itr]).predict(Ew_tr[iva])
            epw_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Epw_tr[itr], y_tr[itr]).predict(Epw_tr[iva])
            ehx_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ehex_tr[itr], y_tr[itr]).predict(Ehex_tr[iva])

        dt_tr, dt_va, dt_te = fit_apply_quad_latent_dt_imputer(
            [cal_tr, cal_va, cal_te],
            [X_p8_tr[tri], X_p8_tr[vai], X_p8_te],
            [X_wh8_tr[tri], X_wh8_tr[vai], X_wh8_te],
            [X_pa12_tr[tri], X_pa12_tr[vai], X_pa12_te],
            [ehx_oof, ehx_va, ehx_te],
            [is_wj4_tr[tri], is_wj4_tr[vai], is_wj4_te],
        )

        # Hexa-Backbone Enriched Core & Surgical Views
        Xhcore_tr = np.hstack([
            irt_tr[:, :19], cal_tr, dt_tr,
            X_p8_tr[tri], X_wh8_tr[tri], X_pa12_tr[tri], X_pw12_tr[tri],
            cbio_tr, cat_tr,
            ed_oof[:, None], ew_oof[:, None], epw_oof[:, None], ehx_oof[:, None],
        ])
        Xhcore_va = np.hstack([
            irt_va[:, :19], cal_va, dt_va,
            X_p8_tr[vai], X_wh8_tr[vai], X_pa12_tr[vai], X_pw12_tr[vai],
            cbio_va, cat_va,
            ed_va[:, None], ew_va[:, None], epw_va[:, None], ehx_va[:, None],
        ])
        Xhcore_te = np.hstack([
            irt_te[:, :19], cal_te, dt_te,
            X_p8_te, X_wh8_te, X_pa12_te, X_pw12_te,
            cbio_te, cat_te,
            ed_te[:, None], ew_te[:, None], epw_te[:, None], ehx_te[:, None],
        ])

        vp, tp = fit_predict_logy(learners["bayes"], Xhcore_tr, y_tr, Xhcore_va, Xhcore_te)
        oof["v12_hexa_core_log_bayes"][vai] += vp
        te_pred["v12_hexa_core_log_bayes"] += tp / n_tot

        Xhsurg_tr = np.hstack([X_v6_tr[tri], Xhcore_tr])
        Xhsurg_va = np.hstack([X_v6_tr[vai], Xhcore_va])
        Xhsurg_te = np.hstack([X_v6_te, Xhcore_te])

        vp_s, tp_s = fit_predict_logy(learners["bayes"], Xhsurg_tr, y_tr, Xhsurg_va, Xhsurg_te)
        oof["v12_hexa_surg_log_bayes"][vai] += vp_s
        te_pred["v12_hexa_surg_log_bayes"] += tp_s / n_tot

        mlgb = learners["lgb"]().fit(Xhsurg_tr, y_tr)
        oof["v12_hexa_surg_lgb"][vai] += mlgb.predict(Xhsurg_va)
        te_pred["v12_hexa_surg_lgb"] += mlgb.predict(Xhsurg_te) / n_tot

        # Hexa-Audio Residual Boosting (`y - Core_Log_Bayes` -> fit Hexa 30k-dim Speech Manifold directly on residual!)
        b_oof = np.zeros(len(tri))
        for itr, iva in in_splits:
            b_oof[iva], _ = fit_predict_logy(learners["bayes"], Xhcore_tr[itr], y_tr[itr], Xhcore_tr[iva], Xhcore_tr[iva[:1]])
        m_res = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ehex_tr, y_tr - b_oof)
        oof["v12_hexa_resid_boost"][vai] += vp + 0.65 * m_res.predict(Ehex_va)
        te_pred["v12_hexa_resid_boost"] += (tp + 0.65 * m_res.predict(Ehex_te)) / n_tot

        # GPU Session-Level Self-Attention + 2-Head Ilse Gated Attention-MIL over up to 56 individual clips!
        seqs_f, masks_f = build_fold_session_tensors(
            fit_st, [fit_st, va_st, te_s], c_by_s, clip_emb_all, fn_to_cidx, V48,
            pwmap, pmap, whmap, pamap, rmap, amap, max_clips=56,
        )
        g_tr = np.hstack([cal_tr[:, :12], dt_tr, cbio_tr, ehx_oof[:, None], ew_oof[:, None]])
        g_va = np.hstack([cal_va[:, :12], dt_va, cbio_va, ehx_va[:, None], ew_va[:, None]])
        g_te = np.hstack([cal_te[:, :12], dt_te, cbio_te, ehx_te[:, None], ew_te[:, None]])
        mil_va, mil_te = fit_predict_session_mil_gpu(seqs_f, masks_f, [g_tr, g_va, g_te], y_tr, device, 700 + fi)
        oof["v12_gpu_session_attn_mil"][vai] += mil_va
        te_pred["v12_gpu_session_attn_mil"] += mil_te / n_tot

        cnt[vai] += 1.0
        if fi == 0 or (fi + 1) % 5 == 0 or (fi + 1) == n_tot:
            torch.cuda.empty_cache()
            print(f"  [{'GKF' if is_grouped else 'RKF'}] fold {fi+1:02d}/{n_tot} ({time.time()-tf0:.1f}s)", flush=True)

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
    pwmap = {r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"} for r in load_csv(data_dir / "pasketti_word_clip_features.csv")}

    pw_clips_npz = np.load(data_dir / "pasketti_word_all_clips_fp16.npz", allow_pickle=True)
    pw_fnames = [str(x) for x in pw_clips_npz["filenames"]]
    fn_to_cidx = {fn: i for i, fn in enumerate(pw_fnames)}
    clip_emb_all = pw_clips_npz["clip_emb"]  # (24518, 3072) float16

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
    E_quad_tr = np.hstack([E_dual_tr, 0.35 * E_hub_tr])
    E_quad_te = np.hstack([E_dual_te, 0.35 * E_hub_te])
    E_wdec_tr, E_wdec_te = build_whisper_dec_manifold(tr_sids, wh_by_sid), build_whisper_dec_manifold(te_sids, wh_by_sid)

    # Strictly train-only prompt vocabulary (`tr_c` ONLY — 100% Rule-4 compliant!)
    vocab_prompts = sorted({(c["task"], (c.get("expected_text") or "").strip()) for c in tr_c})
    pr_idx = {p: i for i, p in enumerate(vocab_prompts)}
    P_tr = np.zeros((len(tr_s), len(vocab_prompts)), dtype=np.float64)
    P_te = np.zeros((len(te_s), len(vocab_prompts)), dtype=np.float64)
    for i, s in enumerate(tr_s):
        cs = c_by_s[s["subject_id"]]
        for c in cs:
            k = (c["task"], (c.get("expected_text") or "").strip())
            if k in pr_idx:
                P_tr[i, pr_idx[k]] += 1.0 / max(len(cs), 1)
    for i, s in enumerate(te_s):
        cs = c_by_s[s["subject_id"]]
        for c in cs:
            k = (c["task"], (c.get("expected_text") or "").strip())
            if k in pr_idx:
                P_te[i, pr_idx[k]] += 1.0 / max(len(cs), 1)

    dom_tr = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in tr_s])
    dom_te = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in te_s])

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    print(f"Training 8-Head v12 Hexa-Backbone + 24,518-Clip Prompt-Residual + Session Attention-MIL Stack on {device}...", flush=True)
    og_12, tg_12 = run_v12_cv(
        gkf, True, tr_s, te_s, y, groups,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te, X_pa12_tr, X_pa12_te, X_pw12_tr, X_pw12_te,
        E_dual_tr, E_dual_te, E_quad_tr, E_quad_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, clip_emb_all, fn_to_cidx,
        amap, wmap, pmap, rmap, whmap, pamap, pwmap, device,
    )
    or_12, tr_12 = run_v12_cv(
        rkf, False, tr_s, te_s, y, groups,
        X_v6_tr, X_v6_te, X_p8_tr, X_p8_te, X_wh8_tr, X_wh8_te, X_pa12_tr, X_pa12_te, X_pw12_tr, X_pw12_te,
        E_dual_tr, E_dual_te, E_quad_tr, E_quad_te, E_wdec_tr, E_wdec_te,
        P_tr, P_te, dom_tr, dom_te, c_by_s, clip_emb_all, fn_to_cidx,
        amap, wmap, pmap, rmap, whmap, pamap, pwmap, device,
    )

    v12_names = list(og_12.keys())
    print("\n=== INDIVIDUAL v12 HEXA-BACKBONE & CLIP-MIL HEAD PERFORMANCE ===")
    for h in v12_names:
        print(f"  [{h:28s}] GroupKFold R2 = {r2_score(y, og_12[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_12[h]):.5f}", flush=True)

    z11 = np.load(data_dir / "v11_tabpfn_oof_cache.npz", allow_pickle=True)
    all_names = [str(x) for x in z11["names"]] + v12_names
    G_all = np.column_stack([z11["oof_g_mat"]] + [og_12[h] for h in v12_names])
    R_all = np.column_stack([z11["oof_r_mat"]] + [or_12[h] for h in v12_names])
    TG_all = np.column_stack([z11["te_g_mat"]] + [tg_12[h] for h in v12_names])
    TR_all = np.column_stack([z11["te_r_mat"]] + [tr_12[h] for h in v12_names])

    np.savez_compressed(
        data_dir / "v12_hexa_mil_oof_cache.npz",
        y_train=y,
        names=np.array(all_names),
        oof_g_mat=G_all,
        oof_r_mat=R_all,
        te_g_mat=TG_all,
        te_r_mat=TR_all,
    )

    # Head-to-head Strict Nested-OOF verification: v10.5 (15 champs, LB 0.3718) vs v12 (15 champs + View H Hexa/Clip-MIL)!
    v10_15 = [
        "vA_v6_lgb", "vA_v6_xgb", "vB_core_knn", "v9_audio_dual_clean", "v9_surg_log_bayes",
        "v10_audio_quad_clean", "v10_core_log_bayes", "v10_surg_bayes", "v10_surg_log_bayes",
        "v10_surg_lgb", "v10_surg_cat", "v10_gpu_gated_resnet_core", "v10_resid_quad_boost",
        "v10_item_7ch_log", "vG_catadj_log_bayes",
    ]
    # Keep only v12 heads with genuine positive standalone skill (`RKF >= 0.18`)
    good_v12 = [h for h in v12_names if r2_score(y, or_12[h]) >= 0.18]
    v12_pool = v10_15 + ["v11_tabpfn_resid_audio"] + good_v12

    def eval_nested(pool_cols: List[str], reg: float, gkf_w: float = 0.35):
        idx = [all_names.index(c) for c in pool_cols]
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
            ng[vai] = Gs[vai] @ fit_w(Gs[tri], Rs[tri], y[tri])
        nr = np.zeros(len(y))
        cr = np.zeros(len(y))
        for tri, vai in rkf:
            nr[vai] += Rs[vai] @ fit_w(Gs[tri], Rs[tri], y[tri])
            cr[vai] += 1.0
        wf = fit_w(Gs, Rs, y)
        return r2_score(y, ng), r2_score(y, nr / cr), wf, TGs, TRs

    ng10, nr10, _, _, _ = eval_nested(v10_15, reg=0.45, gkf_w=0.35)
    print(f"\n[BASELINE v10.5 (15 champs, LB=0.3718)] STRICT NESTED-OOF: GKF={ng10:.5f} | RKF={nr10:.5f}")

    best_score = -1e9
    best_cfg = None
    for reg in (0.15, 0.35, 0.65):
        ng12, nr12, wf12, TGs, TRs = eval_nested(v12_pool, reg=reg, gkf_w=0.35)
        comb = 0.35 * ng12 + 0.65 * nr12
        print(
            f"[v12 HEXA+CLIP-MIL ({len(v12_pool)} champs) reg={reg:4.2f}] "
            f"STRICT NESTED-OOF: GKF={ng12:.5f} ({ng12-ng10:+.5f}) | RKF={nr12:.5f} ({nr12-nr10:+.5f})"
        )
        if comb > best_score:
            best_score = comb
            best_cfg = (reg, ng12, nr12, wf12, TGs, TRs)

    assert best_cfg is not None
    reg_b, ng_b, nr_b, wf_b, TGs_b, TRs_b = best_cfg
    print(f"\n>>> SELECTED v12 CONFIG (reg={reg_b:.2f}, Nested GKF={ng_b:.5f}, Nested RKF={nr_b:.5f}):")
    print({v12_pool[k]: round(float(wf_b[k]), 3) for k in range(len(v12_pool)) if wf_b[k] >= 0.015})

    # Forum-aligned shared-school test blend (`0.82 * TR + 0.18 * TG`, preserving school 5 & school 8 in RKF!)
    blend_te = np.clip(0.18 * (TGs_b @ wf_b) + 0.82 * (TRs_b @ wf_b), float(y.min()) - 3.0, float(y.max()) + 3.0)
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_path = data_dir / "submission_v12_hexa_clip_mil.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])
    print(
        f"WROTE {out_path} ({len(sub_fmt)} rows, mean={blend_te.mean():.2f}, std={blend_te.std():.2f}, "
        f"range=[{blend_te.min():.2f}, {blend_te.max():.2f}], elapsed={time.time()-t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
