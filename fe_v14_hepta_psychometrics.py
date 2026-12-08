"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — v14 Hepta-Backbone Psychometrics,
Full 28-Layer `Qwen3-ASR-1.7B` Child-Speech LLM Biomarkers, Multi-Form De-Duplication,
Early-Reader Ceiling/Floor Convexity, & Zero-Leakage Fold-Internal Winsorization.

Scientific Upgrades Solving Every Diagnostic Root Cause Found in `v12b` (0.3811) & `v13` (0.3568):
  1. `FoldQuantileWinsorizer`: Strictly fold-internal (`fit` on `X_train_fold` ONLY) `[p01, p99]` &
     robust `median +/- z_cap * max(std, IQR/1.349)` clipping (preserving `NaN`s), eliminating all
     `|z_te| > 5..13.4` single-clip duration / burst / empty-CTC outliers before linear & neural heads.
  2. Multi-Form (`KTEA-3` Form A + Form B, `55..81` clips) De-Duplication (`build_dedup_surgical_student_table`
     & `compute_fold_dedup_irt_features`): Deduplicates repeated `(task, expected_text)` anchor items per
     student and caps effective single-form item exposure (`25` blending, `21` deletion, `16` sentence,
     `46` total), fixing artificial 2x sum inflation in `dt_fill`, `all_score_sum`, `disc_resids`, & `diff_w`.
  3. Full 28-Layer `Qwen3-ASR-1.7B` (`drivendata/pasketti-word`, `bigcode-openrail-m`) Child-Speech LLM
     Lexical/Morphological Biomarkers (`build_qwen3_llm_biomarkers`) & `20,480d` Cross-Attended `[Dec-L14 | Dec-L28]`
     Manifold (`build_proper_qwen3_llm_manifold`).
  4. Within-School Sign-Consistent Biological Contrast (`build_clean_within_school_contrast_view`):
     Retains ONLY verified biological pass-vs-fail / stability markers consistent in `11/13..13/13` schools
     with zero test outliers (`pwg_m_c0`, `pgsim_sd_all`, `pwsim_sd_all`, `wpsim_sd_all`, `wnll_mean_c1_m_c0`,
     `dmf90_c1_m_c0`, `ddmf_c1_m_c0`, `sdom_c1_m_c0`), purging all proctor recording-tail shortcuts (`ts_*`).
  5. Hepta-ASR Continuous Partial-Credit 2PL-IRT + Early-Reader Ceiling Automaticity & Floor Convexity
     (`fit_apply_hepta_asr_psychometrics` & `compute_hepta_cat_item_residuals`).
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fe_grandmaster import _safe_float, load_csv

SINGLE_FORM_TASK_CAPS = {
    "blending": 25.0,
    "deletion": 21.0,
    "sentence_repetition": 16.0,
}
SINGLE_FORM_TOTAL_CAP = 46.0


class FoldQuantileWinsorizer(BaseEstimator, TransformerMixin):
    """
    Zero-leakage fold-internal Winsorizer fit strictly on `X_train_fold` (ignoring NaNs, preserving NaNs).
    Clips each column to `[max(q_low, med - z_cap * scale), min(q_high, med + z_cap * scale)]`.
    """

    def __init__(self, q_low: float = 1.0, q_high: float = 99.0, z_cap: float = 3.6) -> None:
        self.q_low = q_low
        self.q_high = q_high
        self.z_cap = z_cap

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "FoldQuantileWinsorizer":
        X_arr = np.asarray(X, dtype=np.float64)
        n_cols = X_arr.shape[1]
        self.lo_ = np.full(n_cols, -np.inf, dtype=np.float64)
        self.hi_ = np.full(n_cols, np.inf, dtype=np.float64)
        for j in range(n_cols):
            col = X_arr[:, j]
            v = col[~np.isnan(col)]
            if len(v) < 8:
                continue
            # Skip pure binary indicator columns {0, 1}
            uvals = np.unique(v)
            if len(uvals) <= 2 and np.all(np.isin(uvals, [0.0, 1.0])):
                continue
            ql = float(np.percentile(v, self.q_low))
            qh = float(np.percentile(v, self.q_high))
            med = float(np.median(v))
            iqr = float(np.percentile(v, 75) - np.percentile(v, 25))
            sd = float(np.std(v))
            scale = max(sd, iqr / 1.349, 1e-6)
            zlo = med - self.z_cap * scale
            zhi = med + self.z_cap * scale
            lo = max(ql, zlo)
            hi = min(qh, zhi)
            if hi > lo + 1e-9:
                self.lo_[j] = lo
                self.hi_[j] = hi
            else:
                self.lo_[j] = min(ql, zlo)
                self.hi_[j] = max(qh, zhi)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64).copy()
        for j in range(X_arr.shape[1]):
            lo, hi = self.lo_[j], self.hi_[j]
            if np.isfinite(lo) or np.isfinite(hi):
                m = ~np.isnan(X_arr[:, j])
                if np.any(m):
                    X_arr[m, j] = np.clip(X_arr[m, j], lo, hi)
        return X_arr


def _dedup_task_prompt_scores(sclips: List[Dict[str, str]]) -> Tuple[Dict[Tuple[str, str], float], Dict[str, List[float]], float]:
    """
    Collapses duplicate multi-form prompt administrations `(task, expected_text)` per student into mean score,
    returning `(unique_item_scores, per_task_unique_scores, dup_prompt_ratio)`.
    """
    by_prompt: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    all_prompts = set()
    for c in sclips:
        tk = c.get("task", "")
        txt = (c.get("expected_text") or "").strip().lower()
        all_prompts.add((tk, txt))
        sc = _safe_float(c.get("item_score", ""))
        if not math.isnan(sc):
            by_prompt[(tk, txt)].append(sc)

    uniq_sc = {k: float(np.mean(vs)) for k, vs in by_prompt.items()}
    by_tk: Dict[str, List[float]] = defaultdict(list)
    for (tk, _), v in uniq_sc.items():
        by_tk[tk].append(v)
    dup_ratio = 1.0 - (len(all_prompts) / float(max(len(sclips), 1)))
    return uniq_sc, by_tk, max(0.0, dup_ratio)


def build_dedup_surgical_student_table(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    w2v_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
    ipa_len_map: Dict[str, int],
) -> Tuple[np.ndarray, List[str]]:
    """
    Upgraded Multi-Form De-Duplicated Surgical Table:
      - Eliminates 2x Form A+B count inflation (`total_clips`, `all_score_sum`, `{tk}_n_clips`, `{tk}_n_corr`)
        using unique-prompt deduplication & single-form effective exposure caps!
      - Replaces unbounded `aud_trail_sil` with speech-active pause & prosodic ratios while adding explicit
        `dup_prompt_ratio` so multi-form KTEA-3 sessions are cleanly identified.
    """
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
        uniq_sc, by_tk_uniq, dup_ratio = _dedup_task_prompt_scores(sclips)
        n_uniq_all = min(float(len({(c.get("task", ""), (c.get("expected_text") or "").strip().lower()) for c in sclips})), SINGLE_FORM_TOTAL_CAP)
        f["eff_total_clips"] = n_uniq_all
        f["log_eff_total_clips"] = math.log1p(n_uniq_all)
        f["dup_prompt_ratio"] = dup_ratio

        all_uniq_vals = list(uniq_sc.values())
        all_sc_raw = []
        int_pause_c1, active_c1, bursts_c1 = [], [], []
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
                all_sc_raw.append(sc)
                if sc <= 0.01:
                    act_s = af["active_speech_sec"] if af else 1.0
                    if act_s < 0.18 or (not math.isnan(dur) and dur < 0.80):
                        instant_giveups += 1
                elif sc >= 0.99:
                    if n_words > max_corr_words:
                        max_corr_words = float(n_words)
                    if n_ipa > max_corr_ipa:
                        max_corr_ipa = float(n_ipa)

            if af and not math.isnan(sc) and sc >= 0.99:
                int_pause_c1.append(af["internal_pause_ratio"])
                active_c1.append(min(af["active_speech_sec"], 6.0))
                bursts_c1.append(min(af["num_bursts"], 8.0))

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

        mean_uniq_sc = float(np.mean(all_uniq_vals)) if all_uniq_vals else math.nan
        eff_scored_cnt = min(float(len(all_uniq_vals)), SINGLE_FORM_TOTAL_CAP)
        f["all_score_mean"] = mean_uniq_sc
        f["eff_score_sum"] = (mean_uniq_sc * eff_scored_cnt) if not math.isnan(mean_uniq_sc) else 0.0
        f["instant_giveup_rate"] = instant_giveups / max(len(all_sc_raw), 1)
        f["max_corr_words"] = max_corr_words
        f["max_corr_ipa"] = max_corr_ipa

        f["aud_int_pause_c1"] = float(np.mean(int_pause_c1)) if int_pause_c1 else math.nan
        f["aud_active_c1"] = float(np.mean(active_c1)) if active_c1 else math.nan
        f["aud_bursts_c1"] = float(np.mean(bursts_c1)) if bursts_c1 else math.nan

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

        for tk in tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            u_prompts_tk = {(c.get("expected_text") or "").strip().lower() for c in tc}
            eff_n_tk = min(float(len(u_prompts_tk)), SINGLE_FORM_TASK_CAPS[tk])
            tsc_u = by_tk_uniq.get(tk, [])
            tdur_v = [min(_safe_float(c.get("duration_sec", "")), 8.0) for c in tc if not math.isnan(_safe_float(c.get("duration_sec", ""))) and _safe_float(c.get("duration_sec", "")) > 0]
            t_psim, t_ent = [], []
            for c in tc:
                wm = w2v_map.get(c["filename"])
                if wm and wm["non_empty"] > 0.5:
                    t_psim.append(wm["phonetic_sim"])
                    t_ent.append(wm["ctc_ent"])
            pct_tk = float(np.mean(tsc_u)) if tsc_u else math.nan
            f[f"{tk}_eff_n_clips"] = eff_n_tk
            f[f"{tk}_log_eff_n_clips"] = math.log1p(eff_n_tk)
            f[f"{tk}_pct_corr"] = pct_tk
            f[f"{tk}_eff_n_corr"] = (pct_tk * min(float(len(tsc_u)), SINGLE_FORM_TASK_CAPS[tk])) if not math.isnan(pct_tk) else 0.0
            f[f"{tk}_dur_med"] = float(np.median(tdur_v)) if tdur_v else math.nan
            f[f"{tk}_w2v_psim"] = float(np.mean(t_psim)) if t_psim else math.nan
            f[f"{tk}_w2v_ent"] = float(np.mean(t_ent)) if t_ent else math.nan

        if not feat_names:
            feat_names = sorted(f.keys())
        rows.append([f[k] for k in feat_names])

    return np.asarray(rows, dtype=np.float64), feat_names


def compute_fold_dedup_irt_features(
    fit_students: List[Dict[str, str]],
    eval_students_list: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Multi-Form De-Duplicated Fold-Internal 2PL-IRT + Cross-Task Theta Imputation + SVD (`29` cols).
    Deduplicates `(task, expected_text)` per student so Form A+B KTEA-3 students never double-count
    `aux` sums in `dt_fill` or `sum(disc_resids)` / `sum(diff_w)`.
    """
    scores_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    logdur_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    onset_by_item: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    for s in fit_students:
        for c in clips_by_subj.get(s["subject_id"], []):
            key = (c.get("task", ""), (c.get("expected_text") or "").strip())
            sc = _safe_float(c.get("item_score", ""))
            dur = _safe_float(c.get("duration_sec", ""))
            af = audio_map.get(c["filename"])
            if not math.isnan(sc):
                scores_by_item[key].append(sc)
            if not math.isnan(dur) and dur > 0:
                logdur_by_item[key].append(math.log1p(min(dur, 9.0)))
            if af:
                onset_by_item[key].append(min(af["speech_onset_sec"], 4.0))

    item_stats = {}
    for key in set(scores_by_item.keys()) | set(logdur_by_item.keys()):
        scs = scores_by_item.get(key, [])
        lds = logdur_by_item.get(key, [])
        ons = onset_by_item.get(key, [])
        msc = float(np.mean(scs)) if len(scs) >= 3 else 0.5
        item_stats[key] = {
            "mean_score": msc,
            "diff": 1.0 - msc,
            "mean_ld": float(np.mean(lds)) if len(lds) >= 3 else 1.0,
            "std_ld": max(float(np.std(lds)) if len(lds) >= 3 else 0.35, 0.12),
            "mean_on": float(np.mean(ons)) if len(ons) >= 3 else 0.3,
            "std_on": max(float(np.std(ons)) if len(ons) >= 3 else 0.25, 0.08),
            "cnt": len(scs),
        }

    shared_items = sorted([k for k, st in item_stats.items() if st["cnt"] >= 10])
    item_idx = {k: i for i, k in enumerate(shared_items)}

    def _theta_aux_row_dedup(s: Dict[str, str]) -> Tuple[float, float, float, List[float]]:
        bt = _safe_float(s.get("blending_theta", ""))
        dt = _safe_float(s.get("deletion_theta", ""))
        st = _safe_float(s.get("sentence_repetition_theta", ""))
        sclips = clips_by_subj.get(s["subject_id"], [])
        _, by_tk_u, _ = _dedup_task_prompt_scores(sclips)
        n_uniq_all = min(float(len({(c.get("task", ""), (c.get("expected_text") or "").strip().lower()) for c in sclips})), SINGLE_FORM_TOTAL_CAP)
        is_wj4 = 1.0 if s.get("instrument") == "wj4" else 0.0
        aux = [is_wj4, math.log1p(n_uniq_all)]
        for tk in ("blending", "deletion", "sentence_repetition"):
            tc_u = by_tk_u.get(tk, [])
            cap_t = SINGLE_FORM_TASK_CAPS[tk]
            eff_n = min(float(len(tc_u)), cap_t)
            m_t = float(np.mean(tc_u)) if tc_u else 0.0
            aux.extend([eff_n, m_t, eff_n * m_t])
        return bt, dt, st, aux

    fit_parsed = [_theta_aux_row_dedup(s) for s in fit_students]
    dt_X, dt_y, bt_X, bt_y, st_X, st_y = [], [], [], [], [], []
    for bt, dt, st, aux in fit_parsed:
        b0 = 0.0 if math.isnan(bt) else bt
        d0 = 0.0 if math.isnan(dt) else dt
        s0 = 0.0 if math.isnan(st) else st
        hb, hd, hs = float(not math.isnan(bt)), float(not math.isnan(dt)), float(not math.isnan(st))
        if not math.isnan(dt):
            dt_X.append([b0, hb, s0, hs, *aux])
            dt_y.append(dt)
        if not math.isnan(bt):
            bt_X.append([d0, hd, s0, hs, *aux])
            bt_y.append(bt)
        if not math.isnan(st):
            st_X.append([b0, hb, d0, hd, *aux])
            st_y.append(st)

    dt_imp_mdl = Pipeline([("sc", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3, 20)))]).fit(dt_X, dt_y)
    bt_imp_mdl = Pipeline([("sc", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3, 20)))]).fit(bt_X, bt_y)
    st_imp_mdl = Pipeline([("sc", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3, 20)))]).fit(st_X, st_y)

    item_pairs: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for s, (bt, dt, st, _) in zip(fit_students, fit_parsed):
        vth = [x for x in (bt, dt, st) if not math.isnan(x)]
        if not vth:
            continue
        ability = float(np.mean(vth))
        for c in clips_by_subj.get(s["subject_id"], []):
            sc = _safe_float(c.get("item_score", ""))
            if not math.isnan(sc):
                key = (c.get("task", ""), (c.get("expected_text") or "").strip())
                item_pairs[key].append((sc, ability))

    item_disc: Dict[Tuple[str, str], float] = {}
    for key, pairs in item_pairs.items():
        if len(pairs) >= 12:
            xs = np.array([p[0] for p in pairs])
            ys = np.array([p[1] for p in pairs])
            if np.std(xs) > 1e-4 and np.std(ys) > 1e-4:
                r_pb = float(np.corrcoef(xs, ys)[0, 1])
                item_disc[key] = max(0.15, min(2.0, 0.5 + 1.5 * max(0.0, r_pb)))
            else:
                item_disc[key] = 0.5
        else:
            item_disc[key] = 0.5

    def _extract_raw(st_list: List[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tab = []
        rmat = np.zeros((len(st_list), len(shared_items)), dtype=np.float64)
        dmat = np.zeros((len(st_list), len(shared_items)), dtype=np.float64)
        for ri, s in enumerate(st_list):
            bt, dt, st, aux = _theta_aux_row_dedup(s)
            b0 = 0.0 if math.isnan(bt) else bt
            d0 = 0.0 if math.isnan(dt) else dt
            s0 = 0.0 if math.isnan(st) else st
            hb, hd, hs = float(not math.isnan(bt)), float(not math.isnan(dt)), float(not math.isnan(st))
            bt_fill = bt if not math.isnan(bt) else float(bt_imp_mdl.predict([[d0, hd, s0, hs, *aux]])[0])
            dt_fill = dt if not math.isnan(dt) else float(dt_imp_mdl.predict([[b0, hb, s0, hs, *aux]])[0])
            st_fill = st if not math.isnan(st) else float(st_imp_mdl.predict([[b0, hb, d0, hd, *aux]])[0])
            comp_theta = 0.44 * bt_fill + 0.36 * dt_fill + 0.20 * st_fill
            is_ktea3 = 0.0 if s.get("instrument") == "wj4" else 1.0

            sclips = clips_by_subj.get(s["subject_id"], [])
            # Group duplicate prompt clips per student so 2-form KTEA-3 items contribute once!
            grouped_prompt: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
            for c in sclips:
                grouped_prompt[(c.get("task", ""), (c.get("expected_text") or "").strip())].append(c)

            resids, disc_resids, diff_w, dz_all, dz_corr, on_z_corr = [], [], [], [], [], []
            corr_diffs, easy_errs = [], []
            task_ceil_map: Dict[str, List[float]] = defaultdict(list)

            for key, clist in grouped_prompt.items():
                ist = item_stats.get(key)
                if not ist:
                    continue
                tk = key[0]
                scs = [_safe_float(c.get("item_score", "")) for c in clist]
                scs_v = [x for x in scs if not math.isnan(x)]
                durs_v = [min(_safe_float(c.get("duration_sec", "")), 9.0) for c in clist if not math.isnan(_safe_float(c.get("duration_sec", ""))) and _safe_float(c.get("duration_sec", "")) > 0]
                a_j = item_disc.get(key, 0.5)

                if scs_v:
                    sc = float(np.mean(scs_v))
                    r = sc - ist["mean_score"]
                    resids.append(r)
                    disc_resids.append(a_j * r)
                    diff_w.append(sc * a_j * (0.2 + ist["diff"]))
                    if sc >= 0.5:
                        corr_diffs.append(ist["diff"])
                        task_ceil_map[tk].append(ist["diff"])
                    elif ist["diff"] <= 0.25:
                        easy_errs.append(1.0)
                    if ist["diff"] <= 0.25 and sc >= 0.5:
                        easy_errs.append(0.0)
                    if key in item_idx:
                        rmat[ri, item_idx[key]] = a_j * r

                if durs_v:
                    dur = float(np.mean(durs_v))
                    dz = max(-3.5, min(3.5, (math.log1p(dur) - ist["mean_ld"]) / ist["std_ld"]))
                    dz_all.append(dz)
                    if key in item_idx:
                        dmat[ri, item_idx[key]] = dz
                    if scs_v and float(np.mean(scs_v)) >= 0.5:
                        dz_corr.append(dz)
                        ons_v = [min(audio_map[c["filename"]]["speech_onset_sec"], 4.0) for c in clist if c["filename"] in audio_map]
                        if ons_v:
                            oz = max(-3.5, min(3.5, (float(np.mean(ons_v)) - ist["mean_on"]) / ist["std_on"]))
                            on_z_corr.append(oz)

            disc_mean = float(np.mean(disc_resids)) if disc_resids else 0.0
            diff_w_mean = float(np.mean(diff_w)) if diff_w else 0.0
            eff_cnt = min(float(len(disc_resids)), SINGLE_FORM_TOTAL_CAP)
            dz_c_mean = float(np.mean(dz_corr)) if dz_corr else 0.0
            speed_acc_auto = comp_theta + 0.6 * disc_mean - 0.18 * dz_c_mean

            tab.append([
                bt_fill,
                dt_fill,
                st_fill,
                comp_theta,
                is_ktea3 * comp_theta,
                speed_acc_auto,
                float(np.mean(resids)) if resids else math.nan,
                disc_mean,
                disc_mean * eff_cnt,
                diff_w_mean * eff_cnt,
                float(np.max(corr_diffs)) if corr_diffs else 0.0,
                float(np.percentile(corr_diffs, 85)) if corr_diffs else 0.0,
                float(np.mean(easy_errs)) if easy_errs else 0.0,
                float(np.mean(dz_all)) if dz_all else math.nan,
                dz_c_mean,
                float(np.mean(on_z_corr)) if on_z_corr else math.nan,
                float(np.percentile(task_ceil_map["blending"], 90)) if task_ceil_map["blending"] else math.nan,
                float(np.percentile(task_ceil_map["deletion"], 90)) if task_ceil_map["deletion"] else math.nan,
                float(np.percentile(task_ceil_map["sentence_repetition"], 90)) if task_ceil_map["sentence_repetition"] else math.nan,
            ])
        return np.asarray(tab, dtype=np.float64), rmat, dmat

    _, fit_rmat, fit_dmat = _extract_raw(fit_students)
    n_sh = fit_rmat.shape[1]
    k_r = min(6, n_sh)
    k_d = min(4, n_sh)
    svd_r = TruncatedSVD(n_components=k_r, random_state=42).fit(fit_rmat) if k_r >= 1 else None
    svd_d = TruncatedSVD(n_components=k_d, random_state=42).fit(fit_dmat) if k_d >= 1 else None

    outputs = []
    for st_list in eval_students_list:
        t, rm, dm = _extract_raw(st_list)
        sr_out = np.zeros((len(st_list), 6), dtype=np.float64)
        sd_out = np.zeros((len(st_list), 4), dtype=np.float64)
        if svd_r is not None:
            sr_out[:, :k_r] = svd_r.transform(rm)
        if svd_d is not None:
            sd_out[:, :k_d] = svd_d.transform(dm)
        outputs.append(np.hstack([t, sr_out, sd_out]))
    return outputs


def build_proper_qwen3_llm_manifold(
    sids: List[str],
    qllm_idx: Dict[str, int],
    et: np.ndarray,
    ct: np.ndarray,
    es: np.ndarray,
    cs: np.ndarray,
) -> np.ndarray:
    """
    Constructs `20,480d` per-layer L2-normalized `[Dec-L14(2048) | Dec-L28(2048)]` x `(3 tasks + 2 score_bins)`
    multimodal representation from the full 28-layer `Qwen3-ASR-1.7B` child-speech decoder.
    """
    blocks = []
    z2048 = np.zeros(2048, dtype=np.float32)
    for s in sids:
        i = qllm_idx[s]
        vecs = []
        for ti in range(3):
            v = et[i, ti]
            if ct[i, ti] > 0:
                v14 = v[:2048] / max(float(np.linalg.norm(v[:2048])), 1e-8)
                v28 = v[2048:] / max(float(np.linalg.norm(v[2048:])), 1e-8)
                vecs.extend([v14, v28])
            else:
                vecs.extend([z2048, z2048])
        for sb in range(2):
            v = es[i, sb]
            if cs[i, sb] > 0:
                v14 = v[:2048] / max(float(np.linalg.norm(v[:2048])), 1e-8)
                v28 = v[2048:] / max(float(np.linalg.norm(v[2048:])), 1e-8)
                vecs.extend([v14, v28])
            else:
                vecs.extend([z2048, z2048])
        blocks.append(np.concatenate(vecs))
    return np.asarray(blocks, dtype=np.float64)


QWEN3_LLM_BIOMARKER_COLS: List[str] = [
    "qllm_margin_all",
    "qllm_margin_c1",
    "qllm_margin_c0",
    "qllm_margin_c1_m_c0",
    "qllm_margin_sd_all",
    "qllm_nll_all",
    "qllm_nll_c1",
    "qllm_nll_c0",
    "qllm_nll_c1_m_c0",
    "qllm_tok_acc_all",
    "qllm_tok_acc_c0",
    "qllm_top5_acc_c0",
    "qllm_eos_c1",
    "qllm_eos_sent",
    "qllm_nonspeech_c0",
    "qllm_onset_ent_c0",
    "qllm_coda_drop_sent",
    "qllm_prob_blend",
    "qllm_prob_del",
    "qllm_prob_sent",
]


def build_qwen3_llm_biomarkers(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    qllm_map: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """Aggregates 20 bounded, length-invariant child-speech LLM biomarkers per student independently."""
    rows: List[List[float]] = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        mg_all, mg_c1, mg_c0 = [], [], []
        nl_all, nl_c1, nl_c0 = [], [], []
        ta_all, ta_c0, t5_c0 = [], [], []
        eos_c1, eos_sent = [], []
        ns_c0, oe_c0, cd_sent = [], [], []
        pr_tk: Dict[str, List[float]] = defaultdict(list)

        for c in sclips:
            m = qllm_map.get(c["filename"])
            if not m:
                continue
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")

            mg = max(-14.0, min(14.0, m["qllm_logit_margin"]))
            nl = max(0.0, min(14.0, m["qllm_nll_mean"]))
            ta = m["qllm_tok_acc"]
            t5 = m["qllm_top5_acc"]
            eos = m["qllm_eos_after_prob"]
            ns = m["qllm_nonspeech_prob"]
            oe = min(10.0, m["qllm_onset_entropy"])
            cd = max(-10.0, min(10.0, m["qllm_coda_minus_onset_nll"]))
            p_cal = 1.0 / (1.0 + math.exp(-0.35 * mg))

            mg_all.append(mg)
            nl_all.append(nl)
            ta_all.append(ta)
            pr_tk[tk].append(p_cal)

            if tk == "sentence_repetition":
                eos_sent.append(eos)
                cd_sent.append(cd)

            if not math.isnan(sc):
                if sc >= 0.5:
                    mg_c1.append(mg)
                    nl_c1.append(nl)
                    eos_c1.append(eos)
                else:
                    mg_c0.append(mg)
                    nl_c0.append(nl)
                    ta_c0.append(ta)
                    t5_c0.append(t5)
                    ns_c0.append(ns)
                    oe_c0.append(oe)

        def _m(a: List[float]) -> float:
            return float(np.mean(a)) if a else math.nan

        def _sd(a: List[float]) -> float:
            return float(np.std(a)) if len(a) > 1 else math.nan

        def _d(a1: List[float], a0: List[float]) -> float:
            return (float(np.mean(a1)) - float(np.mean(a0))) if (a1 and a0) else math.nan

        rows.append([
            _m(mg_all), _m(mg_c1), _m(mg_c0), _d(mg_c1, mg_c0), _sd(mg_all),
            _m(nl_all), _m(nl_c1), _m(nl_c0), _d(nl_c1, nl_c0),
            _m(ta_all), _m(ta_c0), _m(t5_c0),
            _m(eos_c1), _m(eos_sent),
            _m(ns_c0), _m(oe_c0), _m(cd_sent),
            _m(pr_tk["blending"]), _m(pr_tk["deletion"]), _m(pr_tk["sentence_repetition"]),
        ])
    return np.asarray(rows, dtype=np.float64)


CLEAN_CONTRAST_COLS: List[str] = [
    "pwg_m_c0",
    "pgsim_sd_all",
    "pwsim_sd_all",
    "wpsim_sd_all",
    "wnll_mean_c1_m_c0",
    "dmf90_c1_m_c0",
    "ddmf_c1_m_c0",
    "sdom_c1_m_c0",
]


def build_clean_within_school_contrast_view(
    st_list: List[Dict[str, str]],
    c_by_s: Dict[str, List[Dict[str, str]]],
    rmap: Dict[str, Dict[str, float]],
    wmap: Dict[str, Dict[str, float]],
    pmap: Dict[str, Dict[str, float]],
    whmap: Dict[str, Dict[str, float]],
    pamap: Dict[str, Dict[str, float]],
    pwmap: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """
    8 Within-School Sign-Consistent (`11/13..13/13` schools) & Zero-Outlier (`max |z_te| < 3.5`)
    Biological Pass-vs-Fail Contrast & Phonological Dispersion Biomarkers (100% free of `ts_*` proctor tails!).
    """
    rows: List[List[float]] = []
    for s in st_list:
        cs = c_by_s.get(s["subject_id"], [])
        pwg_c0, pgsim_all, pwsim_all, wpsim_all = [], [], [], []
        wnll_c1, wnll_c0 = [], []
        dmf90_c1, dmf90_c0, ddmf_c1, ddmf_c0 = [], [], [], []
        sdom_c1, sdom_c0 = [], []

        for c in cs:
            fn = c["filename"]
            sc = _safe_float(c.get("item_score", ""))
            is1 = not math.isnan(sc) and sc >= 0.5
            is0 = not math.isnan(sc) and sc < 0.5

            rm = rmap.get(fn)
            wm = wmap.get(fn)
            pm = pmap.get(fn)
            wh = whmap.get(fn)
            pa = pamap.get(fn)
            pw = pwmap.get(fn)

            if pw and is0:
                pwg_c0.append(pw["pword_global_cos"])
            if pm and pm.get("pask_non_empty", 1.0) > 0.5:
                pgsim_all.append(pm["pask_global_sim"])
                pwsim_all.append(pm["pask_window_sim"])
            if wm:
                wpsim_all.append(wm["phonetic_sim"])
            if wh:
                # Use per-token mean NLL (not sum) so sentence length never confounds c1 - c0!
                if is1:
                    wnll_c1.append(min(wh["whisp_nll_mean"], 12.0))
                if is0:
                    wnll_c0.append(min(wh["whisp_nll_mean"], 12.0))
            if rm:
                if is1:
                    dmf90_c1.append(rm["dmfcc_vel_p90"])
                    ddmf_c1.append(rm["ddmfcc_acc_mean"])
                if is0:
                    dmf90_c0.append(rm["dmfcc_vel_p90"])
                    ddmf_c0.append(rm["ddmfcc_acc_mean"])
            if pa:
                if is1:
                    sdom_c1.append(pa["ser_dominance"])
                if is0:
                    sdom_c0.append(pa["ser_dominance"])

        def _m(a: List[float]) -> float:
            return float(np.mean(a)) if a else math.nan

        def _sd(a: List[float]) -> float:
            return float(np.std(a)) if len(a) > 1 else math.nan

        def _d(a1: List[float], a0: List[float]) -> float:
            return (float(np.mean(a1)) - float(np.mean(a0))) if (a1 and a0) else math.nan

        rows.append([
            _m(pwg_c0),
            _sd(pgsim_all),
            _sd(pwsim_all),
            _sd(wpsim_all),
            _d(wnll_c1, wnll_c0),
            _d(dmf90_c1, dmf90_c0),
            _d(ddmf_c1, ddmf_c0),
            _d(sdom_c1, sdom_c0),
        ])
    return np.asarray(rows, dtype=np.float64)


def fit_apply_hepta_asr_psychometrics(
    fit_students: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
    wh_map: Dict[str, Dict[str, float]],
    para_map: Dict[str, Dict[str, float]],
    pw_map: Dict[str, Dict[str, float]],
    qllm_map: Dict[str, Dict[str, float]],
    audio_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Hepta-ASR Continuous Partial-Credit 2PL-IRT (`Qwen3-ASR-1.7B Decoder + Pasketti-Word Tower +
    Pasketti-Phonetic IPA + HuBERT ARPAbet + Whisper + W2V`) with:
      - Multi-form prompt deduplication before MAP 2PL-IRT solving, AND
      - Early-Reader Screener Ceiling Automaticity & Pre-Reader Floor Convexity Hinge Basis!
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

    def _hepta_raw_sim(fn: str, tk: str) -> float:
        pm = pask_map.get(fn)
        wm = w2v_map.get(fn)
        wh = wh_map.get(fn)
        pa = para_map.get(fn)
        pw = pw_map.get(fn)
        ql = qllm_map.get(fn)

        p_ok = pm is not None and pm["pask_non_empty"] > 0.5
        w_ok = wm is not None and wm["non_empty"] > 0.5
        h_ok = pa is not None and pa.get("hub_non_empty", 1.0) > 0.5

        p_s = (0.65 * pm["pask_window_sim"] + 0.35 * pm["pask_skel_sim"]) if p_ok else math.nan
        h_s = (0.55 * pa["hub_gsim"] + 0.45 * pa["hub_wsim"]) if h_ok else math.nan
        w_s = (0.60 * wm["window_sim"] + 0.40 * wm["phonetic_sim"]) if w_ok else math.nan
        wh_s = (0.55 * wh["whisp_prob_mean"] + 0.45 * wh["whisp_top1_acc"]) if wh is not None else math.nan
        pw_s = float(np.clip(0.5 + 2.2 * pw["pword_mono_sim"], 0.0, 1.0)) if pw is not None else math.nan
        if ql is not None:
            mg = max(-12.0, min(12.0, ql["qllm_logit_margin"]))
            ql_s = 0.60 * (1.0 / (1.0 + math.exp(-0.35 * mg))) + 0.40 * ql["qllm_tok_acc"]
        else:
            ql_s = math.nan

        parts = []
        if tk == "sentence_repetition":
            for wt, val in ((0.28, ql_s), (0.26, p_s), (0.20, wh_s), (0.14, h_s), (0.06, pw_s), (0.06, w_s)):
                if not math.isnan(val):
                    parts.append((wt, val))
        else:
            for wt, val in ((0.32, p_s), (0.26, ql_s), (0.17, h_s), (0.11, w_s), (0.08, pw_s), (0.06, wh_s)):
                if not math.isnan(val):
                    parts.append((wt, val))
        if not parts:
            return 0.35
        tw = sum(w for w, _ in parts)
        return sum(w * v for w, v in parts) / tw

    item_sc: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = defaultdict(list)
    asr_x_by_tk: Dict[str, List[float]] = defaultdict(list)
    asr_y_by_tk: Dict[str, List[float]] = defaultdict(list)
    c1_qmg_fit, c1_act_fit = [], []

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
            fn = c["filename"]
            hsim = _hepta_raw_sim(fn, tk)
            if not math.isnan(sc):
                item_sc[(inst, tk, txt)].append((sc, s_abil))
                asr_x_by_tk[tk].append(hsim)
                asr_y_by_tk[tk].append(sc)
                if sc >= 0.5:
                    ql = qllm_map.get(fn)
                    af = audio_map.get(fn)
                    if ql is not None:
                        c1_qmg_fit.append(max(-12.0, min(12.0, ql["qllm_logit_margin"])))
                    if af is not None:
                        c1_act_fit.append(math.log1p(min(af["active_speech_sec"], 6.0)))

    qmg_mu = float(np.mean(c1_qmg_fit)) if c1_qmg_fit else 0.0
    qmg_sd = max(float(np.std(c1_qmg_fit)) if c1_qmg_fit else 3.0, 0.5)
    act_mu = float(np.mean(c1_act_fit)) if c1_act_fit else 0.6
    act_sd = max(float(np.std(c1_act_fit)) if c1_act_fit else 0.3, 0.08)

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
        prior_prec = 1.0 / (1.45 * 1.45)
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
                math.nan if math.isnan(v) else max(-2.9, min(2.9, (v - inst_stats[(inst, col)][0]) / inst_stats[(inst, col)][1]))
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
            hard_c1_qmg, all_c1_qmg, all_c1_act = [], [], []
            uniq_scores_all = []

            for tk in tasks:
                oc_t, d_admin = [], []
                sl, ic = cal_line[tk]
                # Deduplicate multi-form clips by prompt text within task
                by_txt: Dict[str, List[Dict[str, str]]] = defaultdict(list)
                for c in sclips:
                    if c.get("task") == tk:
                        by_txt[(c.get("expected_text") or "").strip()].append(c)

                for txt, clist in by_txt.items():
                    key = (inst, tk, txt)
                    a_j, b_j = irt_params.get(key, (0.9, 0.0))
                    if key in raw_diff:
                        d_admin.append(raw_diff[key])

                    scs_v = [_safe_float(c.get("item_score", "")) for c in clist if not math.isnan(_safe_float(c.get("item_score", "")))]
                    hsims = [_hepta_raw_sim(c["filename"], tk) for c in clist]
                    hsim = float(np.mean(hsims))
                    asr_p = float(np.clip(sl * hsim + ic, 0.0, 1.0))

                    if scs_v:
                        sc = float(np.mean(scs_v))
                        uniq_scores_all.append(sc)
                        obs_bin_all.append((sc, a_j, b_j))
                        w_asr = 0.44 if tk == "sentence_repetition" else 0.36
                        y_cont = (1.0 - w_asr) * sc + w_asr * asr_p
                        oc_t.append((y_cont, a_j, b_j))
                        obs_cont_all.append((y_cont, a_j, b_j))
                        if sc <= 0.01:
                            c0_sims.append(hsim)
                        if b_j >= 0.30:
                            hard_acc.append(sc)
                        elif b_j <= -0.65:
                            basal_acc.append(sc)
                        if sc >= 0.5:
                            q_vals = [max(-12.0, min(12.0, qllm_map[c["filename"]]["qllm_logit_margin"])) for c in clist if c["filename"] in qllm_map]
                            a_vals = [math.log1p(min(audio_map[c["filename"]]["active_speech_sec"], 6.0)) for c in clist if c["filename"] in audio_map]
                            if q_vals:
                                qm_v = float(np.mean(q_vals))
                                all_c1_qmg.append(qm_v)
                                if b_j >= 0.15:
                                    hard_c1_qmg.append(qm_v)
                            if a_vals:
                                all_c1_act.append(float(np.mean(a_vals)))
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

            # Early-Reader Screener Ceiling Automaticity & Pre-Reader Floor Convexity Basis!
            rg_anchor = rg_mean if not math.isnan(rg_mean) else (th_cont if not math.isnan(th_cont) else 0.0)
            ceil_hinge = max(0.0, rg_anchor - 0.50) ** 1.4
            floor_hinge = -(max(0.0, -0.75 - rg_anchor) ** 1.4)
            u_acc = float(np.mean(uniq_scores_all)) if uniq_scores_all else 0.5
            z_qmg_c1 = max(-2.5, min(2.5, ((float(np.mean(all_c1_qmg)) - qmg_mu) / qmg_sd))) if all_c1_qmg else 0.0
            z_act_c1 = max(-2.5, min(2.5, ((float(np.mean(all_c1_act)) - act_mu) / act_sd))) if all_c1_act else 0.0
            ceil_x_auto = max(0.0, u_acc - 0.70) * (0.65 * z_qmg_c1 - 0.35 * z_act_c1 + 0.50 * max(0.0, rg_anchor))
            hard_qmg_val = float(np.mean(hard_c1_qmg)) if hard_c1_qmg else (float(np.mean(all_c1_qmg)) if all_c1_qmg else math.nan)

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
                ceil_hinge, floor_hinge, ceil_x_auto, hard_qmg_val,
            ])
        outs.append(np.asarray(rows, dtype=np.float64))
    return outs


def compute_hepta_cat_item_residuals(
    fit_st: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    pask_map: Dict[str, Dict[str, float]],
    wh_map: Dict[str, Dict[str, float]],
    para_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
    audio_map: Dict[str, Dict[str, float]],
    pw_map: Dict[str, Dict[str, float]],
    qllm_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Eliminates CAT item-difficulty Simpson's Paradox across ALL 7 speech streams (including `Qwen3-ASR-1.7B`
    `qllm_logit_margin`, `qllm_nll_mean`, `qllm_tok_acc`, and `pasketti-word` `pword_mono_sim`) by subtracting
    fold-internal Empirical-Bayes `(instrument, task, expected_text, score_bin)` item baselines!
    """
    by_item: Dict[Tuple[str, str, str, int], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    by_task: Dict[Tuple[str, str, int], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    def _cm(fn: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        pm = pask_map.get(fn)
        wh = wh_map.get(fn)
        pa = para_map.get(fn)
        rm = rhy_map.get(fn)
        af = audio_map.get(fn)
        pw = pw_map.get(fn)
        ql = qllm_map.get(fn)
        if pm and pm.get("pask_non_empty", 0.0) > 0.5:
            out["psim"] = pm["pask_window_sim"]
            out["pblank"] = pm["pask_blank_ratio"]
        if pa:
            out["f0iqr"] = pa["f0_child_iqr"]
            if pa.get("hub_non_empty", 1.0) > 0.5:
                out["hgsim"] = pa["hub_gsim"]
                out["hnll"] = pa["hub_ctc_nll"]
        if wh:
            out["wnll"] = min(wh["whisp_nll_mean"], 12.0)
            out["wacc"] = wh["whisp_top1_acc"]
        if rm:
            out["dmfcc"] = rm["dmfcc_vel_mean"]
        if af:
            out["act"] = min(af["active_speech_sec"], 6.0)
        if pw:
            out["pwmono"] = pw["pword_mono_sim"]
        if ql:
            out["qmg"] = max(-14.0, min(14.0, ql["qllm_logit_margin"]))
            out["qnll"] = max(0.0, min(14.0, ql["qllm_nll_mean"]))
            out["qacc"] = ql["qllm_tok_acc"]
        return out

    for s in fit_st:
        inst = s.get("instrument", "wj4")
        for c in clips_by_subj.get(s["subject_id"], []):
            sc = _safe_float(c.get("item_score", ""))
            if math.isnan(sc):
                continue
            sbin = 1 if sc >= 0.5 else 0
            tk = c.get("task", "")
            txt = (c.get("expected_text") or "").strip()
            for k, v in _cm(c["filename"]).items():
                if not math.isnan(v):
                    by_item[(inst, tk, txt, sbin)][k].append(v)
                    by_task[(inst, tk, sbin)][k].append(v)

    t_prior = {
        (inst, tk, sbin, k): float(np.mean(vs))
        for (inst, tk, sbin), md in by_task.items()
        for k, vs in md.items() if vs
    }
    eb_base = {}
    shrink = 7.0
    for (inst, tk, txt, sbin), md in by_item.items():
        for k, vs in md.items():
            pr = t_prior.get((inst, tk, sbin, k), 0.0)
            n = len(vs)
            eb_base[(inst, tk, txt, sbin, k)] = (n * float(np.mean(vs)) + shrink * pr) / (n + shrink)

    outs = []
    for st_list in eval_lists:
        rows = []
        for s in st_list:
            inst = s.get("instrument", "wj4")
            acc: Dict[str, List[float]] = defaultdict(list)
            for c in clips_by_subj.get(s["subject_id"], []):
                sc = _safe_float(c.get("item_score", ""))
                if math.isnan(sc):
                    continue
                sbin = 1 if sc >= 0.5 else 0
                tk = c.get("task", "")
                txt = (c.get("expected_text") or "").strip()
                for k, v in _cm(c["filename"]).items():
                    if math.isnan(v):
                        continue
                    b = eb_base.get((inst, tk, txt, sbin, k), t_prior.get((inst, tk, sbin, k), 0.0))
                    r = v - b
                    acc[f"{k}_all"].append(r)
                    acc[f"{k}_c{sbin}"].append(r)

            def _m(k: str) -> float:
                return float(np.mean(acc[k])) if acc.get(k) else math.nan

            rows.append([
                _m("hgsim_all"), _m("hgsim_c1"), _m("hgsim_c0"),
                _m("psim_all"), _m("psim_c1"), _m("psim_c0"),
                _m("pblank_c0"), _m("hnll_all"),
                _m("wnll_all"), _m("wnll_c0"), _m("wacc_c0"),
                _m("f0iqr_all"), _m("f0iqr_c0"),
                _m("dmfcc_all"), _m("dmfcc_c0"),
                _m("act_c1"),
                _m("pwmono_all"), _m("pwmono_c0"),
                _m("qmg_all"), _m("qmg_c1"), _m("qmg_c0"),
                _m("qnll_all"), _m("qnll_c0"), _m("qacc_c0"),
            ])
        outs.append(np.asarray(rows, dtype=np.float64))
    return outs


def audit_within_school_and_outliers(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    col_names: List[str],
    y: np.ndarray,
    v12b_oof: np.ndarray,
    schools: np.ndarray,
) -> List[Dict[str, object]]:
    """
    Computes per-column:
      - `r_y`: overall Pearson r with `outcome_score`
      - `r_res`: Pearson r with `y - v12b_oof` (`0.3811` Public LB residual!)
      - `pos_schools` / `neg_schools` / `valid_schools`: within-school correlation sign consistency!
      - `max_te_z_raw` vs `max_te_z_win`: test-set max |z-score| before & after `FoldQuantileWinsorizer`!
    """
    resid = y - v12b_oof
    win = FoldQuantileWinsorizer().fit(X_tr)
    X_tr_w = win.transform(X_tr)
    X_te_w = win.transform(X_te)

    uniq_sch = sorted({str(s) for s in schools})
    report: List[Dict[str, object]] = []
    for j, nm in enumerate(col_names):
        c_tr = X_tr[:, j]
        c_te = X_te[:, j]
        m = ~np.isnan(c_tr)
        if int(m.sum()) < 20 or float(np.std(c_tr[m])) < 1e-8:
            continue
        r_y = float(np.corrcoef(c_tr[m], y[m])[0, 1])
        r_res = float(np.corrcoef(c_tr[m], resid[m])[0, 1])

        pos_s, neg_s, tot_s = 0, 0, 0
        for sc_id in uniq_sch:
            ms = m & (schools == sc_id)
            if int(ms.sum()) >= 8 and float(np.std(c_tr[ms])) > 1e-8 and float(np.std(y[ms])) > 1e-8:
                tot_s += 1
                rs = float(np.corrcoef(c_tr[ms], y[ms])[0, 1])
                if rs > 0.0:
                    pos_s += 1
                elif rs < 0.0:
                    neg_s += 1

        mu_raw, sd_raw = float(np.mean(c_tr[m])), max(float(np.std(c_tr[m])), 1e-8)
        m_te = ~np.isnan(c_te)
        max_z_raw = float(np.max(np.abs((c_te[m_te] - mu_raw) / sd_raw))) if np.any(m_te) else 0.0

        cw_tr = X_tr_w[:, j]
        cw_te = X_te_w[:, j]
        mu_w, sd_w = float(np.mean(cw_tr[m])), max(float(np.std(cw_tr[m])), 1e-8)
        max_z_win = float(np.max(np.abs((cw_te[m_te] - mu_w) / sd_w))) if np.any(m_te) else 0.0

        report.append({
            "name": nm,
            "r_y": r_y,
            "r_res": r_res,
            "pos_schools": pos_s,
            "neg_schools": neg_s,
            "tot_schools": tot_s,
            "sign_consistency": max(pos_s, neg_s) / float(max(tot_s, 1)),
            "max_te_z_raw": max_z_raw,
            "max_te_z_win": max_z_win,
        })
    return report
