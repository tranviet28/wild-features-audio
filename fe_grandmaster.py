"""
Grandmaster Tabular + Stopping-Rule + Band-Limited Audio + Regime-Aware Pipeline
(100% strictly zero test leakage: all IRT stats, SVD, scalers fit ONLY inside train folds!).
Evaluates exact Repeated 5-Fold CV (same as DrivenData blog benchmark = 0.193)
AND 5-Fold GroupKFold by school_id, ready to fuse with GPU Pasketti/Wav2Vec2 features!
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import eng_to_ipa
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNetCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVR


def _safe_float(val: str) -> float:
    if val is None or val == "" or val.lower() == "nan":
        return math.nan
    try:
        return float(val)
    except ValueError:
        return math.nan


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_syllables_approx(text: str) -> int:
    import re
    words = re.findall(r"[a-zA-Z]+", text.lower())
    total = 0
    for w in words:
        groups = re.findall(r"[aeiouy]+", w)
        s = len(groups)
        if w.endswith("e") and not w.endswith("le") and s > 1:
            s -= 1
        total += max(1, s)
    return max(1, total)


def build_intrinsic_features(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    asr_map: Optional[Dict[str, Dict[str, float]]],
    ipa_len_map: Dict[str, int],
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts strictly per-student intrinsic features (zero cross-student statistics,
    so zero train/test leakage across folds!).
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

        valid_thetas = [x for x in (bt, dt, st) if not math.isnan(x)]
        t_mean = float(np.mean(valid_thetas)) if valid_thetas else math.nan
        # Phonological composite (blending + deletion carry ~2x weight of sentence_repetition)
        phono_thetas = [x for x in (bt, dt) if not math.isnan(x)]
        phono_mean = float(np.mean(phono_thetas)) if phono_thetas else t_mean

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
        f["theta_min"] = float(np.min(valid_thetas)) if valid_thetas else math.nan
        f["theta_max"] = float(np.max(valid_thetas)) if valid_thetas else math.nan
        f["theta_spread"] = (f["theta_max"] - f["theta_min"]) if len(valid_thetas) >= 2 else 0.0

        # Non-linear & regime-interaction terms (crucial because ktea3 has larger variance & 74% missing dt)
        f["phono_sq"] = (phono_mean * abs(phono_mean)) if not math.isnan(phono_mean) else math.nan
        f["bt_sq"] = (bt * abs(bt)) if not math.isnan(bt) else math.nan
        f["ktea3_x_bt"] = is_ktea3 * bt if not math.isnan(bt) else 0.0
        f["ktea3_x_st"] = is_ktea3 * st if not math.isnan(st) else 0.0
        f["ktea3_x_phono"] = is_ktea3 * phono_mean if not math.isnan(phono_mean) else 0.0
        f["wj4_x_dt"] = is_wj4 * dt if not math.isnan(dt) else 0.0
        f["wj4_x_bt"] = is_wj4 * bt if not math.isnan(bt) else 0.0
        f["ktea3_no_dt"] = is_ktea3 * (1.0 - has_dt)

        sclips = clips_by_subj.get(sid, [])
        f["total_clips"] = float(len(sclips))
        f["log_total_clips"] = math.log1p(len(sclips))

        # Global clip aggregates (band-safe acoustic features independent of 11kHz vs 16kHz!)
        all_sc = []
        all_dur = []
        corr_syl_per_sec = []
        corr_ipa_per_sec = []
        max_corr_words = 0.0
        max_corr_ipa = 0.0
        instant_giveups = 0
        engaged_incorrect = 0
        fast_auto_correct = 0
        trail_sil, int_pause_corr, active_corr, bursts_all, snr_all, low_mid_ratio = [], [], [], [], [], []

        for c in sclips:
            sc = _safe_float(c.get("item_score", ""))
            dur = _safe_float(c.get("duration_sec", ""))
            txt = (c.get("expected_text") or "").strip()
            n_words = len(txt.split()) if txt else 1
            n_ipa = ipa_len_map.get(txt, max(len(txt), 1))
            n_syl = count_syllables_approx(txt) if txt else 1
            af = audio_map.get(c["filename"])

            if not math.isnan(sc):
                all_sc.append(sc)
                if sc <= 0.01:
                    act_s = af["active_speech_sec"] if af else (dur if not math.isnan(dur) else 1.0)
                    if act_s < 0.18 or (not math.isnan(dur) and dur < 0.80):
                        instant_giveups += 1
                    elif act_s >= 0.35:
                        engaged_incorrect += 1
                elif sc >= 0.99 and not math.isnan(dur):
                    if dur / max(n_syl, 1) < 0.75:
                        fast_auto_correct += 1
            if not math.isnan(dur) and dur > 0:
                all_dur.append(dur)
            if af:
                trail_sil.append(af["trailing_silence_sec"])
                bursts_all.append(af["num_bursts"])
                snr_all.append(af["snr_db"])
                # Band-safe ratio (<2000Hz only, unaffected by 5.5kHz Nyquist cutoff!)
                denom = af["low_energy_ratio"] + af["mid_energy_ratio"] + 1e-6
                low_mid_ratio.append(af["mid_energy_ratio"] / denom)
                act = max(af["active_speech_sec"], 0.08)
                if not math.isnan(sc) and sc >= 0.99:
                    int_pause_corr.append(af["internal_pause_ratio"])
                    active_corr.append(af["active_speech_sec"])
                    corr_syl_per_sec.append(n_syl / act)
                    corr_ipa_per_sec.append(n_ipa / act)
                    if n_words > max_corr_words:
                        max_corr_words = float(n_words)
                    if n_ipa > max_corr_ipa:
                        max_corr_ipa = float(n_ipa)

        n_scored = max(len(all_sc), 1)
        f["all_score_mean"] = float(np.mean(all_sc)) if all_sc else math.nan
        f["all_score_sum"] = float(np.sum(all_sc)) if all_sc else 0.0
        f["unscored_clips"] = float(len(sclips) - len(all_sc))
        f["instant_giveup_rate"] = instant_giveups / n_scored
        f["engaged_incorrect_rate"] = engaged_incorrect / n_scored
        f["fast_auto_correct_rate"] = fast_auto_correct / n_scored
        f["max_corr_words"] = max_corr_words
        f["max_corr_ipa"] = max_corr_ipa
        f["corr_syl_per_sec_med"] = float(np.median(corr_syl_per_sec)) if corr_syl_per_sec else math.nan
        f["corr_ipa_per_sec_med"] = float(np.median(corr_ipa_per_sec)) if corr_ipa_per_sec else math.nan
        f["aud_trail_sil_mean"] = float(np.mean(trail_sil)) if trail_sil else math.nan
        f["aud_int_pause_corr"] = float(np.mean(int_pause_corr)) if int_pause_corr else math.nan
        f["aud_active_corr"] = float(np.mean(active_corr)) if active_corr else math.nan
        f["aud_bursts_mean"] = float(np.mean(bursts_all)) if bursts_all else math.nan
        f["aud_snr_mean"] = float(np.mean(snr_all)) if snr_all else math.nan
        f["aud_mid_band_share"] = float(np.mean(low_mid_ratio)) if low_mid_ratio else math.nan

        # Per-task stopping-rule & fluency summaries
        for tk in tasks:
            tc = [c for c in sclips if c.get("task") == tk]
            tsc = [_safe_float(c.get("item_score", "")) for c in tc]
            tsc_valid = [x for x in tsc if not math.isnan(x)]
            tdur = [_safe_float(c.get("duration_sec", "")) for c in tc]
            tdur_valid = [x for x in tdur if not math.isnan(x) and x > 0]

            f[f"{tk}_n_clips"] = float(len(tc))
            f[f"{tk}_log_n_clips"] = math.log1p(len(tc))
            f[f"{tk}_n_correct"] = float(np.sum(tsc_valid)) if tsc_valid else 0.0
            f[f"{tk}_pct_correct"] = float(np.mean(tsc_valid)) if tsc_valid else math.nan
            f[f"{tk}_dur_med"] = float(np.median(tdur_valid)) if tdur_valid else math.nan

            # ASR features (if available from GPU Pasketti/Wav2Vec2 pass)
            if asr_map is not None:
                sim_all, sim_corr, sim_incorr = [], [], []
                win_all, win_corr, win_incorr = [], [], []
                conf_all, disfl_all, ph_rate = [], [], []
                for c in tc:
                    ar = asr_map.get(c["filename"])
                    if not ar:
                        continue
                    sc = _safe_float(c.get("item_score", ""))
                    if ar["non_empty"] > 0.5:
                        sim_all.append(ar["global_sim"])
                        win_all.append(ar["window_sim"])
                        conf_all.append(ar["ctc_conf"])
                        disfl_all.append(ar["disfluency_ratio"])
                        ph_rate.append(ar["phonemes_per_sec"])
                        if not math.isnan(sc):
                            if sc >= 0.99:
                                sim_corr.append(ar["global_sim"])
                                win_corr.append(ar["window_sim"])
                            elif sc <= 0.01:
                                sim_incorr.append(ar["global_sim"])
                                win_incorr.append(ar["window_sim"])
                f[f"{tk}_asr_sim_all"] = float(np.mean(sim_all)) if sim_all else math.nan
                f[f"{tk}_asr_win_all"] = float(np.mean(win_all)) if win_all else math.nan
                f[f"{tk}_asr_win_corr"] = float(np.mean(win_corr)) if win_corr else math.nan
                f[f"{tk}_asr_win_incorr"] = float(np.mean(win_incorr)) if win_incorr else math.nan
                f[f"{tk}_asr_conf"] = float(np.mean(conf_all)) if conf_all else math.nan
                f[f"{tk}_asr_disfl"] = float(np.mean(disfl_all)) if disfl_all else math.nan
                f[f"{tk}_asr_ph_rate"] = float(np.median(ph_rate)) if ph_rate else math.nan

        if not feat_names:
            feat_names = sorted(f.keys())
        rows.append([f[k] for k in feat_names])

    return np.asarray(rows, dtype=np.float64), feat_names


def compute_fold_irt_features(
    fit_students: List[Dict[str, str]],
    eval_students_list: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    audio_map: Dict[str, Dict[str, float]],
    asr_map: Optional[Dict[str, Dict[str, float]]],
) -> List[np.ndarray]:
    """
    Computes item-difficulty, ceiling difficulty, basal error rate, item-normalized
    latency z-scores, and Student x Item SVD STRICTLY fit on `fit_students` ONLY!
    Zero test-set leakage!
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
                logdur_by_item[key].append(math.log1p(dur))
            if af:
                onset_by_item[key].append(af["speech_onset_sec"])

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

    # Fit cross-task Ridge imputers for missing bt / dt / st strictly on `fit_students`!
    def _theta_aux_row(s: Dict[str, str]) -> Tuple[float, float, float, List[float]]:
        bt = _safe_float(s.get("blending_theta", ""))
        dt = _safe_float(s.get("deletion_theta", ""))
        st = _safe_float(s.get("sentence_repetition_theta", ""))
        sclips = clips_by_subj.get(s["subject_id"], [])
        is_wj4 = 1.0 if s.get("instrument") == "wj4" else 0.0
        aux = [is_wj4, math.log1p(len(sclips))]
        for tk in ("blending", "deletion", "sentence_repetition"):
            tc = [_safe_float(c.get("item_score", "")) for c in sclips if c.get("task") == tk]
            tc = [x for x in tc if not math.isnan(x)]
            aux.extend([float(len(tc)), float(np.mean(tc)) if tc else 0.0, float(np.sum(tc)) if tc else 0.0])
        return bt, dt, st, aux

    fit_parsed = [_theta_aux_row(s) for s in fit_students]
    # Train cross-task Ridge predicting missing dt from (bt, st, aux)
    dt_X, dt_y = [], []
    bt_X, bt_y = [], []
    st_X, st_y = [], []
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

    # Compute item-ability discrimination (point-biserial correlation with student mean theta on fit_students)
    item_pairs: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for bt, dt, st, _ in []:
        pass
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
            bt, dt, st, aux = _theta_aux_row(s)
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
            resids, disc_resids, diff_w, dz_all, dz_corr, on_z_corr = [], [], [], [], [], []
            corr_diffs, easy_errs = [], []
            task_ceil = {}
            for tk in ("blending", "deletion", "sentence_repetition"):
                tc_diffs = []
                for c in sclips:
                    if c.get("task") != tk:
                        continue
                    key = (tk, (c.get("expected_text") or "").strip())
                    ist = item_stats.get(key)
                    sc = _safe_float(c.get("item_score", ""))
                    if ist and not math.isnan(sc) and sc >= 0.99:
                        tc_diffs.append(ist["diff"])
                task_ceil[tk] = float(np.percentile(tc_diffs, 90)) if tc_diffs else math.nan

            for c in sclips:
                key = (c.get("task", ""), (c.get("expected_text") or "").strip())
                ist = item_stats.get(key)
                if not ist:
                    continue
                sc = _safe_float(c.get("item_score", ""))
                dur = _safe_float(c.get("duration_sec", ""))
                af = audio_map.get(c["filename"])
                a_j = item_disc.get(key, 0.5)
                if not math.isnan(sc):
                    r = sc - ist["mean_score"]
                    resids.append(r)
                    disc_resids.append(a_j * r)
                    diff_w.append(sc * a_j * (0.2 + ist["diff"]))
                    if sc >= 0.99:
                        corr_diffs.append(ist["diff"])
                    elif ist["diff"] <= 0.25:
                        easy_errs.append(1.0)
                    if ist["diff"] <= 0.25 and sc >= 0.99:
                        easy_errs.append(0.0)
                    if key in item_idx:
                        rmat[ri, item_idx[key]] = a_j * r
                if not math.isnan(dur) and dur > 0:
                    dz = max(-4.0, min(4.0, (math.log1p(dur) - ist["mean_ld"]) / ist["std_ld"]))
                    dz_all.append(dz)
                    if key in item_idx:
                        dmat[ri, item_idx[key]] = dz
                    if not math.isnan(sc) and sc >= 0.99:
                        dz_corr.append(dz)
                        if af:
                            oz = max(-4.0, min(4.0, (af["speech_onset_sec"] - ist["mean_on"]) / ist["std_on"]))
                            on_z_corr.append(oz)

            disc_mean = float(np.mean(disc_resids)) if disc_resids else 0.0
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
                float(np.sum(disc_resids)) if disc_resids else 0.0,
                float(np.sum(diff_w)) if diff_w else 0.0,
                float(np.max(corr_diffs)) if corr_diffs else 0.0,
                float(np.percentile(corr_diffs, 85)) if corr_diffs else 0.0,
                float(np.mean(easy_errs)) if easy_errs else 0.0,
                float(np.mean(dz_all)) if dz_all else math.nan,
                dz_c_mean,
                float(np.mean(on_z_corr)) if on_z_corr else math.nan,
                task_ceil["blending"],
                task_ceil["deletion"],
                task_ceil["sentence_repetition"],
            ])
        return np.asarray(tab, dtype=np.float64), rmat, dmat

    fit_tab, fit_rmat, fit_dmat = _extract_raw(fit_students)
    svd_r = TruncatedSVD(n_components=6, random_state=42).fit(fit_rmat)
    svd_d = TruncatedSVD(n_components=4, random_state=42).fit(fit_dmat)

    outputs = []
    for st_list in eval_students_list:
        t, rm, dm = _extract_raw(st_list)
        outputs.append(np.hstack([t, svd_r.transform(rm), svd_d.transform(dm)]))
    return outputs
