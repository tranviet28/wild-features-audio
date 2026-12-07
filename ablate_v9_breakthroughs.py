"""
Clean Zero-Leakage Ablation Benchmark for v9 Top-15 Algorithmic Upgrades.
Evaluates M1..M6 strictly on 5-Fold GroupKFold (unseen schools) and 5x5-RepeatedKFold
against v8 (`GroupKFold = 0.20869`, `5x5-RKF = 0.25508`).
"""
from __future__ import annotations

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
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from train_v6_surgical import build_surgical_student_table
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners


def build_top8_whisper_biomarkers(
    students: List[Dict[str, str]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    wh_map: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """Extracts the Top-8 empirically verified orthogonal Whisper Teacher-Forced biomarkers."""
    rows = []
    for s in students:
        sclips = clips_by_subj.get(s["subject_id"], [])
        nll_sum_ph, nll_c0, pmin_ph, acc_c0 = [], [], [], []
        acc_all, eot_all, cprob_all, sent_recall = [], [], [], []
        for c in sclips:
            wm = wh_map.get(c["filename"])
            if not wm:
                continue
            sc = _safe_float(c.get("item_score", ""))
            tk = c.get("task", "")
            acc_all.append(wm["whisp_top1_acc"])
            eot_all.append(wm["whisp_eot_prob"])
            cprob_all.append(wm["whisp_content_prob"])
            if tk in ("blending", "deletion"):
                nll_sum_ph.append(wm["whisp_nll_sum"])
                pmin_ph.append(wm["whisp_prob_min"])
            elif tk == "sentence_repetition":
                sent_recall.append(0.5 * wm["whisp_prob_mean"] + 0.5 * wm["whisp_top1_acc"])
            if not math.isnan(sc) and sc <= 0.01:
                nll_c0.append(wm["whisp_nll_mean"])
                acc_c0.append(wm["whisp_top1_acc"])

        def _m(a: List[float]) -> float:
            return float(np.mean(a)) if a else math.nan

        rows.append([
            _m(nll_sum_ph), _m(nll_c0), _m(pmin_ph), _m(acc_c0),
            _m(acc_all), _m(eot_all), _m(cprob_all), _m(sent_recall),
        ])
    return np.asarray(rows, dtype=np.float64)


def build_whisper_dec_manifold(
    sids: List[str],
    wh_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Prompt-Cross-Attended Whisper Decoder L12 + SentRep Enc-L12 (5 x 768 = 3840d)."""
    rows = []
    for sid in sids:
        et, ct, es, cs = wh_by_sid[sid]
        wt = ct[:, None] / max(float(np.sum(ct)), 1.0)
        g_dl12 = (et[:, 2, :] * wt).sum(axis=0).copy()
        g_el12 = (et[:, 1, :] * wt).sum(axis=0).copy()
        s_dl12 = et[2, 2, :].copy() if ct[2] > 0 else g_dl12.copy()
        s_el12 = et[2, 1, :].copy() if ct[2] > 0 else g_el12.copy()
        c0_dl12 = es[0, 2, :].copy() if cs[0] > 0 else g_dl12.copy()

        def _n(v):
            return v / max(float(np.linalg.norm(v)), 1e-8)

        rows.append(np.concatenate([_n(g_dl12), _n(s_dl12), _n(c0_dl12), 0.7 * _n(s_el12), 0.5 * _n(g_el12)]))
    return np.asarray(rows, dtype=np.float64)


def fit_apply_tri_asr_and_startpoint_psychometrics(
    fit_students: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    w2v_map: Dict[str, Dict[str, float]],
    pask_map: Dict[str, Dict[str, float]],
    wh_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Upgrades Dual-ASR 2PL-IRT to Tri-ASR Continuous Partial-Credit 2PL-IRT
    (incorporating Whisper Word-Recall on `sentence_repetition`!)
    AND adds Zero-Leakage Administered-Difficulty Start-Point Calibration (`r = -0.415` on KTEA3 deletion!).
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

    def _tri_raw_sim(fn: str, tk: str) -> float:
        pm = pask_map.get(fn)
        wm = w2v_map.get(fn)
        wh = wh_map.get(fn)
        p_ok = pm is not None and pm["pask_non_empty"] > 0.5
        w_ok = wm is not None and wm["non_empty"] > 0.5
        p_s = (0.65 * pm["pask_window_sim"] + 0.35 * pm["pask_skel_sim"]) if p_ok else math.nan
        w_s = (0.60 * wm["window_sim"] + 0.40 * wm["phonetic_sim"]) if w_ok else math.nan
        wh_s = (0.55 * wh["whisp_prob_mean"] + 0.45 * wh["whisp_top1_acc"]) if wh is not None else math.nan

        if tk == "sentence_repetition":
            # Whisper word-level recall shines on 8-14 word sentences!
            parts = []
            if not math.isnan(p_s):
                parts.append((0.46, p_s))
            if not math.isnan(wh_s):
                parts.append((0.39, wh_s))
            if not math.isnan(w_s):
                parts.append((0.15, w_s))
        else:
            parts = []
            if not math.isnan(p_s):
                parts.append((0.60, p_s))
            if not math.isnan(w_s):
                parts.append((0.28, w_s))
            if not math.isnan(wh_s):
                parts.append((0.12, wh_s))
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
            tsim = _tri_raw_sim(c["filename"], tk)
            if not math.isnan(sc):
                item_sc[(inst, tk, txt)].append((sc, s_abil))
                asr_x_by_tk[tk].append(tsim)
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
            tk_cont = {}
            tk_admin_diff = {}
            unscored_preds, c0_sims, hard_acc, basal_acc = [], [], [], []

            for tk in tasks:
                oc_t = []
                d_admin = []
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
                    tsim = _tri_raw_sim(c["filename"], tk)
                    asr_p = float(np.clip(sl * tsim + ic, 0.0, 1.0))

                    if not math.isnan(sc):
                        obs_bin_all.append((sc, a_j, b_j))
                        # Higher partial-credit weight (0.40) on sentence_repetition where binary 0/1 masks 10/11 word recall!
                        w_asr = 0.40 if tk == "sentence_repetition" else 0.32
                        y_cont = (1.0 - w_asr) * sc + w_asr * asr_p
                        oc_t.append((y_cont, a_j, b_j))
                        obs_cont_all.append((y_cont, a_j, b_j))
                        if sc <= 0.01:
                            c0_sims.append(tsim)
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

            # Administered difficulty calibration (captures r = -0.415 KTEA3 deletion start-point & WJ4 blending ceiling!)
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


def fit_apply_latent_dt_imputer(
    cal_list: List[np.ndarray],
    p8_list: List[np.ndarray],
    wh8_list: List[np.ndarray],
    eaud_list: List[np.ndarray],
    is_wj4_list: List[np.ndarray],
) -> List[np.ndarray]:
    """
    Fits a Cross-Modal Phonological Imputer STRICTLY on fold-training students who HAVE `rg_dt` (cal[:, 1]),
    predicting `rg_dt` from `[is_wj4, rg_bt, rg_st, th_cont, tk_blending, tk_sent, Top8_Pasketti, Top8_Whisper, e_audio]`!
    Returns 3 ultra-high-signal columns per split: `[rg_dt_completed, rg_dt_pred_all, rg_phono_completed]`.
    """
    def _mk_predictors(cal, p8, wh8, eaud, iwj):
        # Exclude any deletion-specific columns so predictors exist identically for `ktea3_NO_dt`!
        return np.column_stack([
            iwj,
            cal[:, 0],   # rg_bt
            cal[:, 2],   # rg_st
            cal[:, 17],  # th_cont
            cal[:, 19],  # tk_cont_blending
            cal[:, 21],  # tk_cont_sentence_rep
            p8,
            wh8,
            eaud,
        ])

    U_tr = _mk_predictors(cal_list[0], p8_list[0], wh8_list[0], eaud_list[0], is_wj4_list[0])
    target_dt_tr = cal_list[0][:, 1]  # rg_dt
    has_mask = ~np.isnan(target_dt_tr)

    imp_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", RidgeCV(alphas=np.logspace(0.0, 3.5, 30))),
    ]).fit(U_tr[has_mask], target_dt_tr[has_mask])

    outs = []
    for cal, p8, wh8, eaud, iwj in zip(cal_list, p8_list, wh8_list, eaud_list, is_wj4_list):
        U = _mk_predictors(cal, p8, wh8, eaud, iwj)
        dt_pred = imp_pipe.predict(U)
        obs_dt = cal[:, 1]
        dt_comp = np.where(np.isnan(obs_dt), dt_pred, obs_dt)
        obs_bt = cal[:, 0]
        bt_comp = np.where(np.isnan(obs_bt), dt_comp, obs_bt)
        phono_comp = 0.52 * bt_comp + 0.48 * dt_comp
        outs.append(np.column_stack([dt_comp, dt_pred, phono_comp]))
    return outs


def clean_audio_fold(
    E_tr_fold: np.ndarray,
    E_eval_list: List[np.ndarray],
    P_tr_fold: np.ndarray,
    P_eval_list: List[np.ndarray],
    dom_tr_fold: np.ndarray,
    dom_eval_list: List[np.ndarray],
    gamma: float = 40.0,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    Mw = np.linalg.solve(P_tr_fold.T @ P_tr_fold + gamma * np.eye(P_tr_fold.shape[1]), P_tr_fold.T @ E_tr_fold)
    Xtr = E_tr_fold - P_tr_fold @ Mw
    eval_clean = [E_ev - P_ev @ Mw for E_ev, P_ev in zip(E_eval_list, P_eval_list)]

    gm = Xtr.mean(axis=0)
    dmeans = {}
    for d in np.unique(dom_tr_fold):
        m = dom_tr_fold == d
        nd = int(np.sum(m))
        dmeans[d] = (nd * Xtr[m].mean(axis=0) + 10.0 * gm) / (nd + 10.0)
        Xtr[m] -= dmeans[d]

    for Xev, dev in zip(eval_clean, dom_eval_list):
        for d in np.unique(dev):
            Xev[dev == d] -= dmeans.get(d, gm)
    return Xtr, eval_clean


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")
    y_map = {r["subject_id"]: float(r["outcome_score"]) for r in load_csv(data_dir / "train_labels.csv")}
    y = np.array([y_map[s["subject_id"]] for s in tr_s], dtype=np.float64)
    groups = np.array([s["school_id"] for s in tr_s])
    tr_sids = [s["subject_id"] for s in tr_s]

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

    X_v6, _ = build_surgical_student_table(tr_s, c_by_s, amap, wmap, rmap, ipa_len)
    X_p8 = build_top8_pasketti_biomarkers(tr_s, c_by_s, pmap)
    X_wh8 = build_top8_whisper_biomarkers(tr_s, c_by_s, whmap)
    _, E_dual = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    E_wdec = build_whisper_dec_manifold(tr_sids, wh_by_sid)

    vocab_prompts = sorted({(c["task"], (c.get("expected_text") or "").strip()) for c in tr_c + te_c})
    pr_idx = {p: i for i, p in enumerate(vocab_prompts)}
    P_tr = np.zeros((len(tr_s), len(vocab_prompts)), dtype=np.float64)
    for i, s in enumerate(tr_s):
        cs = c_by_s[s["subject_id"]]
        for c in cs:
            P_tr[i, pr_idx[(c["task"], (c.get("expected_text") or "").strip())]] += 1.0 / max(len(cs), 1)
    dom_tr = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in tr_s])
    is_wj4 = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in tr_s])

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))
    learners = make_learners()

    def run_v9_candidates(splits, is_grouped: bool) -> Dict[str, np.ndarray]:
        heads = [
            "h_audio_dual_clean", "h_audio_wdec_clean",
            "h_tri_core_bayes", "h_tri_core_log_bayes",
            "h_v9_surg_bayes", "h_v9_surg_log_bayes", "h_v9_surg_ridge", "h_v9_surg_lgb", "h_v9_surg_xgb",
            "h_spec_inst_bayes", "h_spec_inst_log_bayes", "h_spec_inst_ridge",
            "h_resid_tri_boost", "h_item_6ch_tensor", "h_item_6ch_log_tensor",
        ]
        oof = {h: np.zeros(len(y)) for h in heads}
        cnt = np.zeros(len(y))

        for fi, (tri, vai) in enumerate(splits):
            fit_st = [tr_s[i] for i in tri]
            va_st = [tr_s[i] for i in vai]
            y_tr = y[tri]
            logy_tr = np.log(np.maximum(y_tr, 30.0))

            irt_tr, irt_va = compute_fold_irt_features(fit_st, [fit_st, va_st], c_by_s, amap, None)
            cal_tr, cal_va = fit_apply_tri_asr_and_startpoint_psychometrics(
                fit_st, [fit_st, va_st], c_by_s, wmap, pmap, whmap
            )

            Ed_tr, [Ed_va] = clean_audio_fold(E_dual[tri], [E_dual[vai]], P_tr[tri], [P_tr[vai]], dom_tr[tri], [dom_tr[vai]])
            Ew_tr, [Ew_va] = clean_audio_fold(E_wdec[tri], [E_wdec[vai]], P_tr[tri], [P_tr[vai]], dom_tr[tri], [dom_tr[vai]])

            if is_grouped:
                in_splits = list(GroupKFold(n_splits=4).split(Ed_tr, y_tr, groups[tri]))
            else:
                in_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fi).split(Ed_tr))

            md_full = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
            mw_full = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ew_tr, y_tr)
            ed_va = md_full.predict(Ed_va)
            ew_va = mw_full.predict(Ew_va)
            oof["h_audio_dual_clean"][vai] += ed_va
            oof["h_audio_wdec_clean"][vai] += ew_va

            ed_oof = np.zeros(len(tri))
            ew_oof = np.zeros(len(tri))
            for itr, iva in in_splits:
                ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
                ew_oof[iva] = RidgeCV(alphas=np.logspace(1.0, 5.5, 25), gcv_mode="eigen").fit(Ew_tr[itr], y_tr[itr]).predict(Ew_tr[iva])

            # Cross-modal Latent Deletion-Theta Imputer!
            dt_imp_tr, dt_imp_va = fit_apply_latent_dt_imputer(
                [cal_tr, cal_va],
                [X_p8[tri], X_p8[vai]],
                [X_wh8[tri], X_wh8[vai]],
                [ed_oof, ed_va],
                [is_wj4[tri], is_wj4[vai]],
            )

            # Compact Tri-ASR Core View (~66 cols)
            Xcore_tr = np.hstack([irt_tr[:, :19], cal_tr, dt_imp_tr, X_p8[tri], X_wh8[tri], ed_oof[:, None], ew_oof[:, None]])
            Xcore_va = np.hstack([irt_va[:, :19], cal_va, dt_imp_va, X_p8[vai], X_wh8[vai], ed_va[:, None], ew_va[:, None]])

            oof["h_tri_core_bayes"][vai] += learners["bayes"]().fit(Xcore_tr, y_tr).predict(Xcore_va)
            mlb_c = learners["bayes"]().fit(Xcore_tr, logy_tr)
            sm_c = float(np.mean(np.exp(logy_tr - mlb_c.predict(Xcore_tr))))
            oof["h_tri_core_log_bayes"][vai] += np.exp(mlb_c.predict(Xcore_va)) * sm_c

            # Full Surgical v9 View
            Xsurg_tr = np.hstack([X_v6[tri], X_p8[tri], X_wh8[tri], irt_tr, cal_tr, dt_imp_tr, ed_oof[:, None], ew_oof[:, None]])
            Xsurg_va = np.hstack([X_v6[vai], X_p8[vai], X_wh8[vai], irt_va, cal_va, dt_imp_va, ed_va[:, None], ew_va[:, None]])

            oof["h_v9_surg_bayes"][vai] += learners["bayes"]().fit(Xsurg_tr, y_tr).predict(Xsurg_va)
            oof["h_v9_surg_ridge"][vai] += learners["ridge"]().fit(Xsurg_tr, y_tr).predict(Xsurg_va)
            oof["h_v9_surg_lgb"][vai] += learners["lgb"]().fit(Xsurg_tr, y_tr).predict(Xsurg_va)
            oof["h_v9_surg_xgb"][vai] += learners["xgb"]().fit(Xsurg_tr, y_tr).predict(Xsurg_va)

            mlb_s = learners["bayes"]().fit(Xsurg_tr, logy_tr)
            sm_s = float(np.mean(np.exp(logy_tr - mlb_s.predict(Xsurg_tr))))
            oof["h_v9_surg_log_bayes"][vai] += np.exp(mlb_s.predict(Xsurg_va)) * sm_s

            # Separate-Instrument Specialist Models (Pure WJ-4 vs Pure KTEA-3 — zero 4:1 slope domination!)
            for h_nm, lrn_k, use_log in (
                ("h_spec_inst_bayes", "bayes", False),
                ("h_spec_inst_log_bayes", "bayes", True),
                ("h_spec_inst_ridge", "ridge", False),
            ):
                vp = np.zeros(len(vai))
                for rv in (0.0, 1.0):
                    mtr = is_wj4[tri] == rv
                    mva = is_wj4[vai] == rv
                    if not np.any(mva):
                        continue
                    # Use compact Xcore for per-instrument specialist (~240 rows -> 66 cols = high DOF!)
                    if not use_log:
                        sm_m = learners[lrn_k]().fit(Xcore_tr[mtr], y_tr[mtr])
                        vp[mva] = sm_m.predict(Xcore_va[mva])
                    else:
                        sm_m = learners[lrn_k]().fit(Xcore_tr[mtr], logy_tr[mtr])
                        smear_i = float(np.mean(np.exp(logy_tr[mtr] - sm_m.predict(Xcore_tr[mtr]))))
                        vp[mva] = np.exp(sm_m.predict(Xcore_va[mva])) * smear_i
                oof[h_nm][vai] += vp

            # True-OOF Tri-Backbone Residual Booster
            X_noemb_tr = np.hstack([X_v6[tri], X_p8[tri], X_wh8[tri], irt_tr, cal_tr, dt_imp_tr])
            X_noemb_va = np.hstack([X_v6[vai], X_p8[vai], X_wh8[vai], irt_va, cal_va, dt_imp_va])
            in_tab = np.zeros(len(tri))
            for itr, iva in in_splits:
                ib = learners["bayes"]().fit(X_noemb_tr[itr], y_tr[itr]).predict(X_noemb_tr[iva])
                il = learners["lgb"]().fit(X_noemb_tr[itr], y_tr[itr]).predict(X_noemb_tr[iva])
                in_tab[iva] = 0.55 * ib + 0.45 * il
            res_tr = y_tr - in_tab
            rd_m = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ed_tr, res_tr)
            rw_m = RidgeCV(alphas=np.logspace(1.5, 5.5, 30), gcv_mode="eigen").fit(Ew_tr, res_tr)
            anch = 0.55 * learners["bayes"]().fit(X_noemb_tr, y_tr).predict(X_noemb_va) + 0.45 * learners["lgb"]().fit(X_noemb_tr, y_tr).predict(X_noemb_va)
            oof["h_resid_tri_boost"][vai] += anch + 0.58 * rd_m.predict(Ed_va) + 0.18 * rw_m.predict(Ew_va)

            # 6-Channel Student x Item Tensor (adding Whisper Lexical Recall channel!)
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

            Mtr, Mva = _mk_6ch(fit_st), _mk_6ch(va_st)
            oof["h_item_6ch_tensor"][vai] += RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Mtr, y_tr).predict(Mva)
            ml_it = RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Mtr, logy_tr)
            sm_it = float(np.mean(np.exp(logy_tr - ml_it.predict(Mtr))))
            oof["h_item_6ch_log_tensor"][vai] += np.exp(ml_it.predict(Mva)) * sm_it

            cnt[vai] += 1.0

        return {h: oof[h] / np.maximum(cnt, 1.0) for h in heads}

    print("Running Zero-Leakage v9 Candidate Heads across 5-Fold GroupKFold & 5x5-RKF...", flush=True)
    og_v9 = run_v9_candidates(gkf, True)
    or_v9 = run_v9_candidates(rkf, False)

    print("\n=== INDIVIDUAL v9 HEAD PERFORMANCE ===")
    for h in og_v9:
        print(f"  [{h:24s}] GroupKFold R2 = {r2_score(y, og_v9[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_v9[h]):.5f}")

    # Load v8 cache and evaluate v9 standalone + v8+v9 Super-Omni Fusion!
    z8 = np.load(data_dir / "v8_super_oof_cache.npz", allow_pickle=True)
    G9 = np.column_stack([og_v9[h] for h in og_v9])
    R9 = np.column_stack([or_v9[h] for h in or_v9])
    G_all = np.column_stack([z8["oof_g_mat"], G9])
    R_all = np.column_stack([z8["oof_r_mat"], R9])

    for label, Gm, Rm in (
        ("v8 Base (19 heads)", z8["oof_g_mat"], z8["oof_r_mat"]),
        ("v9 New Heads Only (15 heads)", G9, R9),
        ("v9 Full Omni Stack (v8 + v9)", G_all, R_all),
    ):
        def loss(w):
            w = np.maximum(w, 0)
            w /= max(w.sum(), 1e-9)
            return -(0.52 * r2_score(y, Gm @ w) + 0.48 * r2_score(y, Rm @ w)) + 0.0035 * float(np.sum((w - 1.0 / Gm.shape[1]) ** 2))
        res = minimize(loss, np.ones(Gm.shape[1]) / Gm.shape[1], bounds=[(0, 1)] * Gm.shape[1])
        w = np.maximum(res.x, 0)
        w /= w.sum()
        print(f"  >> {label:30s}: GroupKFold R2 = {r2_score(y, Gm @ w):.5f} | 5x5-RKF R2 = {r2_score(y, Rm @ w):.5f}")

    print(f"Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
