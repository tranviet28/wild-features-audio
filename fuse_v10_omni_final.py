"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — Final v10.5 Penta-Backbone & CAT-Adjusted Omni Fusion.

Adds View G (Zero-Leakage Fold-Internal CAT Item-Adjusted Quad-ASR & 9kHz Prosody Residuals + ElasticNetCV +
Cosine-KNN + Compact GBDT + Log-Smearing Bayes) onto `data/v10_penta_oof_cache.npz`, prunes the wide
unpenalized `v10_gpu_gated_resnet_surg` head while keeping `v10_gpu_gated_resnet_core`, and verifies
`Strictly Nested-OOF GroupKFold R2` and `Strictly Nested-OOF 5x5-RKF R2`!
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

import numpy as np
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from ablate_v9_breakthroughs import build_top8_whisper_biomarkers, build_whisper_dec_manifold, clean_audio_fold
from fe_grandmaster import _safe_float, compute_fold_irt_features, load_csv
from probe_v10_penta_backbone import build_v10_para_blocks
from train_v10_top15_grandmaster import (
    build_top12_v10_biomarkers,
    fit_apply_quad_asr_psychometrics,
    fit_apply_quad_latent_dt_imputer,
)
from train_v7_multiview_omni import build_fused_speech_manifold, build_top8_pasketti_biomarkers, make_learners
from train_v9_tri_backbone import fit_predict_logy


def compute_quad_cat_item_residuals(
    fit_st: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    pask_map: Dict[str, Dict[str, float]],
    wh_map: Dict[str, Dict[str, float]],
    para_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
    audio_map: Dict[str, Dict[str, float]],
) -> List[np.ndarray]:
    """
    Eliminates CAT item-difficulty Simpson's Paradox across ALL 4 ASR/prosody streams by subtracting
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
        if pm and pm.get("pask_non_empty", 0.0) > 0.5:
            out["psim"] = pm["pask_window_sim"]
            out["pblank"] = pm["pask_blank_ratio"]
        if pa:
            out["f0iqr"] = pa["f0_child_iqr"]
            if pa.get("hub_non_empty", 1.0) > 0.5:
                out["hgsim"] = pa["hub_gsim"]
                out["hnll"] = pa["hub_ctc_nll"]
        if wh:
            out["wnll"] = wh["whisp_nll_mean"]
            out["wacc"] = wh["whisp_top1_acc"]
        if rm:
            out["dmfcc"] = rm["dmfcc_vel_mean"]
        if af:
            out["act"] = af["active_speech_sec"]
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
            ])
        outs.append(np.asarray(rows, dtype=np.float64))
    return outs


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")
    sub_fmt = load_csv(data_dir / "submission_format.csv")

    z10 = np.load(data_dir / "v10_penta_oof_cache.npz", allow_pickle=True)
    y = z10["y_train"]
    tr_sids = [s["subject_id"] for s in tr_s]
    te_sids = [s["subject_id"] for s in te_s]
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

    c_by_s = defaultdict(list)
    for c in tr_c + te_c:
        c_by_s[c["subject_id"]].append(c)

    X_p8_tr, X_p8_te = build_top8_pasketti_biomarkers(tr_s, c_by_s, pmap), build_top8_pasketti_biomarkers(te_s, c_by_s, pmap)
    X_wh8_tr, X_wh8_te = build_top8_whisper_biomarkers(tr_s, c_by_s, whmap), build_top8_whisper_biomarkers(te_s, c_by_s, whmap)
    X_pa12_tr, X_pa12_te = build_top12_v10_biomarkers(tr_s, c_by_s, pamap), build_top12_v10_biomarkers(te_s, c_by_s, pamap)
    _, E_dual_tr = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    _, E_dual_te = build_fused_speech_manifold(te_sids, w_by_sid, p_by_sid)
    E_wdec_tr, E_wdec_te = build_whisper_dec_manifold(tr_sids, wh_by_sid), build_whisper_dec_manifold(te_sids, wh_by_sid)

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
    is_wj4_tr = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in tr_s])
    is_wj4_te = np.array([1.0 if s["instrument"] == "wj4" else 0.0 for s in te_s])

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))
    learners = make_learners()

    def run_viewG(splits, is_grouped: bool):
        g_heads = ["vG_catadj_log_bayes", "vG_catadj_enet", "vG_catadj_knn", "vG_catadj_lgb"]
        oof = {h: np.zeros(len(y)) for h in g_heads}
        te_p = {h: np.zeros(len(te_s)) for h in g_heads}
        cnt = np.zeros(len(y))
        n_tot = len(splits)

        for fi, (tri, vai) in enumerate(splits):
            fit_st = [tr_s[i] for i in tri]
            va_st = [tr_s[i] for i in vai]
            y_tr = y[tri]

            irt_tr, irt_va, irt_te = compute_fold_irt_features(fit_st, [fit_st, va_st, te_s], c_by_s, amap, None)
            cal_tr, cal_va, cal_te = fit_apply_quad_asr_psychometrics(
                fit_st, [fit_st, va_st, te_s], c_by_s, wmap, pmap, whmap, pamap
            )
            cat_tr, cat_va, cat_te = compute_quad_cat_item_residuals(
                fit_st, [fit_st, va_st, te_s], c_by_s, pmap, whmap, pamap, rmap, amap
            )

            Ed_tr, [Ed_va, Ed_te] = clean_audio_fold(
                E_dual_tr[tri], [E_dual_tr[vai], E_dual_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
            )
            Ew_tr, [Ew_va, Ew_te] = clean_audio_fold(
                E_wdec_tr[tri], [E_wdec_tr[vai], E_wdec_te], P_tr[tri], [P_tr[vai], P_te], dom_tr[tri], [dom_tr[vai], dom_te]
            )
            if is_grouped:
                in_splits = list(GroupKFold(n_splits=4).split(Ed_tr, y_tr, groups[tri]))
            else:
                in_splits = list(KFold(n_splits=4, shuffle=True, random_state=42 + fi).split(Ed_tr))

            md_f = RidgeCV(alphas=np.logspace(0.5, 5.0, 40), gcv_mode="eigen").fit(Ed_tr, y_tr)
            mw_f = RidgeCV(alphas=np.logspace(1.0, 5.5, 35), gcv_mode="eigen").fit(Ew_tr, y_tr)
            ed_va, ed_te = md_f.predict(Ed_va), md_f.predict(Ed_te)
            ew_va, ew_te = mw_f.predict(Ew_va), mw_f.predict(Ew_te)

            ed_oof, ew_oof = np.zeros(len(tri)), np.zeros(len(tri))
            for itr, iva in in_splits:
                ed_oof[iva] = RidgeCV(alphas=np.logspace(0.5, 5.0, 25), gcv_mode="eigen").fit(Ed_tr[itr], y_tr[itr]).predict(Ed_tr[iva])
                ew_oof[iva] = RidgeCV(alphas=np.logspace(1.0, 5.5, 25), gcv_mode="eigen").fit(Ew_tr[itr], y_tr[itr]).predict(Ew_tr[iva])

            dt_tr, dt_va, dt_te = fit_apply_quad_latent_dt_imputer(
                [cal_tr, cal_va, cal_te],
                [X_p8_tr[tri], X_p8_tr[vai], X_p8_te],
                [X_wh8_tr[tri], X_wh8_tr[vai], X_wh8_te],
                [X_pa12_tr[tri], X_pa12_tr[vai], X_pa12_te],
                [ed_oof, ed_va, ed_te],
                [is_wj4_tr[tri], is_wj4_tr[vai], is_wj4_te],
            )

            XG_tr = np.hstack([irt_tr[:, :19], cal_tr, dt_tr, cat_tr, X_pa12_tr[tri], ed_oof[:, None], ew_oof[:, None]])
            XG_va = np.hstack([irt_va[:, :19], cal_va, dt_va, cat_va, X_pa12_tr[vai], ed_va[:, None], ew_va[:, None]])
            XG_te = np.hstack([irt_te[:, :19], cal_te, dt_te, cat_te, X_pa12_te, ed_te[:, None], ew_te[:, None]])

            vp, tp = fit_predict_logy(learners["bayes"], XG_tr, y_tr, XG_va, XG_te)
            oof["vG_catadj_log_bayes"][vai] += vp
            te_p["vG_catadj_log_bayes"] += tp / n_tot

            enet = Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
                ("m", ElasticNetCV(l1_ratio=[0.15, 0.35, 0.65], alphas=np.logspace(-1.2, 1.5, 25), cv=4, max_iter=3000)),
            ]).fit(XG_tr, y_tr)
            oof["vG_catadj_enet"][vai] += enet.predict(XG_va)
            te_p["vG_catadj_enet"] += enet.predict(XG_te) / n_tot

            knn = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("m", KNeighborsRegressor(n_neighbors=26, weights="distance", metric="cosine")),
            ]).fit(XG_tr, y_tr)
            oof["vG_catadj_knn"][vai] += knn.predict(XG_va)
            te_p["vG_catadj_knn"] += knn.predict(XG_te) / n_tot

            ml = learners["lgb"]().fit(XG_tr, y_tr)
            oof["vG_catadj_lgb"][vai] += ml.predict(XG_va)
            te_p["vG_catadj_lgb"] += ml.predict(XG_te) / n_tot

            cnt[vai] += 1.0

        return {h: oof[h] / np.maximum(cnt, 1.0) for h in g_heads}, te_p

    print("Training View G (Zero-Leakage CAT Item-Adjusted Quad-ASR & Prosody View)...", flush=True)
    og_G, tg_G = run_viewG(gkf, True)
    or_G, tr_G = run_viewG(rkf, False)
    g_names = list(og_G.keys())
    for h in g_names:
        print(f"  [{h:24s}] GroupKFold R2 = {r2_score(y, og_G[h]):.5f} | 5x5-RKF R2 = {r2_score(y, or_G[h]):.5f}")

    all_names = [str(x) for x in z10["names"]] + g_names
    G_all = np.column_stack([z10["oof_g_mat"]] + [og_G[h] for h in g_names])
    R_all = np.column_stack([z10["oof_r_mat"]] + [or_G[h] for h in g_names])
    TG_all = np.column_stack([z10["te_g_mat"]] + [tg_G[h] for h in g_names])
    TR_all = np.column_stack([z10["te_r_mat"]] + [tr_G[h] for h in g_names])

    # Prune `v10_gpu_gated_resnet_surg` (0.0908) and curate 15 diverse high-purity champions across ALL 7 Views!
    np.savez_compressed(
        data_dir / "v10_full_oof_cache.npz",
        y_train=y,
        names=np.array(all_names),
        oof_g_mat=G_all,
        oof_r_mat=R_all,
        te_g_mat=TG_all,
        te_r_mat=TR_all,
    )

    # Top-13 High-Synergy Orthogonal Champions across all 7 Views (zero <0.17 RKF laggards!)
    final_champions = [
        "vA_v6_lgb",
        "vA_v6_xgb",
        "vB_core_knn",
        "v9_audio_dual_clean",
        "v9_surg_log_bayes",
        "v10_audio_quad_clean",
        "v10_core_log_bayes",
        "v10_surg_bayes",
        "v10_surg_log_bayes",
        "v10_gpu_gated_resnet_core",
        "v10_resid_quad_boost",
        "v10_item_7ch_log",
        "vG_catadj_log_bayes",
    ]
    c_idx = [all_names.index(c) for c in final_champions]
    Gc, Rc = G_all[:, c_idx], R_all[:, c_idx]
    TGc, TRc = TG_all[:, c_idx], TR_all[:, c_idx]

    print(f"  [Equal-Weight 13 Champs] GKF = {r2_score(y, Gc.mean(axis=1)):.5f} | RKF = {r2_score(y, Rc.mean(axis=1)):.5f}")
    for reg in (0.15, 0.35, 0.65, 1.20):
        M = len(c_idx)
        u = np.ones(M) / M

        def fit_w(Gt, Rt, yt):
            def loss(w):
                w = np.maximum(w, 0.0)
                w /= max(float(w.sum()), 1e-9)
                return -(0.55 * r2_score(yt, Gt @ w) + 0.45 * r2_score(yt, Rt @ w)) + reg * float(np.sum((w - u) ** 2))
            res = minimize(loss, u.copy(), bounds=[(0.0, 1.0)] * M)
            w = np.maximum(res.x, 0.0)
            return w / w.sum()

        ng = np.zeros(len(y))
        for tri, vai in gkf:
            ng[vai] = Gc[vai] @ fit_w(Gc[tri], Rc[tri], y[tri])
        nr = np.zeros(len(y))
        cr = np.zeros(len(y))
        for tri, vai in rkf:
            nr[vai] += Rc[vai] @ fit_w(Gc[tri], Rc[tri], y[tri])
            cr[vai] += 1.0
        wf = fit_w(Gc, Rc, y)
        print(
            f"  [reg={reg:4.2f}] STRICT NESTED-OOF GKF = {r2_score(y, ng):.5f} | NESTED RKF = {r2_score(y, nr/cr):.5f} | "
            f"InSample GKF = {r2_score(y, Gc @ wf):.5f} | InSample RKF = {r2_score(y, Rc @ wf):.5f}"
        )

    M = len(c_idx)
    u = np.ones(M) / M

    def fit_best(Gt, Rt, yt, reg_val: float = 0.65):
        def loss(w):
            w = np.maximum(w, 0.0)
            w /= max(float(w.sum()), 1e-9)
            return -(0.55 * r2_score(yt, Gt @ w) + 0.45 * r2_score(yt, Rt @ w)) + reg_val * float(np.sum((w - u) ** 2))
        res = minimize(loss, u.copy(), bounds=[(0.0, 1.0)] * M)
        w = np.maximum(res.x, 0.0)
        return w / w.sum()

    w_best = fit_best(Gc, Rc, y, 0.65)
    print("\n>>> FINAL v10.5 7-VIEW 13-CHAMPION WEIGHTS:")
    print({final_champions[k]: round(float(w_best[k]), 3) for k in range(M)})

    blend_te = np.clip(0.46 * (TGc @ w_best) + 0.54 * (TRc @ w_best), float(y.min()) - 3.0, float(y.max()) + 3.0)
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_path = data_dir / "submission_v10_penta_grandmaster.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])
    print(
        f"WROTE {out_path} ({len(sub_fmt)} rows, mean={blend_te.mean():.2f}, std={blend_te.std():.2f}, "
        f"min={blend_te.min():.2f}, max={blend_te.max():.2f}, elapsed={time.time()-t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
