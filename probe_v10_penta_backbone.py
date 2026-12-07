"""
Empirical Zero-Leakage Probe of `paralinguistic_clip_features.csv` & `paralinguistic_student_emb.npz`
(`Peacockery/hubert-base-phoneme-en` + `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` + `9kHz F0/VTL`)
against `y` and `v9_champion_OOF` residuals on 5-Fold GroupKFold & 5x5-RKF.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold

from fe_grandmaster import _safe_float, load_csv
from probe_whisper_tri_backbone import build_whisper_emb_blocks, eval_audio_cv
from train_v7_multiview_omni import build_fused_speech_manifold


def build_v10_para_blocks(
    sids: List[str],
    para_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      E_hub: (N, 3840) Proctor-purified HuBERT-ARPAbet [Global_L6 | Global_L12 | Blend_L12 | c1_L12 | c0_L12]
      E_ser: (N, 5120) Proctor-purified Odyssey-SER ASP [Global_SER | Blend_SER | Sent_SER | c1_SER | c0_SER]
    """
    hub_rows, ser_rows = [], []
    for sid in sids:
        ht, st, hs, ss, tw, sw = para_by_sid[sid]
        # ht:(3,2,768), st:(3,1024), hs:(2,768), ss:(2,1024), tw:(3,), sw:(2,)
        wt = tw[:, None] / max(float(np.sum(tw)), 1e-6)
        h_g6 = (ht[:, 0, :] * wt).sum(axis=0).copy()
        h_g12 = (ht[:, 1, :] * wt).sum(axis=0).copy()
        h_b12 = ht[0, 1, :].copy() if tw[0] > 1e-4 else h_g12.copy()
        h_c1 = hs[1].copy() if sw[1] > 1e-4 else h_g12.copy()
        h_c0 = hs[0].copy() if sw[0] > 1e-4 else h_g12.copy()

        s_g = (st * wt).sum(axis=0).copy()
        s_b = st[0].copy() if tw[0] > 1e-4 else s_g.copy()
        s_sent = st[2].copy() if tw[2] > 1e-4 else s_g.copy()
        s_c1 = ss[1].copy() if sw[1] > 1e-4 else s_g.copy()
        s_c0 = ss[0].copy() if sw[0] > 1e-4 else s_g.copy()

        def _n(v):
            return v / max(float(np.linalg.norm(v)), 1e-8)

        hub_rows.append(np.concatenate([_n(h_g6), _n(h_g12), _n(h_b12), _n(h_c1), _n(h_c0)]))
        ser_rows.append(np.concatenate([_n(s_g), _n(s_b), _n(s_sent), _n(s_c1), _n(s_c0)]))

    return np.asarray(hub_rows, dtype=np.float64), np.asarray(ser_rows, dtype=np.float64)


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")
    y_map = {r["subject_id"]: float(r["outcome_score"]) for r in load_csv(data_dir / "train_labels.csv")}
    tr_sids = [s["subject_id"] for s in tr_s]
    y = np.array([y_map[sid] for sid in tr_sids], dtype=np.float64)
    groups = np.array([s["school_id"] for s in tr_s])

    z9 = np.load(data_dir / "v9_tri_oof_cache.npz", allow_pickle=True)
    names9 = [str(x) for x in z9["names"]]
    champ_names = [
        "vA_v6_lgb", "vA_v6_xgb", "vB_core_knn", "vD_log_bayes",
        "v9_audio_dual_clean", "v9_core_log_bayes", "v9_surg_bayes",
        "v9_surg_log_bayes", "v9_resid_tri_boost", "v9_item_6ch_log",
    ]
    c_idx = [names9.index(c) for c in champ_names]
    v9_champ_oof = z9["oof_g_mat"][:, c_idx].mean(axis=1)
    resid_v9 = y - v9_champ_oof

    # Extract all NPZ arrays ONCE outside loops!
    w_npz = np.load(data_dir / "w2v_student_task_emb.npz", allow_pickle=True)
    w_sids = [str(x) for x in w_npz["subject_ids"]]
    w_em, w_ct = w_npz["emb_mean"], w_npz["emb_cnt"]
    w_by_sid = {sid: (w_em[i], w_ct[i]) for i, sid in enumerate(w_sids)}

    p_npz = np.load(data_dir / "pasketti_student_emb.npz", allow_pickle=True)
    p_sids = [str(x) for x in p_npz["subject_ids"]]
    p_et, p_ct, p_es, p_cs = p_npz["emb_task_mean"], p_npz["emb_task_cnt"], p_npz["emb_score_mean"], p_npz["emb_score_cnt"]
    p_by_sid = {sid: (p_et[i], p_ct[i], p_es[i], p_cs[i]) for i, sid in enumerate(p_sids)}

    para_npz = np.load(data_dir / "paralinguistic_student_emb.npz", allow_pickle=True)
    pa_sids = [str(x) for x in para_npz["subject_ids"]]
    pa_ht, pa_st = para_npz["hub_task_mean"], para_npz["ser_task_mean"]
    pa_hs, pa_ss = para_npz["hub_score_mean"], para_npz["ser_score_mean"]
    pa_tw, pa_sw = para_npz["task_w_sum"], para_npz["score_w_sum"]
    para_by_sid = {sid: (pa_ht[i], pa_st[i], pa_hs[i], pa_ss[i], pa_tw[i], pa_sw[i]) for i, sid in enumerate(pa_sids)}

    _, E_dual = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    E_hub, E_ser = build_v10_para_blocks(tr_sids, para_by_sid)

    c_by_s = defaultdict(list)
    for c in tr_c + te_c:
        c_by_s[c["subject_id"]].append(c)

    vocab_prompts = sorted({(c["task"], (c.get("expected_text") or "").strip()) for c in tr_c + te_c})
    pr_idx = {p: i for i, p in enumerate(vocab_prompts)}
    P_tr = np.zeros((len(tr_s), len(vocab_prompts)), dtype=np.float64)
    for i, s in enumerate(tr_s):
        cs = c_by_s[s["subject_id"]]
        for c in cs:
            P_tr[i, pr_idx[(c["task"], (c.get("expected_text") or "").strip())]] += 1.0 / max(len(cs), 1)
    dom_tr = np.array([f"{s['instrument']}_{s['original_sample_rate']}" for s in tr_s])

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    print("=== 1. PURE ZERO-METADATA AUDIO MANIFOLD PROGRESSION (v10 PENTA-BACKBONE) ===")
    og_dual = eval_audio_cv(E_dual, y, gkf, P_tr, dom_tr)
    or_dual = eval_audio_cv(E_dual, y, rkf, P_tr, dom_tr)
    og_hub = eval_audio_cv(E_hub, y, gkf, P_tr, dom_tr)
    or_hub = eval_audio_cv(E_hub, y, rkf, P_tr, dom_tr)
    og_ser = eval_audio_cv(E_ser, y, gkf, P_tr, dom_tr)
    or_ser = eval_audio_cv(E_ser, y, rkf, P_tr, dom_tr)
    og_ser_dom_only = eval_audio_cv(E_ser, y, gkf, None, dom_tr)
    or_ser_dom_only = eval_audio_cv(E_ser, y, rkf, None, dom_tr)

    for nm, og, orr in (
        ("v9 Dual [W2V + Pasketti] (10496d, DePrompt+Dom)", og_dual, or_dual),
        ("v10 HuBERT-ARPAbet (3840d, DePrompt+Dom)", og_hub, or_hub),
        ("v10 Odyssey-SER ASP Prosody (5120d, DePrompt+Dom)", og_ser, or_ser),
        ("v10 Odyssey-SER ASP Prosody (5120d, DomCenter only)", og_ser_dom_only, or_ser_dom_only),
    ):
        print(f"  {nm:52s}: GKF={r2_score(y, og):.5f} | RKF={r2_score(y, orr):.5f} | corr(v9_res)={np.corrcoef(og, resid_v9)[0,1]:+.4f}")

    # Test BOTH Early-Fused Quad Audio AND Late-Fused Zero-Metadata Audio Blend!
    for wh, ws in ((0.65, 0.65), (0.75, 0.55), (0.80, 0.75)):
        E_quad = np.hstack([E_dual, wh * E_hub, ws * E_ser])
        og_q = eval_audio_cv(E_quad, y, gkf, P_tr, dom_tr)
        or_q = eval_audio_cv(E_quad, y, rkf, P_tr, dom_tr)
        print(f"  EarlyFused [W2V+Pask + {wh:.2f}*HuB + {ws:.2f}*SER] (19456d): GKF={r2_score(y, og_q):.5f} | RKF={r2_score(y, or_q):.5f} | corr(v9_res)={np.corrcoef(og_q, resid_v9)[0,1]:+.4f}")

    for a_d, a_h, a_s in ((0.55, 0.25, 0.20), (0.50, 0.25, 0.25), (0.60, 0.20, 0.20)):
        lg = a_d * og_dual + a_h * og_hub + a_s * og_ser
        lr = a_d * or_dual + a_h * or_hub + a_s * or_ser
        print(f"  LateFused Pure Audio ({a_d:.2f}*Dual + {a_h:.2f}*HuB + {a_s:.2f}*SER): GKF={r2_score(y, lg):.5f} | RKF={r2_score(y, lr):.5f} | corr(v9_res)={np.corrcoef(lg, resid_v9)[0,1]:+.4f}")

    print("\n=== 2. TOP ORTHOGONAL v10 PARALINGUISTIC / ARPABET / 9kHz VOCAL-TRACT BIOMARKERS ===")
    pmap10 = {
        r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"}
        for r in load_csv(data_dir / "paralinguistic_clip_features.csv")
    }
    print(f"Loaded paralinguistic_clip_features.csv rows: {len(pmap10)}")

    cols10 = [
        "hub_gsim", "hub_wsim", "hub_ctc_nll", "hub_conf", "hub_ent", "hub_blank_ratio", "hub_fric_ratio",
        "ser_arousal", "ser_dominance", "ser_valence",
        "f0_child_med", "f0_child_iqr", "hnr_child", "adult_pitch_share",
        "f1_9k", "f2_9k", "f3_9k", "vtl_cm",
    ]
    slices = [
        ("all", lambda c, sc: True),
        ("c1", lambda c, sc: not math.isnan(sc) and sc >= 0.99),
        ("c0", lambda c, sc: not math.isnan(sc) and sc <= 0.01),
        ("sent", lambda c, sc: c["task"] == "sentence_repetition"),
        ("phono", lambda c, sc: c["task"] in ("blending", "deletion")),
    ]

    cands = []
    for col in cols10:
        for sl_nm, pfn in slices:
            vals, vi = [], []
            for i, s in enumerate(tr_s):
                arr = []
                for c in c_by_s[s["subject_id"]]:
                    m = pmap10.get(c["filename"])
                    if not m:
                        continue
                    if col.startswith("hub_") and m.get("hub_non_empty", 1.0) < 0.5:
                        continue
                    sc = _safe_float(c.get("item_score", ""))
                    if pfn(c, sc) and not math.isnan(m[col]):
                        arr.append(m[col])
                if arr:
                    vals.append(float(np.mean(arr)))
                    vi.append(i)
            if len(vi) >= 200 and np.std(vals) > 1e-6:
                via = np.array(vi)
                ry = float(np.corrcoef(vals, y[via])[0, 1])
                rres = float(np.corrcoef(vals, resid_v9[via])[0, 1])
                cands.append((abs(rres), f"{col}__{sl_nm}", len(vi), ry, rres))

    cands.sort(reverse=True)
    for _, nm, nv, ry, rres in cands[:28]:
        print(f"  {nm:30s} (n={nv:3d}): corr(y)={ry:+.4f} | corr(v9_resid!)={rres:+.4f}")


if __name__ == "__main__":
    main()
