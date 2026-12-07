"""
Empirical Probe of `whisper_clip_features.csv` & `whisper_student_emb.npz` + Tri-Backbone
De-Prompted & Domain-Centered Speech Manifold (`Wav2Vec2 + Pasketti Child WavLM + Whisper Enc/Dec`)
on Zero-Leakage 5-Fold GroupKFold & 5x5-RKF.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold

from fe_grandmaster import _safe_float, load_csv
from train_v7_multiview_omni import build_fused_speech_manifold


def build_whisper_emb_blocks(
    sids: List[str],
    wh_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    scale: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      Ew_enc_only: Global Enc-L6 + Global Enc-L12 + SentRep Enc-L12 + Blending Enc-L12 (4 x 768 = 3072d)
      Ew_dec_only: Global Dec-L12 + SentRep Dec-L12 + c1 Dec-L12 + c0 Dec-L12 (4 x 768 = 3072d)
      Ew_full:     All 8 L2-normalized 768d blocks (6144d) scaled by `scale`
    """
    enc_rows, dec_rows, full_rows = [], [], []
    for sid in sids:
        et, ct, es, cs = wh_by_sid[sid]  # et:(3,3,768), ct:(3,), es:(2,3,768), cs:(2,)
        wt = ct[:, None] / max(float(np.sum(ct)), 1.0)
        g_el6 = (et[:, 0, :] * wt).sum(axis=0).copy()
        g_el12 = (et[:, 1, :] * wt).sum(axis=0).copy()
        g_dl12 = (et[:, 2, :] * wt).sum(axis=0).copy()

        b_el12 = et[0, 1, :].copy() if ct[0] > 0 else g_el12.copy()
        s_el12 = et[2, 1, :].copy() if ct[2] > 0 else g_el12.copy()
        s_dl12 = et[2, 2, :].copy() if ct[2] > 0 else g_dl12.copy()
        c1_dl12 = es[1, 2, :].copy() if cs[1] > 0 else g_dl12.copy()
        c0_dl12 = es[0, 2, :].copy() if cs[0] > 0 else g_dl12.copy()

        def _n(v):
            return v / max(float(np.linalg.norm(v)), 1e-8)

        eb = [_n(g_el6), _n(g_el12), _n(b_el12), _n(s_el12)]
        db = [_n(g_dl12), _n(s_dl12), _n(c1_dl12), _n(c0_dl12)]
        enc_rows.append(np.concatenate(eb))
        dec_rows.append(np.concatenate(db))
        full_rows.append(scale * np.concatenate(eb + db))

    return (
        np.asarray(enc_rows, dtype=np.float64),
        np.asarray(dec_rows, dtype=np.float64),
        np.asarray(full_rows, dtype=np.float64),
    )


def eval_audio_cv(
    E: np.ndarray,
    y: np.ndarray,
    splits,
    P_tr: np.ndarray | None = None,
    dom_tr: np.ndarray | None = None,
    gamma: float = 40.0,
) -> np.ndarray:
    oof = np.zeros(len(y))
    cnt = np.zeros(len(y))
    for tri, vai in splits:
        Xtr = E[tri].copy()
        Xva = E[vai].copy()
        if P_tr is not None:
            Pt = P_tr[tri]
            Mw = np.linalg.solve(Pt.T @ Pt + gamma * np.eye(Pt.shape[1]), Pt.T @ Xtr)
            Xtr -= P_tr[tri] @ Mw
            Xva -= P_tr[vai] @ Mw
        if dom_tr is not None:
            gm = Xtr.mean(axis=0)
            for d in np.unique(dom_tr[tri]):
                m = dom_tr[tri] == d
                nd = int(np.sum(m))
                dm = (nd * Xtr[m].mean(axis=0) + 10.0 * gm) / (nd + 10.0)
                Xtr[m] -= dm
                Xva[dom_tr[vai] == d] -= dm
        mdl = RidgeCV(alphas=np.logspace(0.5, 5.5, 45), gcv_mode="eigen").fit(Xtr, y[tri])
        oof[vai] += mdl.predict(Xva)
        cnt[vai] += 1.0
    return oof / cnt


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    tr_c = load_csv(data_dir / "train_clip_metadata.csv")
    te_c = load_csv(data_dir / "test_clip_metadata.csv")
    y_map = {r["subject_id"]: float(r["outcome_score"]) for r in load_csv(data_dir / "train_labels.csv")}
    y = np.array([y_map[s["subject_id"]] for s in tr_s], dtype=np.float64)
    groups = np.array([s["school_id"] for s in tr_s])
    tr_sids = [s["subject_id"] for s in tr_s]

    z8 = np.load(data_dir / "v8_super_oof_cache.npz", allow_pickle=True)
    v8_oof_g = z8["oof_g_mat"].mean(axis=1)
    resid_v8 = y - v8_oof_g

    # Extract NPZ arrays ONCE outside loops!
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

    _, E_dual = build_fused_speech_manifold(tr_sids, w_by_sid, p_by_sid)
    E_wh_enc, E_wh_dec, E_wh_full = build_whisper_emb_blocks(tr_sids, wh_by_sid, scale=0.80)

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

    print("=== 1. PURE ZERO-METADATA AUDIO MANIFOLD PROGRESSION ===")
    for name, mat, use_clean in (
        ("Whisper Enc-L6/L12 only (3072d, raw)", E_wh_enc, False),
        ("Whisper Dec-L12 Prompt-CrossAttn (3072d, raw)", E_wh_dec, False),
        ("Whisper Full Enc+Dec (6144d, raw)", E_wh_full, False),
        ("Whisper Full Enc+Dec (6144d, DePrompt+DomCenter)", E_wh_full, True),
        ("v8 Dual [W2V + Pasketti] (10496d, raw)", E_dual, False),
        ("v8 Dual [W2V + Pasketti] (10496d, DePrompt+Dom)", E_dual, True),
        ("v9 TRI-BACKBONE [W2V+Pask+Whisp w=0.65] (16640d, raw)", np.hstack([E_dual, (0.65/0.80)*E_wh_full]), False),
        ("v9 TRI-BACKBONE [W2V+Pask+Whisp w=0.65] (DePrompt+Dom)", np.hstack([E_dual, (0.65/0.80)*E_wh_full]), True),
        ("v9 TRI-BACKBONE [W2V+Pask+Whisp w=0.80] (DePrompt+Dom)", np.hstack([E_dual, E_wh_full]), True),
    ):
        og = eval_audio_cv(mat, y, gkf, P_tr if use_clean else None, dom_tr if use_clean else None)
        orr = eval_audio_cv(mat, y, rkf, P_tr if use_clean else None, dom_tr if use_clean else None)
        r_res = np.corrcoef(og, resid_v8)[0, 1]
        print(f"  {name:55s}: GKF={r2_score(y, og):.5f} | RKF={r2_score(y, orr):.5f} | corr(v8_res)={r_res:+.4f}")

    print("\n=== 2. TOP ORTHOGONAL WHISPER CLIP BIOMARKERS vs v8_RESIDUAL & OUTCOME Y ===")
    wh_map = {
        r["filename"]: {k: _safe_float(v) for k, v in r.items() if k != "filename"}
        for r in load_csv(data_dir / "whisper_clip_features.csv")
    }
    print(f"Loaded whisper_clip_features.csv rows: {len(wh_map)}")

    wh_cols = [
        "whisp_nll_mean", "whisp_nll_sum", "whisp_prob_mean", "whisp_prob_min",
        "whisp_top1_acc", "whisp_ent", "whisp_content_prob", "whisp_func_prob",
        "whisp_eot_prob", "whisp_nospeech_prob",
    ]
    slices = [
        ("all", lambda c, sc: True),
        ("c1", lambda c, sc: not math.isnan(sc) and sc >= 0.99),
        ("c0", lambda c, sc: not math.isnan(sc) and sc <= 0.01),
        ("sent_all", lambda c, sc: c["task"] == "sentence_repetition"),
        ("sent_c0", lambda c, sc: c["task"] == "sentence_repetition" and not math.isnan(sc) and sc <= 0.01),
        ("sent_c1", lambda c, sc: c["task"] == "sentence_repetition" and not math.isnan(sc) and sc >= 0.99),
        ("phono_all", lambda c, sc: c["task"] in ("blending", "deletion")),
        ("phono_c1", lambda c, sc: c["task"] in ("blending", "deletion") and not math.isnan(sc) and sc >= 0.99),
    ]

    candidates = []
    for col in wh_cols:
        for sl_name, pred_fn in slices:
            vals, vi = [], []
            for i, s in enumerate(tr_s):
                arr = []
                for c in c_by_s[s["subject_id"]]:
                    wm = wh_map.get(c["filename"])
                    if not wm:
                        continue
                    sc = _safe_float(c.get("item_score", ""))
                    if pred_fn(c, sc) and not math.isnan(wm[col]):
                        arr.append(wm[col])
                if arr:
                    vals.append(float(np.mean(arr)))
                    vi.append(i)
            if len(vi) >= 150 and np.std(vals) > 1e-6:
                vi_a = np.array(vi)
                ry = float(np.corrcoef(vals, y[vi_a])[0, 1])
                rres = float(np.corrcoef(vals, resid_v8[vi_a])[0, 1])
                candidates.append((abs(rres), f"{col}__{sl_name}", len(vi), ry, rres))

    candidates.sort(reverse=True)
    for _, nm, n_v, ry, rres in candidates[:22]:
        print(f"  {nm:34s} (n={n_v:3d}): corr(y)={ry:+.4f} | corr(v8_resid!)={rres:+.4f}")


if __name__ == "__main__":
    main()
