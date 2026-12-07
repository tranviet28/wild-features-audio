"""
DrivenData `Where the Wild Features Are` ($50,000 USD) — 5-View Final Super-Omni Fusion (`id-9586`, Public LB R2 = 0.3698, Rank #88).

Fuses `data/v8_super_oof_cache.npz` (4-View v8 Super-Omni: Compact v6 GBDT + Dual-ASR 2PL-IRT Core +
Top-8 Pasketti Surgical + 10,496d Fused Wav2Vec2/Pasketti Child WavLM + Skew-Aware Log-Target Branch)
with View E: Zero-Leakage Fold-Internal 5-Channel Student x Item Routing & Phonological Tensor.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = list(csv.DictReader((data_dir / "train_student_metadata.csv").open(encoding="utf-8")))
    te_s = list(csv.DictReader((data_dir / "test_student_metadata.csv").open(encoding="utf-8")))
    tr_c = list(csv.DictReader((data_dir / "train_clip_metadata.csv").open(encoding="utf-8")))
    te_c = list(csv.DictReader((data_dir / "test_clip_metadata.csv").open(encoding="utf-8")))
    sub_fmt = list(csv.DictReader((data_dir / "submission_format.csv").open(encoding="utf-8")))

    pmap = {
        r["filename"]: {k: float(v) for k, v in r.items() if k != "filename"}
        for r in csv.DictReader((data_dir / "pasketti_clip_features.csv").open(encoding="utf-8"))
    }
    amap = {
        r["filename"]: {k: float(v) for k, v in r.items() if k != "filename"}
        for r in csv.DictReader((data_dir / "audio_features.csv").open(encoding="utf-8"))
    }

    z = np.load(data_dir / "v8_super_oof_cache.npz", allow_pickle=True)
    y = z["y_train"]
    names = [str(x) for x in z["names"]] + ["vE_item_routing_5ch"]
    groups = np.array([s["school_id"] for s in tr_s])

    c_by_s = defaultdict(list)
    for c in tr_c + te_c:
        c_by_s[c["subject_id"]].append(c)

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    def run_item_tensor_cv(splits):
        oof = np.zeros(len(tr_s))
        cnt = np.zeros(len(tr_s))
        te_pred = np.zeros(len(te_s))
        for tri, vai in splits:
            fit_st = [tr_s[i] for i in tri]
            va_st = [tr_s[i] for i in vai]
            items = sorted({
                (s["instrument"], c["task"], c["expected_text"])
                for s in fit_st
                for c in c_by_s[s["subject_id"]]
            })
            it_idx = {it: i for i, it in enumerate(items)}
            K = len(items)

            def mk_mat(st_list):
                M = np.zeros((len(st_list), 5 * K), dtype=np.float64)
                for ri, s in enumerate(st_list):
                    inst = s["instrument"]
                    for c in c_by_s[s["subject_id"]]:
                        key = (inst, c["task"], c["expected_text"])
                        if key not in it_idx:
                            continue
                        j = it_idx[key]
                        M[ri, j] = 1.0
                        sc = float(c["item_score"]) if c["item_score"] != "" else math.nan
                        pm = pmap.get(c["filename"])
                        af = amap.get(c["filename"])
                        psim = pm["pask_window_sim"] if (pm and pm["pask_non_empty"] > 0.5) else 0.0
                        act = af["active_speech_sec"] if af else 1.0
                        if not math.isnan(sc):
                            if sc >= 0.5:
                                M[ri, K + j] = 1.0
                                M[ri, 4 * K + j] = 1.0 / (0.5 + act)
                            else:
                                M[ri, 2 * K + j] = 1.0
                        M[ri, 3 * K + j] = psim
                return M

            Xtr, Xva, Xte = mk_mat(fit_st), mk_mat(va_st), mk_mat(te_s)
            mdl = RidgeCV(alphas=np.logspace(0.5, 4.5, 40), gcv_mode="eigen").fit(Xtr, y[tri])
            oof[vai] += mdl.predict(Xva)
            cnt[vai] += 1.0
            te_pred += mdl.predict(Xte) / len(splits)
        return oof / cnt, te_pred

    og_it, tg_it = run_item_tensor_cv(gkf)
    or_it, tr_it = run_item_tensor_cv(rkf)

    G = np.column_stack([z["oof_g_mat"], og_it])
    R = np.column_stack([z["oof_r_mat"], or_it])
    TG = np.column_stack([z["te_g_mat"], tg_it])
    TR = np.column_stack([z["te_r_mat"], tr_it])

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w /= max(w.sum(), 1e-9)
        return -(0.52 * r2_score(y, G @ w) + 0.48 * r2_score(y, R @ w)) + 0.0035 * float(
            np.sum((w - 1.0 / G.shape[1]) ** 2)
        )

    res = minimize(loss, np.ones(G.shape[1]) / G.shape[1], bounds=[(0, 1)] * G.shape[1])
    w = np.maximum(res.x, 0)
    w /= w.sum()
    print(f"5-VIEW FINAL SUPER-OMNI: GroupKFold R2={r2_score(y, G @ w):.5f} | 5x5-RKF R2={r2_score(y, R @ w):.5f}")
    print("Active weights:", {k: round(float(v), 3) for k, v in zip(names, w) if v >= 0.005})

    blend_te = np.clip(0.45 * (TG @ w) + 0.55 * (TR @ w), float(y.min()) - 3.0, float(y.max()) + 3.0)
    te_sids = [s["subject_id"] for s in te_s]
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_path = data_dir / "submission_v8_super_omni.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])
    print(f"WROTE {out_path} (mean={blend_te.mean():.2f}, std={blend_te.std():.2f})")


if __name__ == "__main__":
    main()
