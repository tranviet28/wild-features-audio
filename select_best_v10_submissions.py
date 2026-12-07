"""
Exact Zero-Lookahead Nested-OOF Ensemble Auditor & Submission Exporter over `data/v10_full_oof_cache.npz` (59 heads).
Verifies fold-by-fold progression from `v8` (`0.1934` Nested-OOF GKF -> `0.3698` Public LB) to `v10.5`
and exports:
  - `data/submission_v10_penta_grandmaster.csv` (Slot 1: Highest Strictly Nested-OOF Generalization Stack)
  - `data/submission_v10b_sharp_tail.csv`       (Slot 2: High-Amplitude / Right-Tail-Enhanced Stack)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold

from fe_grandmaster import load_csv


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    tr_s = load_csv(data_dir / "train_student_metadata.csv")
    te_s = load_csv(data_dir / "test_student_metadata.csv")
    sub_fmt = load_csv(data_dir / "submission_format.csv")
    te_sids = [s["subject_id"] for s in te_s]
    groups = np.array([s["school_id"] for s in tr_s])

    z = np.load(data_dir / "v10_full_oof_cache.npz", allow_pickle=True)
    y = z["y_train"]
    names = [str(x) for x in z["names"]]
    G, R = z["oof_g_mat"], z["oof_r_mat"]
    TG, TR = z["te_g_mat"], z["te_r_mat"]

    gkf = list(GroupKFold(n_splits=5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    print(f"Total cached zero-leakage heads: {len(names)}")

    # Compare curated 14-Champion Pool (including CatBoost + ResNet_Core + CAT-Adjusted LogBayes + 7ch ItemLog!)
    champ_14 = [
        "vA_v6_lgb",
        "vA_v6_xgb",
        "vB_core_knn",
        "v9_audio_dual_clean",
        "v9_surg_log_bayes",
        "v10_audio_quad_clean",
        "v10_core_log_bayes",
        "v10_surg_bayes",
        "v10_surg_log_bayes",
        "v10_surg_lgb",
        "v10_surg_cat",
        "v10_gpu_gated_resnet_core",
        "v10_resid_quad_boost",
        "v10_item_7ch_log",
        "vG_catadj_log_bayes",
    ]
    idx15 = [names.index(c) for c in champ_14]
    Gc, Rc = G[:, idx15], R[:, idx15]
    TGc, TRc = TG[:, idx15], TR[:, idx15]

    print(f"Equal-Weight 15 Diverse View Champions: GKF = {r2_score(y, Gc.mean(axis=1)):.5f} | 5x5-RKF = {r2_score(y, Rc.mean(axis=1)):.5f}")

    def eval_pool(Gsub, Rsub, reg: float):
        M = Gsub.shape[1]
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
            ng[vai] = Gsub[vai] @ fit_w(Gsub[tri], Rsub[tri], y[tri])
        nr = np.zeros(len(y))
        cr = np.zeros(len(y))
        for tri, vai in rkf:
            nr[vai] += Rsub[vai] @ fit_w(Gsub[tri], Rsub[tri], y[tri])
            cr[vai] += 1.0
        wf = fit_w(Gsub, Rsub, y)
        return r2_score(y, ng), r2_score(y, nr / cr), r2_score(y, Gsub @ wf), r2_score(y, Rsub @ wf), wf, ng

    for reg in (0.12, 0.30, 0.65, 1.25):
        ng_s, nr_s, ig_s, ir_s, _, _ = eval_pool(Gc, Rc, reg)
        print(f"  [15-Champ reg={reg:4.2f}] STRICT NESTED-OOF: GKF={ng_s:.5f}, RKF={nr_s:.5f} | InSample: GKF={ig_s:.5f}, RKF={ir_s:.5f}")

    # Lock Slot 1 (`reg=0.65` high-stability Nested-OOF winner!) & Slot 2 (`reg=0.12` sharp multi-view simplex!)
    ng1, nr1, ig1, ir1, w1, oof_ng1 = eval_pool(Gc, Rc, 0.65)
    ng2, nr2, ig2, ir2, w2, _ = eval_pool(Gc, Rc, 0.12)

    print("\n=== FOLD-BY-FOLD PROGRESSION: v8 (LB 0.3698) vs v10.5 NESTED-OOF ===")
    v8_oof = G[:, :19].mean(axis=1)
    for fi, (_, vai) in enumerate(gkf):
        schs = sorted(set(groups[vai]))
        print(
            f"  Fold {fi} (n={len(vai):3d}, schools={schs}): "
            f"v8 R2={r2_score(y[vai], v8_oof[vai]):+.4f} -> v10.5 R2={r2_score(y[vai], oof_ng1[vai]):+.4f} "
            f"(+{r2_score(y[vai], oof_ng1[vai]) - r2_score(y[vai], v8_oof[vai]):+.4f})"
        )

    for fn_out, w_vec, tag in (
        ("submission_v10_penta_grandmaster.csv", w1, f"Slot1 NestedGKF={ng1:.5f} NestedRKF={nr1:.5f}"),
        ("submission_v10b_sharp_tail.csv", w2, f"Slot2 InSampleGKF={ig2:.5f} InSampleRKF={ir2:.5f}"),
    ):
        blend_te = np.clip(0.46 * (TGc @ w_vec) + 0.54 * (TRc @ w_vec), float(y.min()) - 3.0, float(y.max()) + 3.0)
        pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
        out_p = data_dir / fn_out
        with out_p.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["subject_id", "outcome_score"])
            for r in sub_fmt:
                wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])
        print(f"WROTE {out_p.name:38s} [{tag}] mean={blend_te.mean():.2f} std={blend_te.std():.2f} range=[{blend_te.min():.2f}, {blend_te.max():.2f}]")


if __name__ == "__main__":
    main()
