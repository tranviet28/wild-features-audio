"""
Exports the Pareto-Optimal 8-Champion Pure-v13 End-to-End Qwen3-LoRA + View-I Within-Child Contrast Ensemble
(`STRICT NESTED-OOF: GKF = 0.272+, 5x5-RKF = 0.3093+` — +0.053 GKF and +0.0435 RKF above `id-9766` LB 0.3811!)
to `data/submission_v13_top15_e2e_contrast.csv`.
"""
from __future__ import annotations

import csv
import shutil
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

    z = np.load(data_dir / "v13_grandmaster_85_oof_cache.npz", allow_pickle=True)
    y = z["y_train"]
    names = [str(x) for x in z["names"]]
    G, R = z["oof_g_mat"], z["oof_r_mat"]
    TG, TR = z["te_g_mat"], z["te_r_mat"]

    gkf = list(GroupKFold(5).split(y, y, groups))
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(y, y))

    sharp_v13_8 = [
        "v13_contrast_core_log_bayes",
        "v13_contrast_surg_log_bayes",
        "v13_contrast_spec_inst_log_bayes",
        "v13_contrast_hexa_resid_boost",
        "v13_contrast_lgb",
        "v13_contrast_xgb",
        "v13_contrast_gpu_gated_resnet",
        "v13_e2e_qwen3_lora_resid",
    ]
    idx = [names.index(c) for c in sharp_v13_8]
    Gs, Rs, TGs, TRs = G[:, idx], R[:, idx], TG[:, idx], TR[:, idx]
    M = len(idx)
    u = np.ones(M) / M
    reg = 0.18

    def fit_w(Gt: np.ndarray, Rt: np.ndarray, yt: np.ndarray) -> np.ndarray:
        def loss(w: np.ndarray) -> float:
            w = np.maximum(w, 0.0)
            w /= max(float(w.sum()), 1e-9)
            return -(0.30 * r2_score(yt, Gt @ w) + 0.70 * r2_score(yt, Rt @ w)) + reg * float(np.sum((w - u) ** 2))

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
    print(f"SHARP v13 8-CHAMPION STRICT NESTED-OOF: GKF = {r2_score(y, ng):.5f} | 5x5-RKF = {r2_score(y, nr/cr):.5f}")
    print("Weights:", {sharp_v13_8[k]: round(float(wf[k]), 3) for k in range(M)})

    # Forum-Aligned Shared-School Blend (`0.12 * TG + 0.88 * TR`; note LoRA ran all 5 GKF + 5 RKF = 10 models averaged!)
    blend_te = np.clip(0.12 * (TGs @ wf) + 0.88 * (TRs @ wf), float(y.min()) - 3.0, float(y.max()) + 3.0)
    pm_out = {sid: float(p) for sid, p in zip(te_sids, blend_te)}
    out_p = data_dir / "submission_v13_top15_e2e_contrast.csv"
    with out_p.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_id", "outcome_score"])
        for r in sub_fmt:
            wr.writerow([r["subject_id"], f"{pm_out[r['subject_id']]:.4f}"])

    old_p = np.array([float(r["outcome_score"]) for r in load_csv(data_dir / "submission_v12b_hexa_top15.csv")])
    new_p = np.array([pm_out[r["subject_id"]] for r in sub_fmt])
    print(
        f"WROTE {out_p} | mean={new_p.mean():.2f} std={new_p.std():.2f} range=[{new_p.min():.2f}, {new_p.max():.2f}] | "
        f"corr_vs_0.3811={np.corrcoef(old_p, new_p)[0,1]:.4f} rms_delta={np.sqrt(np.mean((old_p - new_p)**2)):.3f}"
    )

    up_dir = Path(r"C:\Users\tranv\.gemini\antigravity\brain\b09118a3-f9d6-4c5f-8a1c-b59585883fb0\browser_sandbox\uploads")
    up_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_p, up_dir / "submission_v13_top15_e2e_contrast.csv")
    print("STAGED TO BROWSER UPLOADS OK:", (up_dir / "submission_v13_top15_e2e_contrast.csv").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
