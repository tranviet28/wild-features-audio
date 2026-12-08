from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np

from extract_v14_qwen3_llm_decoder import clean_asr_target_text, rms_norm, rotate_half
from fe_v14_hepta_psychometrics import (
    CLEAN_CONTRAST_COLS,
    QWEN3_LLM_BIOMARKER_COLS,
    FoldQuantileWinsorizer,
    build_clean_within_school_contrast_view,
    build_dedup_surgical_student_table,
    build_proper_qwen3_llm_manifold,
    build_qwen3_llm_biomarkers,
    compute_fold_dedup_irt_features,
)
from train_v11_tabpfn_grandmaster import DynamicIpaLenDict
from train_v14_hepta_top15_grandmaster import screen_school_consistent_cols_fold
from train_v14b_orthogonal_boosters import build_raw_22d_clip_vector, fit_predict_weighted_cosine_knn
from select_best_v14_submission import solve_simplex_qp
from fe_grandmaster import load_csv


class V14HeptaQwen3LLMTests(unittest.TestCase):
    def test_fold_quantile_winsorizer_clips_test_outliers_and_preserves_nans_and_binaries(self) -> None:
        rng = np.random.RandomState(42)
        col_cont = rng.normal(loc=10.0, scale=2.0, size=120)
        col_bin = rng.choice([0.0, 1.0], size=120)
        col_nan = rng.normal(loc=0.0, scale=1.0, size=120)
        col_nan[:15] = np.nan
        X_tr = np.column_stack([col_cont, col_bin, col_nan])

        win = FoldQuantileWinsorizer(q_low=1.0, q_high=99.0, z_cap=3.5).fit(X_tr)
        X_te = np.array([
            [999.0, 1.0, np.nan],
            [-999.0, 0.0, 50.0],
        ], dtype=np.float64)
        X_te_w = win.transform(X_te)

        # Continuous extreme outliers +/-999 must be clipped inside train 3.5-sigma range!
        self.assertLess(float(X_te_w[0, 0]), 18.0)
        self.assertGreater(float(X_te_w[1, 0]), 2.0)
        # Binary {0, 1} column untouched and NaN strictly preserved!
        self.assertEqual(float(X_te_w[0, 1]), 1.0)
        self.assertEqual(float(X_te_w[1, 1]), 0.0)
        self.assertTrue(math.isnan(float(X_te_w[0, 2])))
        self.assertLess(float(X_te_w[1, 2]), 4.0)

    def test_multiform_ktea3_dedup_eliminates_double_form_count_inflation_and_obeys_rule4(self) -> None:
        # Student s_1form takes 4 unique prompts once; s_2form takes the EXACT SAME 4 prompts twice (Form A + Form B)!
        st_1 = {"subject_id": "s_1form", "instrument": "ktea3", "original_sample_rate": "44100", "blending_theta": "0.10", "deletion_theta": "", "sentence_repetition_theta": "0.05"}
        st_2 = {"subject_id": "s_2form", "instrument": "ktea3", "original_sample_rate": "44100", "blending_theta": "0.10", "deletion_theta": "", "sentence_repetition_theta": "0.05"}
        st_other = {"subject_id": "s_other", "instrument": "wj4", "original_sample_rate": "16000", "blending_theta": "-0.5", "deletion_theta": "-0.4", "sentence_repetition_theta": "-0.6"}

        base_clips = [
            {"filename": "a1.flac", "task": "blending", "expected_text": "Desk", "item_score": "1.0", "duration_sec": "1.2"},
            {"filename": "a2.flac", "task": "blending", "expected_text": "Fish", "item_score": "0.0", "duration_sec": "1.5"},
            {"filename": "a3.flac", "task": "deletion", "expected_text": "Tell", "item_score": "1.0", "duration_sec": "1.4"},
            {"filename": "a4.flac", "task": "sentence_repetition", "expected_text": "The dog ran.", "item_score": "1.0", "duration_sec": "2.4"},
        ]
        dup_clips = base_clips + [
            {**c, "filename": "dup_" + c["filename"]} for c in base_clips
        ]
        c_by_s = {
            "s_1form": base_clips,
            "s_2form": dup_clips,
            "s_other": [{"filename": "o1.flac", "task": "blending", "expected_text": "Desk", "item_score": "0.0", "duration_sec": "99.0"}],
        }
        ipa = DynamicIpaLenDict()
        X_pair, cols = build_dedup_surgical_student_table([st_1, st_2], c_by_s, {}, {}, {}, ipa)
        X_with_other, _ = build_dedup_surgical_student_table([st_1, st_2, st_other], c_by_s, {}, {}, {}, ipa)

        # Rule-4 Independence: adding s_other MUST NOT change s_1form or s_2form features by 1 bit!
        np.testing.assert_allclose(X_pair, X_with_other[:2], rtol=0, atol=1e-12, equal_nan=True)

        # Multi-Form De-Duplication: eff_score_sum, eff_total_clips, blending_eff_n_corr must match identically!
        for c_nm in ("eff_total_clips", "eff_score_sum", "all_score_mean", "blending_eff_n_corr", "deletion_eff_n_corr"):
            j = cols.index(c_nm)
            self.assertAlmostEqual(float(X_pair[0, j]), float(X_pair[1, j]), places=6, msg=c_nm)
        # While dup_prompt_ratio explicitly flags the 2-form administration (0.0 vs 0.5)
        j_dup = cols.index("dup_prompt_ratio")
        self.assertAlmostEqual(float(X_pair[0, j_dup]), 0.0, places=6)
        self.assertAlmostEqual(float(X_pair[1, j_dup]), 0.5, places=6)

        # Verify `compute_fold_dedup_irt_features` produces identical imputed `dt_fill` & `disc_resids` for 1-form vs 2-form!
        fit_pool = []
        for k in range(14):
            sid = f"fit_{k}"
            sc_v = "1.0" if k % 2 == 0 else "0.0"
            fit_pool.append({
                "subject_id": sid,
                "instrument": "wj4" if k < 8 else "ktea3",
                "blending_theta": str(-0.6 + 0.1 * k),
                "deletion_theta": str(-0.5 + 0.1 * k) if k < 10 else "",
                "sentence_repetition_theta": str(-0.4 + 0.1 * k),
            })
            c_by_s[sid] = [
                {"filename": f"{sid}_1.flac", "task": "blending", "expected_text": "Desk", "item_score": sc_v, "duration_sec": "1.2"},
                {"filename": f"{sid}_2.flac", "task": "deletion", "expected_text": "Tell", "item_score": sc_v, "duration_sec": "1.3"},
            ]
        _, irt_eval = compute_fold_dedup_irt_features(fit_pool, [fit_pool, [st_1, st_2]], c_by_s, {})
        np.testing.assert_allclose(irt_eval[0], irt_eval[1], rtol=1e-6, atol=1e-6, equal_nan=True)

    def test_qwen3_llm_biomarkers_manifold_and_within_school_screener(self) -> None:
        self.assertEqual(clean_asr_target_text("  That big, orange-pencil is Brian's! "), "that big orange pencil is brian's")
        st_a = [{"subject_id": "s1"}]
        c_by_s = {
            "s1": [
                {"filename": "f1.flac", "task": "blending", "item_score": "1.0"},
                {"filename": "f0.flac", "task": "sentence_repetition", "item_score": "0.0"},
            ]
        }
        qlmap = {
            "f1.flac": {
                "qllm_logit_margin": 8.5, "qllm_nll_mean": 0.02, "qllm_tok_acc": 1.0, "qllm_top5_acc": 1.0,
                "qllm_eos_after_prob": 0.99, "qllm_nonspeech_prob": 0.001, "qllm_onset_entropy": 0.1, "qllm_coda_minus_onset_nll": 0.0,
            },
            "f0.flac": {
                "qllm_logit_margin": -2.0, "qllm_nll_mean": 3.5, "qllm_tok_acc": 0.4, "qllm_top5_acc": 0.8,
                "qllm_eos_after_prob": 0.75, "qllm_nonspeech_prob": 0.05, "qllm_onset_entropy": 2.1, "qllm_coda_minus_onset_nll": 1.4,
            },
        }
        Xq = build_qwen3_llm_biomarkers(st_a, c_by_s, qlmap)
        self.assertEqual(Xq.shape, (1, len(QWEN3_LLM_BIOMARKER_COLS)))

        Xcc = build_clean_within_school_contrast_view(st_a, c_by_s, {}, {}, {}, {}, {}, {})
        self.assertEqual(Xcc.shape, (1, len(CLEAN_CONTRAST_COLS)))

        et = np.ones((1, 3, 4096), dtype=np.float32)
        ct = np.array([[2, 0, 1]], dtype=np.int32)
        es = np.ones((1, 2, 4096), dtype=np.float32)
        cs = np.array([[1, 2]], dtype=np.int32)
        Em = build_proper_qwen3_llm_manifold(["s1"], {"s1": 0}, et, ct, es, cs)
        self.assertEqual(Em.shape, (1, 20480))

        # Screener must reject pure between-school shortcut (opposite within-school correlation) and keep biological signal
        rng = np.random.RandomState(7)
        schools = np.repeat(["sch1", "sch2", "sch3", "sch4", "sch5"], 16)
        y = rng.normal(100.0, 12.0, size=80)
        good_col = 0.5 * (y - 100.0) + rng.normal(0.0, 2.0, size=80)
        bad_flip = np.where(np.isin(schools, ["sch1", "sch2"]), 0.4 * y, -0.4 * y) + rng.normal(0.0, 1.0, size=80)
        keep = screen_school_consistent_cols_fold(np.column_stack([good_col, bad_flip]), y, schools, min_sign_frac=0.80, min_abs_r=0.10)
        self.assertIn(0, keep.tolist())
        self.assertNotIn(1, keep.tolist())

    def test_v14b_boosters_simplex_qp_and_final_staged_submission_integrity(self) -> None:
        cv = build_raw_22d_clip_vector(
            "f1.flac", 1.0, {}, {}, {}, {}, {}, {}, {},
            {"f1.flac": {"qllm_logit_margin": 6.0, "qllm_nll_mean": 0.1, "qllm_tok_acc": 1.0, "qllm_top5_acc": 1.0, "qllm_onset_entropy": 0.2}},
        )
        self.assertEqual(cv.shape, (22,))
        self.assertAlmostEqual(float(cv[1]), 6.0, places=5)

        rng = np.random.RandomState(19)
        Xtr = rng.normal(0.0, 1.0, size=(60, 12))
        ytr = 98.0 + 3.5 * Xtr[:, 0] - 2.0 * Xtr[:, 1] + rng.normal(0.0, 0.5, size=60)
        pva, pte = fit_predict_weighted_cosine_knn(Xtr, ytr, Xtr[:8], Xtr[8:14], k_top=8)
        self.assertEqual(pva.shape, (8,))
        self.assertEqual(pte.shape, (6,))
        self.assertTrue(np.all(np.isfinite(pte)))

        G_dummy = np.column_stack([ytr + rng.normal(0, 1.0, 60), ytr + rng.normal(0, 2.0, 60), ytr + rng.normal(0, 4.0, 60)])
        w_qp = solve_simplex_qp(G_dummy, G_dummy, ytr, gkf_w=0.5, reg=0.05)
        self.assertAlmostEqual(float(np.sum(w_qp)), 1.0, places=7)
        self.assertTrue(np.all(w_qp >= -1e-9))
        self.assertGreater(float(w_qp[0]), float(w_qp[2]))

        sub_p = ROOT / "data" / "submission_v14_hepta_top15.csv"
        fmt_p = ROOT / "data" / "submission_format.csv"
        v12b_p = ROOT / "data" / "submission_v12b_hexa_top15.csv"
        if sub_p.exists() and fmt_p.exists() and v12b_p.exists():
            sub_rows = load_csv(sub_p)
            fmt_rows = load_csv(fmt_p)
            v12b_rows = load_csv(v12b_p)
            self.assertEqual(len(sub_rows), 361)
            self.assertEqual([r["subject_id"] for r in sub_rows], [r["subject_id"] for r in fmt_rows])
            vals = np.array([float(r["outcome_score"]) for r in sub_rows], dtype=np.float64)
            vals_12b = np.array([float(r["outcome_score"]) for r in v12b_rows], dtype=np.float64)
            self.assertTrue(np.all(np.isfinite(vals)))
            self.assertTrue(5.20 <= float(np.std(vals)) <= 5.70)
            self.assertGreater(float(np.corrcoef(vals, vals_12b)[0, 1]), 0.98)
            self.assertLessEqual(float(np.max(np.abs(vals - vals_12b))), 3.50)


if __name__ == "__main__":
    unittest.main()
