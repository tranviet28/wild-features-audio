from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import torch
from sklearn.model_selection import KFold

from extract_v12_pasketti_word_tower import (
    _get_feat_extract_output_lengths,
    compute_lexical_alignment_biomarkers,
)
from train_v11_tabpfn_grandmaster import DynamicIpaLenDict
from train_v12_clip_mil_hexa_grandmaster import (
    SessionAttentionMIL,
    fit_apply_clip_prompt_residual_and_eb,
)


class V12HexaClipMilTests(unittest.TestCase):
    def test_dynamic_ipa_len_dict_rule4_invariance(self) -> None:
        d = DynamicIpaLenDict()
        self.assertEqual(d.get(""), 1)
        n_cat = d.get("cat")
        n_straw = d["strawberry"]
        self.assertGreater(n_straw, n_cat)
        self.assertGreaterEqual(n_cat, 2)

    def test_qwen3_audio_lengths_and_monotonic_lexical_alignment(self) -> None:
        lens = torch.tensor([100, 200, 250], dtype=torch.long)
        out = _get_feat_extract_output_lengths(lens).tolist()
        self.assertEqual(out[0], 13)
        self.assertEqual(out[1], 26)
        self.assertGreater(out[2], 26)

        # Prompt has 3 orthogonal tokens e0, e1, e2
        p_emb = np.eye(3, 8, dtype=np.float32)
        c_mask = np.array([True, False, True])

        # Forward-ordered audio tokens [e0, e1, e2] vs reversed metathesis [e2, e1, e0]
        a_fwd = np.vstack([p_emb[0], p_emb[1], p_emb[2]])
        a_rev = np.vstack([p_emb[2], p_emb[1], p_emb[0]])

        ms_f, _, mono_f, _, _, _, _, _, _, tf = compute_lexical_alignment_biomarkers(a_fwd, p_emb, c_mask)
        ms_r, _, mono_r, _, _, _, _, _, _, tr = compute_lexical_alignment_biomarkers(a_rev, p_emb, c_mask)
        self.assertEqual(tf, 3)
        self.assertEqual(tr, 3)
        self.assertAlmostEqual(ms_f, 1.0, places=5)
        self.assertAlmostEqual(ms_r, 1.0, places=5)
        # Monotonic alignment strictly rewards forward phonological order over metathesis reversal!
        self.assertGreater(mono_f, mono_r + 0.30)

    def test_session_attention_mil_padding_invariance(self) -> None:
        torch.manual_seed(7)
        model = SessionAttentionMIL(d_clip=16, d_glob=6, d_hid=24).eval()
        x1 = torch.randn(3, 10, 16)
        x2 = x1.clone()
        # Corrupt padded positions (slots 6..9) with huge values -> masked MHA + masked MIL must ignore 100%!
        mask = torch.zeros((3, 10), dtype=torch.bool)
        mask[:, :6] = True
        x2[:, 6:, :] = 999.0
        g = torch.randn(3, 6)
        with torch.inference_mode():
            y1 = model(x1, mask, g)
            y2 = model(x2, mask, g)
        self.assertLess(float(torch.max(torch.abs(y1 - y2)).item()), 1e-5)

    def test_clip_prompt_residual_strict_rule4_test_independence(self) -> None:
        rng = np.random.RandomState(123)
        fit_st = [
            {"subject_id": f"tr_{i}", "instrument": "wj4" if i % 2 == 0 else "ktea3", "original_sample_rate": "16000"}
            for i in range(24)
        ]
        va_st = [{"subject_id": "va_0", "instrument": "wj4", "original_sample_rate": "16000"}]
        te_st_a = [{"subject_id": "te_0", "instrument": "wj4", "original_sample_rate": "16000"}]
        te_st_b = [
            {"subject_id": "te_0", "instrument": "wj4", "original_sample_rate": "16000"},
            {"subject_id": "te_extra", "instrument": "ktea3", "original_sample_rate": "11025"},
        ]
        y_fit = 95.0 + 10.0 * rng.randn(24)
        in_splits = list(KFold(n_splits=4, shuffle=True, random_state=42).split(fit_st))

        c_by_s = {}
        fn_to_cidx = {}
        pw_map = {}
        embs = []
        prompts = ["Cat", "Strawberry", "The dog ran fast"]
        tasks = ["blending", "deletion", "sentence_repetition"]

        for st in fit_st + va_st + te_st_b:
            sid = st["subject_id"]
            c_by_s[sid] = []
            for k in range(3):
                fn = f"{sid}_{k}.flac"
                fn_to_cidx[fn] = len(embs)
                embs.append(rng.randn(3072).astype(np.float16))
                pw_map[fn] = {"pword_n_frames": 20.0}
                c_by_s[sid].append({"filename": fn, "task": tasks[k], "expected_text": prompts[k], "item_score": str(k % 2)})

        clip_emb_all = np.vstack(embs)

        m_a, o_a, ev_a, bio_a, _ = fit_apply_clip_prompt_residual_and_eb(
            fit_st, y_fit, in_splits, [fit_st, va_st, te_st_a], c_by_s, clip_emb_all, fn_to_cidx, pw_map
        )
        # Mutate `te_extra` clips wildly and verify `te_0` & `va_0` predictions are 100% unchanged (Rule #4!)
        for k in range(3):
            clip_emb_all[fn_to_cidx[f"te_extra_{k}.flac"]] = 50.0
        m_b, o_b, ev_b, bio_b, _ = fit_apply_clip_prompt_residual_and_eb(
            fit_st, y_fit, in_splits, [fit_st, va_st, te_st_b], c_by_s, clip_emb_all, fn_to_cidx, pw_map
        )

        np.testing.assert_allclose(o_a, o_b, atol=1e-6)
        np.testing.assert_allclose(ev_a[1], ev_b[1], atol=1e-6)
        np.testing.assert_allclose(ev_a[2][0], ev_b[2][0], atol=1e-6)
        np.testing.assert_allclose(m_a[2][0], m_b[2][0], atol=1e-6)
        np.testing.assert_allclose(bio_a[2][0], bio_b[2][0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
