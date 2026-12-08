from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import torch

from extract_v12_pasketti_word_tower import Qwen3AudioEncoderLayer
from fe_v13_contrast import V13_CONTRAST_COLS, build_v13_contrast_view
from train_v13_top15_e2e_contrast_grandmaster import EndToEndQwen3TopLoRARegressor


class V13E2EContrastTests(unittest.TestCase):
    def test_within_child_c1_minus_c0_cancels_channel_and_freevc_offsets_and_obeys_rule4(self) -> None:
        st_a = [{"subject_id": "s1"}]
        st_ab = [{"subject_id": "s1"}, {"subject_id": "s2"}]
        c_by_s = {
            "s1": [
                {"filename": "c1.flac", "item_score": "1.0", "task": "sentence_repetition", "expected_text": "The dog ran"},
                {"filename": "c0.flac", "item_score": "0.0", "task": "blending", "expected_text": "Cat"},
            ],
            "s2": [
                {"filename": "s2_0.flac", "item_score": "0.0", "task": "deletion", "expected_text": "Sun"},
            ],
        }

        def _make_maps(shift: float):
            amap = {
                "c1.flac": {"trailing_silence_sec": 0.6 + shift, "active_speech_sec": 2.0, "num_bursts": 4.0},
                "c0.flac": {"trailing_silence_sec": 1.9 + shift, "active_speech_sec": 1.1, "num_bursts": 2.0},
                "s2_0.flac": {"trailing_silence_sec": 9.9, "active_speech_sec": 0.1, "num_bursts": 1.0},
            }
            rmap = {
                "c1.flac": {"mel_spec_entropy": 1.4, "dmfcc_vel_p90": 3.2 + shift, "ddmfcc_acc_mean": 0.8 + shift},
                "c0.flac": {"mel_spec_entropy": 1.6, "dmfcc_vel_p90": 2.1 + shift, "ddmfcc_acc_mean": 0.5 + shift},
            }
            wmap = {
                "c1.flac": {"phonetic_sim": 0.85, "disfluency_ratio": 0.05, "phonemes_per_sec": 9.0},
                "c0.flac": {"phonetic_sim": 0.35, "disfluency_ratio": 0.15, "phonemes_per_sec": 6.5},
            }
            pmap = {
                "c1.flac": {"pask_non_empty": 1.0, "pask_window_sim": 0.9, "pask_global_sim": 0.88, "pask_extra_ratio": 0.02},
                "c0.flac": {"pask_non_empty": 1.0, "pask_window_sim": 0.4, "pask_global_sim": 0.35, "pask_extra_ratio": 0.10},
            }
            whmap = {
                "c1.flac": {"whisp_nll_sum": 4.0 + shift},
                "c0.flac": {"whisp_nll_sum": 18.0 + shift},
            }
            pamap = {
                "c1.flac": {"f2_9k": 1800.0, "ser_dominance": 0.55 + shift, "ser_arousal": 0.52 + shift, "f1_9k": 620.0 + shift, "hnr_child": 0.82},
                "c0.flac": {"f2_9k": 1720.0, "ser_dominance": 0.41 + shift, "ser_arousal": 0.44 + shift, "f1_9k": 645.0 + shift, "hnr_child": 0.75},
            }
            pwmap = {"c0.flac": {"pword_global_cos": 0.042}}
            return amap, rmap, wmap, pmap, whmap, pamap, pwmap

        X0 = build_v13_contrast_view(st_a, c_by_s, *_make_maps(0.0))
        X_shifted = build_v13_contrast_view(st_ab, c_by_s, *_make_maps(50.0))
        self.assertEqual(X0.shape, (1, 26))
        self.assertEqual(len(V13_CONTRAST_COLS), 26)

        # Every `c1_m_c0` self-calibrated contrast column MUST be 100% invariant to +50.0 additive shift AND presence of `s2`!
        for col_nm in ("ts_c1_m_c0", "sdom_c1_m_c0", "saro_c1_m_c0", "dmf90_c1_m_c0", "ddmf_c1_m_c0", "wnll_c1_m_c0", "f1_c1_m_c0"):
            j = V13_CONTRAST_COLS.index(col_nm)
            self.assertAlmostEqual(float(X0[0, j]), float(X_shifted[0, j]), places=6, msg=col_nm)

    def test_e2e_qwen3_lora_padding_invariance_and_gradient_flow(self) -> None:
        torch.manual_seed(11)
        dummy_l22 = Qwen3AudioEncoderLayer(1024, 16, 4096).state_dict()
        dummy_l23 = Qwen3AudioEncoderLayer(1024, 16, 4096).state_dict()
        dummy_ln = torch.nn.LayerNorm(1024).state_dict()
        model = EndToEndQwen3TopLoRARegressor({"layer22": dummy_l22, "layer23": dummy_l23, "ln_post": dummy_ln}, r=4).eval()

        x1 = torch.randn(2, 8, 1024)
        x2 = x1.clone()
        mask = torch.zeros((2, 8), dtype=torch.bool)
        mask[0, :5] = True
        mask[1, :3] = True
        x2[0, 5:, :] = 888.0
        x2[1, 3:, :] = -777.0
        ctxs = torch.tensor([1, 4], dtype=torch.long)

        with torch.inference_mode():
            g1, y1 = model.encode_clips_batched(x1, mask, ctxs)
            g2, y2 = model.encode_clips_batched(x2, mask, ctxs)
        self.assertLess(float(torch.max(torch.abs(g1 - g2)).item()), 1e-4)
        self.assertLess(float(torch.max(torch.abs(y1 - y2)).item()), 1e-4)

        # Verify LoRA gradients flow strictly into layer23 LoRA & pooling head while layer22 stays frozen
        model.train()
        g_tr, y_tr = model.encode_clips_batched(x1, mask, ctxs)
        loss = (g_tr.sum() + y_tr.sum())
        loss.backward()
        self.assertIsNotNone(model.layer23.q_proj.lora_B.grad)
        self.assertGreater(float(torch.norm(model.layer23.q_proj.lora_B.grad).item()), 0.0)
        for p in model.layer22.parameters():
            self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
