import csv
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import torch

from ablate_v9_breakthroughs import clean_audio_fold
from extract_v10_paralinguistic_xvec import extract_9khz_pitch_and_formants, text_to_arpabet_ids
from train_v10_top15_grandmaster import GatedTabAudioResNet


class V10GrandmasterTests(unittest.TestCase):
    def test_clean_audio_fold_removes_prompt_and_domain_offsets_without_leakage(self) -> None:
        rng = np.random.default_rng(42)
        P_tr = rng.dirichlet(np.ones(5), size=160)
        P_va = rng.dirichlet(np.ones(5), size=24)
        M_true = rng.normal(0.0, 2.0, size=(5, 8))
        signal_tr = rng.normal(0.0, 0.2, size=(160, 8))
        signal_va = rng.normal(0.0, 0.2, size=(24, 8))

        dom_tr = np.array(["ktea3_11025"] * 80 + ["wj4_16000"] * 80)
        dom_va = np.array(["ktea3_11025"] * 12 + ["wj4_16000"] * 12)
        dom_shift_tr = np.where((dom_tr == "ktea3_11025")[:, None], 3.5, -2.5)
        dom_shift_va = np.where((dom_va == "ktea3_11025")[:, None], 3.5, -2.5)

        E_tr = signal_tr + P_tr @ M_true + dom_shift_tr
        E_va = signal_va + P_va @ M_true + dom_shift_va

        Xtr_c, [Xva_c] = clean_audio_fold(E_tr, [E_va], P_tr, [P_va], dom_tr, [dom_va], gamma=0.5)
        self.assertEqual(Xtr_c.shape, (160, 8))
        self.assertEqual(Xva_c.shape, (24, 8))
        self.assertLess(float(np.std(Xva_c)), float(np.std(E_va)) * 0.25)

    def test_9khz_nyquist_matched_pitch_tracks_300hz_child_harmonic_signal(self) -> None:
        sr = 16000
        t = np.arange(sr) / float(sr)
        # Synthetic 300 Hz child harmonic vowel (F0 = 300 Hz + 2nd/3rd/4th harmonics)
        wav = (
            0.55 * np.sin(2.0 * math.pi * 300.0 * t)
            + 0.30 * np.sin(2.0 * math.pi * 600.0 * t)
            + 0.15 * np.sin(2.0 * math.pi * 900.0 * t)
        ).astype(np.float32)
        f0_med, _, hnr, adult_sh, f1, f2, f3, vtl = extract_9khz_pitch_and_formants(wav)
        self.assertAlmostEqual(f0_med, 300.0, delta=12.0)
        self.assertGreater(hnr, 0.70)
        self.assertEqual(adult_sh, 0.0)
        self.assertTrue(8.5 <= vtl <= 16.5)
        self.assertTrue(f1 < f2 <= f3)

    def test_arpabet_converter_and_gated_resnet_forward(self) -> None:
        vocab = {"B": 6, "OY": 25, "S": 28, "AH": 2, "N": 22}
        self.assertEqual(text_to_arpabet_ids("Boy", vocab), [6, 25])
        self.assertEqual(text_to_arpabet_ids("Sun", vocab), [28, 2, 22])

        net = GatedTabAudioResNet(in_dim=16, hidden_dim=32)
        x = torch.randn(10, 16)
        out = net(x)
        self.assertEqual(tuple(out.shape), (10, 2))
        self.assertTrue(torch.all(torch.isfinite(out)))

    def test_exported_v9_and_v10_submissions_match_format_and_bounds(self) -> None:
        data_dir = ROOT / "data"
        fmt_path = data_dir / "submission_format.csv"
        if not fmt_path.exists():
            self.skipTest("Competition data directory not populated")
        with fmt_path.open(encoding="utf-8") as f:
            expected_ids = [r["subject_id"] for r in csv.DictReader(f)]

        for sub_name in (
            "submission_v9_tri_backbone.csv",
            "submission_v10_penta_grandmaster.csv",
            "submission_v10b_sharp_tail.csv",
        ):
            sub_p = data_dir / sub_name
            self.assertTrue(sub_p.exists(), f"Missing {sub_name}")
            with sub_p.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["subject_id"] for r in rows], expected_ids)
            vals = [float(r["outcome_score"]) for r in rows]
            self.assertTrue(all(math.isfinite(v) and 60.0 <= v <= 151.0 for v in vals))
            self.assertTrue(94.0 <= float(np.mean(vals)) <= 102.0)


if __name__ == "__main__":
    unittest.main()
