import csv
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from pipeline import RidgeFluencyModel, export_submission, extract_acoustic_features, read_wav_mono


def _write_synth_wav(path: Path, sr: int, duration: float, speech_duty: float, freq_hz: float) -> None:
    n = int(sr * duration)
    buf = []
    for i in range(n):
        t = i / sr
        cycle = (t * 2.0) % 1.0  # 2 speech bursts per second
        amp = 0.5 if cycle < speech_duty else 0.002
        val = int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * freq_hz * t))) * 32767)
        buf.append(val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *buf))


class WildFeaturesTests(unittest.TestCase):
    def test_wav_loader_and_acoustic_features_capture_fluency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fluent_wav = Path(td) / "fluent.wav"
            hesitant_wav = Path(td) / "hesitant.wav"
            _write_synth_wav(fluent_wav, sr=8000, duration=1.5, speech_duty=0.82, freq_hz=420.0)
            _write_synth_wav(hesitant_wav, sr=8000, duration=1.5, speech_duty=0.30, freq_hz=260.0)

            s_f, sr_f = read_wav_mono(fluent_wav)
            s_h, sr_h = read_wav_mono(hesitant_wav)
            f_f = extract_acoustic_features(s_f, sr_f, screening_score=0.8)
            f_h = extract_acoustic_features(s_h, sr_h, screening_score=0.4)

            self.assertGreater(f_f["voiced_ratio"], f_h["voiced_ratio"] + 0.3)
            self.assertGreater(f_h["pause_ratio"], f_f["pause_ratio"] + 0.3)
            self.assertGreater(f_f["spectral_centroid_hz"], f_h["spectral_centroid_hz"])

    def test_ridge_model_learns_reading_scores_and_exports_csv(self) -> None:
        rows = []
        targets = []
        for idx, (duty, screen) in enumerate([(0.3, 0.3), (0.45, 0.5), (0.6, 0.65), (0.75, 0.8), (0.85, 0.92)]):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / f"s_{idx}.wav"
                _write_synth_wav(p, sr=8000, duration=1.0, speech_duty=duty, freq_hz=300 + idx * 40)
                s, sr = read_wav_mono(p)
                rows.append(extract_acoustic_features(s, sr, screening_score=screen))
                targets.append(40.0 + 50.0 * screen + 15.0 * duty)

        model = RidgeFluencyModel(alpha=0.5).fit(rows, targets)
        preds = model.predict(rows)
        mae = sum(abs(p - y) for p, y in zip(preds, targets)) / len(targets)
        self.assertLess(mae, 3.0)
        self.assertGreater(len(model.feature_importance()), 5)

        with tempfile.TemporaryDirectory() as td:
            out = export_submission([f"c_{i}" for i in range(len(preds))], preds, Path(td) / "sub.csv")
            with out.open(encoding="utf-8") as f:
                data = list(csv.reader(f))
            self.assertEqual(data[0], ["child_id", "reading_score"])
            self.assertEqual(len(data), len(preds) + 1)


if __name__ == "__main__":
    unittest.main()
