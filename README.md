# Where the Wild Features Are — Multi-Backbone Child-ASR & Psychometric 2PL-IRT Stack

Built for **DrivenData × MIT Gabrieli Lab / FSU: Where the Wild Features Are** (`$50,000 USD` CASH, deadline Jan 19, 2027).

## Live Leaderboard Progression (Zero Test-Set Leakage)
- **`v1` (`id-9413`)**: Metadata + clip duration (`GroupKFold R² = 0.1507`) → **Public LB `R² = 0.3033` (`#178`)**
- **`v2` (`id-9416`)**: Fold-internal IRT item difficulty + latency z-scores + SVD (`GroupKFold R² = 0.1602`) → **Public LB `R² = 0.3167` (`#157`)**
- **`v4` (`id-9524`)**: Forward-selected `.flac` prosody & pause biomarkers (`GroupKFold R² = 0.1790`) → **Public LB `R² = 0.3226` (`#152`)**
- **`v6` (`id-9546`)**: 3-branch 2PL-IRT + band-safe `ΔMFCC` + `WAV2VEC2_ASR_BASE_960H` CTC & residual-boosted L6/L9 speech embeddings (`GroupKFold R² = 0.1973`, `5×5-RKF R² = 0.2524`) → **Public LB `R² = 0.3573` (`#106`)**
- **`v8 Super-Omni` (`id-9586`)**: 5-View Late-Fusion adding DrivenData's child-tuned IPA model `drivendata/pasketti-phonetic` (`WavLM-Large` 24-layer `10,496d` speech manifold + child-IPA blank/consonant/partial-credit biomarkers), Instrument Rank-Gauss & Continuous Dual-ASR MAP 2PL-IRT, Skew-Aware Log-Target Duan Smearing branch, and 5-Channel Item-Routing Tensor (`GroupKFold R² = 0.2087`, `5×5-RKF R² = 0.2551`) → **Public LB `R² = 0.3698` (`#88`, +90 ranks gained)**

## Reproducible Pipeline
1. `python extract_audio_features.py` — Prosody, VAD, pause ratios, speech bursts (`data/audio_features.csv`).
2. `python extract_rhythm_mfcc.py` — Voice-conversion-invariant `3.5–8 Hz` syllabic modulation & `80–5,400 Hz` band-limited `ΔMFCC`/`ΔΔMFCC` articulatory dynamics (`data/rhythm_mfcc_features.csv`).
3. `python extract_w2v_ctc_emb.py` — GPU `WAV2VEC2_ASR_BASE_960H` CTC forced-alignment NLL, proctor-invariant windowed similarity, and non-blank L6/L9/L12 embeddings (`data/w2v_clip_features.csv`, `data/w2v_student_task_emb.npz`).
4. `python extract_pasketti_child.py` — GPU `drivendata/pasketti-phonetic` (`WavLMForCTC`) silence-compacted child-IPA alignment & task/score-conditioned L12/L18/L22 embeddings (`data/pasketti_clip_features.csv`, `data/pasketti_student_emb.npz`).
5. `python train_v8_super_omni.py && python fuse_v8_5view_final.py` — Zero-leakage 30-fold (`5-Fold GroupKFold + 5×5-RepeatedKFold`) 5-View Super-Omni ensemble (`data/submission_v8_super_omni.csv`).

## Unit Tests
```bash
python -m unittest discover -s tests -v
```
