# Where the Wild Features Are — 7-View Penta-Backbone Child-Speech & Psychometric 2PL-IRT Stack

Built for **DrivenData × MIT Gabrieli Lab / FSU: Where the Wild Features Are** (`$50,000 USD` CASH, Phase 1 deadline Jan 19, 2027).

## Live Leaderboard & Strictly Nested-OOF Progression (Zero Test-Set Leakage)
- **`v1` (`id-9413`)**: Metadata + clip duration (`GroupKFold R² = 0.1507`) → **Public LB `R² = 0.3033` (`#178`)**
- **`v2` (`id-9416`)**: Fold-internal IRT item difficulty + latency z-scores + SVD (`GroupKFold R² = 0.1602`) → **Public LB `R² = 0.3167` (`#157`)**
- **`v4` (`id-9524`)**: Forward-selected `.flac` prosody & pause biomarkers (`GroupKFold R² = 0.1790`) → **Public LB `R² = 0.3226` (`#152`)**
- **`v6` (`id-9546`)**: 3-branch 2PL-IRT + band-safe `ΔMFCC` + `WAV2VEC2_ASR_BASE_960H` CTC & residual-boosted L6/L9 speech embeddings (`GroupKFold R² = 0.1973`, `5×5-RKF R² = 0.2524`) → **Public LB `R² = 0.3573` (`#106`)**
- **`v8 Super-Omni` (`id-9586`)**: 5-View Late-Fusion adding DrivenData's child-tuned IPA model `drivendata/pasketti-phonetic` (`WavLM-Large` 24-layer `10,496d` speech manifold), Dual-ASR Continuous 2PL-IRT, and Log-Target Duan Smearing (`InSample GKF = 0.2087`, `Strictly Nested-OOF GKF = 0.1934`, `5×5-RKF = 0.2551`) → **Public LB `R² = 0.3698` (`#88`, +90 ranks gained)**
- **`v9 Tri-Backbone`**: Dynamic-Length `CUDA-STFT` Parallel Teacher-Forced `openai/whisper-small.en` (`24,518` clips in `19.9 min` on GTX 1050 Ti) + Prompt-Deconfounded (`E - P @ M_word`) & Nyquist-Domain-Centered Speech Manifold (`0.1379 → 0.1515` pure-audio GKF!) + Administered Start-Point Difficulty Calibration (`r = -0.415` on KTEA-3 deletion residuals) + Cross-Modal Latent `deletion_theta` Imputer (`InSample GKF = 0.2186`, `Strictly Nested-OOF GKF = 0.2128`, `5×5-RKF = 0.2615`).
- **`v10.5 Penta-Backbone + GPU GatedResNet`**: Adds `Peacockery/hubert-base-phoneme-en` (`apache-2.0` CMU ARPAbet CTC, `hub_gsim` `r = +0.3445`, `r_resid = +0.1131`), `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT` speech prosody), `9,000 Hz` Nyquist-Matched Child Fundamental Pitch `F0` (`f0_child_iqr_c0` `r_resid = -0.1100`), `HNR`, & LPC Vocal-Tract Formant `F3`, Quad-ASR Continuous MAP 2PL-IRT, 3-Seed SWA PyTorch CUDA `GatedTabAudioResNet`, 7-Channel Quad-ASR Item Tensor, and View G CAT Item-Adjusted Residuals (**`Strictly Nested-OOF GKF = 0.2215–0.2233` (`+0.0298` over `v8`!), `InSample GKF = 0.2265`, `5×5-RKF = 0.2692`**, Fold 2 `school 8` `+0.0597` lift & Fold 0 `school 5` `+0.0242` lift).

## Reproducible End-to-End Pipeline
1. `python extract_audio_features.py` — Prosody, VAD, pause ratios, speech bursts (`data/audio_features.csv`).
2. `python extract_rhythm_mfcc.py` — `3.5–8 Hz` syllabic modulation & `80–5,400 Hz` band-limited `ΔMFCC`/`ΔΔMFCC` dynamics (`data/rhythm_mfcc_features.csv`).
3. `python extract_w2v_ctc_emb.py` — GPU `WAV2VEC2_ASR_BASE_960H` CTC forced-alignment & L6/L9/L12 embeddings (`data/w2v_clip_features.csv`, `data/w2v_student_task_emb.npz`).
4. `python extract_pasketti_child.py` — GPU `drivendata/pasketti-phonetic` (`WavLMForCTC`) child-IPA alignment & task/score-conditioned L12/L18/L22 embeddings (`data/pasketti_clip_features.csv`, `data/pasketti_student_emb.npz`).
5. `python extract_whisper_teacher_forced.py` — Dynamic-length `CUDA-STFT` parallel teacher-forced `openai/whisper-small.en` lexical/morphosyntactic recall & `Enc-L6`/`Enc-L12`/`Dec-L12` cross-attention embeddings (`data/whisper_clip_features.csv`, `data/whisper_student_emb.npz`).
6. `python extract_v10_paralinguistic_xvec.py` — GPU `Peacockery/hubert-base-phoneme-en` (`apache-2.0`) + `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT`) + `9,000 Hz` Nyquist-matched child `F0`, `HNR`, `adult_pitch_share`, and Order-10 LPC vocal-tract formants (`data/paralinguistic_clip_features.csv`, `data/paralinguistic_student_emb.npz`).
7. `python train_v9_tri_backbone.py && python train_v10_top15_grandmaster.py && python fuse_v10_omni_final.py && python select_best_v10_submissions.py` — Zero-leakage 30-fold 7-View Penta-Backbone ensemble (`data/submission_v10_penta_grandmaster.csv`).

## Unit Tests
```bash
python -m unittest discover -s tests -v
```
