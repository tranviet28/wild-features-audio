# Where the Wild Features Are — Hexa-Backbone Child-Speech, Psychometric 2PL-IRT & TabPFN-v2 Stack

Built for **DrivenData × MIT Gabrieli Lab / FSU: Where the Wild Features Are** (`$50,000 USD` CASH, Phase 1 deadline Jan 19, 2027).

> **Attribution Notice (`Prior Labs License 1.1`, Paragraph 10):** Built with PriorLabs-TabPFN (`tabpfn==2.1.3`, `TabPFN v2`).

## Live Leaderboard & Strictly Nested-OOF Progression (100% Zero Test-Set Leakage & Rule-4 Test-Sample Independent)
- **`v1` (`id-9413`)**: Metadata + clip duration (`GroupKFold R² = 0.1507`) → **Public LB `R² = 0.3033` (`#178`)**
- **`v2` (`id-9416`)**: Fold-internal IRT item difficulty + latency z-scores + SVD (`GroupKFold R² = 0.1602`) → **Public LB `R² = 0.3167` (`#157`)**
- **`v4` (`id-9524`)**: Forward-selected `.flac` prosody & pause biomarkers (`GroupKFold R² = 0.1790`) → **Public LB `R² = 0.3226` (`#152`)**
- **`v6` (`id-9546`)**: 3-branch 2PL-IRT + band-safe `ΔMFCC` + `WAV2VEC2_ASR_BASE_960H` CTC & residual-boosted L6/L9 speech embeddings (`GroupKFold R² = 0.1973`, `5×5-RKF R² = 0.2524`) → **Public LB `R² = 0.3573` (`#106`)**
- **`v8 Super-Omni` (`id-9586`)**: 5-View Late-Fusion adding DrivenData's child-tuned IPA model `drivendata/pasketti-phonetic` (`WavLM-Large` 24-layer `10,496d` speech manifold), Dual-ASR Continuous 2PL-IRT, and Log-Target Duan Smearing (`Strictly Nested-OOF GKF = 0.1934`, `5×5-RKF = 0.2551`) → **Public LB `R² = 0.3698` (`#88`, +90 ranks gained)**
- **`v10.5 Penta-Backbone + GPU GatedResNet` (`id-9729`)**: Adds `openai/whisper-small.en` (`MIT`), `Peacockery/hubert-base-phoneme-en` (`Apache-2.0`), `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT`), `9,000 Hz` Nyquist-matched child `F0`/`HNR`/LPC `F3`, Quad-ASR Continuous MAP 2PL-IRT, 3-Seed SWA PyTorch CUDA `GatedTabAudioResNet`, 7-Channel Item Tensor, and View G CAT Item-Adjusted Residuals (`Strictly Nested-OOF GKF = 0.2202`, `5×5-RKF = 0.2625`) → **Public LB `R² = 0.3718`**
- **`v12b Hexa-Backbone + PriorLabs-TabPFN v2` (`id-9766`, Active Best)**: Adds DrivenData's 1st-place Word-Track child-speech audio-lexical encoder `drivendata/pasketti-word` (`Qwen3-ASR-1.7B` 24-layer `Qwen3AudioTower` + `embed_tokens`, `Apache-2.0`), non-score-wiped prompt/Nyquist-deconfounded `34,816d` Hexa-Backbone speech manifold (`clean_audio_fold`), CUDA `PriorLabs-TabPFN v2` (`tabpfn==2.1.3`) residual audio heads, and Forum-Aligned (`Thread #125`) Shared-School inference (`Strictly Nested-OOF GKF = 0.2199`, `5×5-RKF = 0.2659`) → **Public LB `R² = 0.3811` (`#72/#74`, `+0.0093` over `v10.5` and `+104` ranks over `v1`!)**
- **`v13 Diagnostic Ablation` (`id-9777`)**: Tested unclipped `View-I` recording-silence/burst contrast + 1-repeat LoRA (`Public LB R² = 0.3568`); forensic audit isolated unclipped `|z_te| = 9.05 .. 13.42` proctor recording-tail outliers (`trailing_silence_sec`, `num_bursts`, `pextra_m_sent`) vs within-school sign-consistent biological markers (`pwsim_sd_all`, `pgsim_sd_all`, `pwg_m_c0`, `wnll_c1_m_c0`).

## Reproducible End-to-End Pipeline
1. `python extract_audio_features.py` — Prosody, VAD, pause ratios, speech bursts (`data/audio_features.csv`).
2. `python extract_rhythm_mfcc.py` — `3.5–8 Hz` syllabic modulation & `80–5,400 Hz` band-limited `ΔMFCC`/`ΔΔMFCC` dynamics (`data/rhythm_mfcc_features.csv`).
3. `python extract_w2v_ctc_emb.py` — GPU `WAV2VEC2_ASR_BASE_960H` CTC forced-alignment & L6/L9/L12 embeddings (`data/w2v_clip_features.csv`, `data/w2v_student_task_emb.npz`).
4. `python extract_pasketti_child.py` — GPU `drivendata/pasketti-phonetic` (`WavLMForCTC`) child-IPA alignment & task/score-conditioned L12/L18/L22 embeddings (`data/pasketti_clip_features.csv`, `data/pasketti_student_emb.npz`).
5. `python extract_whisper_teacher_forced.py` — Dynamic-length `CUDA-STFT` parallel teacher-forced `openai/whisper-small.en` lexical/morphosyntactic recall & `Enc-L6`/`Enc-L12`/`Dec-L12` cross-attention embeddings (`data/whisper_clip_features.csv`, `data/whisper_student_emb.npz`).
6. `python extract_v10_paralinguistic_xvec.py` — GPU `Peacockery/hubert-base-phoneme-en` (`Apache-2.0`) + `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`MIT`) + `9,000 Hz` Nyquist-matched child `F0`, `HNR`, and LPC vocal-tract formants (`data/paralinguistic_clip_features.csv`, `data/paralinguistic_student_emb.npz`).
7. `python extract_v12_pasketti_word_tower.py` — Pure-PyTorch GPU `drivendata/pasketti-word` (`Qwen3-ASR-1.7B` `Qwen3AudioTower` 24-layer child-speech encoder, `Apache-2.0`) lexical-token cosine alignment & `L12`/`L24`/`Proj-2048` manifolds (`data/pasketti_word_clip_features.csv`, `data/pasketti_word_student_emb.npz`, `data/pasketti_word_all_clips_fp16.npz`).
8. `python train_v11_tabpfn_grandmaster.py && python train_v12_clip_mil_hexa_grandmaster.py && python fuse_v12b_top15_breakthrough.py && python select_best_v12b_submission.py` — Zero-leakage 30-fold Hexa-Backbone + TabPFN-v2 Pareto ensemble (`data/submission_v12b_hexa_top15.csv`, **Public LB `R² = 0.3811`**).

## Unit Tests
```bash
python -m unittest discover -s tests -v
```
