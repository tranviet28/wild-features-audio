"""
Single-Pass GPU Deep Speech Extractor (WAV2VEC2_ASR_BASE_960H) for DrivenData ($50,000 USD).
In ONE ~12-minute CUDA pass over all 24,518 .flac clips, extracts:
  1. Exact CTC Forced-Alignment NLL per target char (`torch.nn.functional.ctc_loss`) against `expected_text`
  2. Greedy CTC transcript -> Global similarity, Semi-global best-window similarity (ignores adult proctor speech!),
     Phonetic-class similarity (penalizes B/P, D/T, S/Z, F/V, M/N substitutions less!),
     Stutter/repetition ratio & extra-speech ratio
  3. CTC-based speech onset latency, active speech span, char speaking rate, posterior confidence & frame entropy
  4. Multi-layer Wav2Vec2 Self-Supervised Speech Embeddings (Layers 6, 9, 12) mean-pooled strictly over
     non-blank vocalization frames (isolates spoken content from silence/room tone!), aggregated per student & per task.
"""
from __future__ import annotations

import csv
import difflib
import io
import os
import re
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

# Phonetic equivalence classes so similar sounds (P/B, T/D, K/G, F/V, S/Z) aren't over-penalized
PHONETIC_MAP = str.maketrans({
    "B": "P", "D": "T", "G": "K", "V": "F", "Z": "S",
    "C": "K", "Q": "K", "X": "S", "J": "G", "Y": "I",
    "E": "I", "O": "U",
})


def to_phonetic_skeleton(s: str) -> str:
    s = re.sub(r"[^A-Z ]", "", s.upper()).translate(PHONETIC_MAP)
    # Collapse adjacent duplicates
    return re.sub(r"(.)\1+", r"\1", s.replace(" ", ""))


def best_window_similarity(hyp: str, ref: str) -> float:
    """
    Finds the best matching substring of `hyp` against `ref` so adult proctor
    instructions before/after the child's answer do NOT penalize the child!
    """
    h = hyp.replace("|", " ").strip()
    r = re.sub(r"[^A-Z' ]", "", ref.upper()).strip()
    if not r:
        return 0.0
    if not h:
        return 0.0
    hc = h.replace(" ", "")
    rc = r.replace(" ", "")
    if not hc or not rc:
        return 0.0
    if len(hc) <= len(rc) + 2:
        return difflib.SequenceMatcher(None, hc, rc, autojunk=False).ratio()

    best = difflib.SequenceMatcher(None, hc, rc, autojunk=False).ratio()
    L = len(rc)
    # Slide window of size [0.75*L .. 1.35*L] across hc
    for wlen in {max(1, int(0.8 * L)), L, min(len(hc), int(1.25 * L))}:
        step = max(1, wlen // 4)
        for start in range(0, max(1, len(hc) - wlen + 1), step):
            sub = hc[start : start + wlen]
            sc = difflib.SequenceMatcher(None, sub, rc, autojunk=False).ratio()
            if sc > best:
                best = sc
    return float(best)


def trim_dead_edges(y: np.ndarray, sr: int = 16000) -> Tuple[np.ndarray, float]:
    """Trims dead digital silence at start/end while recording exact trimmed leading offset (sec)."""
    if len(y) < 800:
        return y, 0.0
    fl, hl = 400, 160  # 25ms frame, 10ms hop
    nf = 1 + (len(y) - fl) // hl
    frames = np.lib.stride_tricks.as_strided(y, shape=(nf, fl), strides=(y.strides[0] * hl, y.strides[0]))
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thr = max(0.0035, float(np.percentile(rms, 10)) * 1.8)
    idx = np.flatnonzero(rms >= thr)
    if len(idx) == 0:
        return y[:3200], 0.0
    lead_frames = max(0, int(idx[0]) - 6)
    end_frames = min(nf - 1, int(idx[-1]) + 8)
    s = lead_frames * hl
    e = min(len(y), end_frames * hl + fl)
    trimmed = y[s:e]
    # Cap at 7.5 seconds max to prevent quadratic attention explosion on 20s noise clips
    if len(trimmed) > sr * 7.5:
        trimmed = trimmed[: int(sr * 7.5)]
    return trimmed, lead_frames * 0.010


def main() -> None:
    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"

    # Map filename -> (subject_id, task, expected_text)
    meta_map: Dict[str, Tuple[str, str, str]] = {}
    all_sids = []
    for fn in ("train_student_metadata.csv", "test_student_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_sids.append(r["subject_id"])
    sid_to_idx = {sid: i for i, sid in enumerate(all_sids)}

    for fn in ("train_clip_metadata.csv", "test_clip_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta_map[r["filename"]] = (r["subject_id"], r["task"], (r["expected_text"] or "").strip())

    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    labels = bundle.get_labels()  # ('-', '|', 'E', 'T', 'A', ...)
    char_to_id = {ch: i for i, ch in enumerate(labels)}
    model = bundle.get_model().to("cuda").eval()

    tasks = ["blending", "deletion", "sentence_repetition"]
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_students = len(all_sids)

    # Accumulators for Layers 6, 9, 12 (each 768d) per (student, task)
    emb_sum = np.zeros((n_students, 3, 3, 768), dtype=np.float64)
    emb_cnt = np.zeros((n_students, 3), dtype=np.int32)

    clip_rows: List[Tuple] = []

    def process_chunk(chunk: List[Tuple[str, np.ndarray, float]]) -> None:
        # Sort by waveform length for minimal padding
        chunk.sort(key=lambda x: len(x[1]))
        idx = 0
        while idx < len(chunk):
            max_l = len(chunk[min(len(chunk) - 1, idx + 23)][1])
            bs = 24 if max_l < 40000 else (14 if max_l < 76000 else 8)
            sub = chunk[idx : idx + bs]
            idx += bs

            B = len(sub)
            L = max(len(x[1]) for x in sub)
            wav_t = torch.zeros((B, L), dtype=torch.float32, device="cuda")
            lengths = torch.zeros((B,), dtype=torch.long, device="cuda")
            for b_i, (_, arr, _) in enumerate(sub):
                wav_t[b_i, : len(arr)] = torch.from_numpy(arr)
                lengths[b_i] = len(arr)

            with torch.inference_mode():
                feats, out_lens = model.extract_features(wav_t, lengths=lengths, num_layers=12)
                # feats[5]=L6, feats[8]=L9, feats[11]=L12
                logits = model.aux(feats[11])  # (B, T, C)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_probs)
                pred_ids = torch.argmax(logits, dim=-1)  # (B, T)

                # Prepare batched CTC loss targets
                target_seqs = []
                target_lens = []
                valid_ctc = []
                for b_i, (fname, _, _) in enumerate(sub):
                    _, _, exp_txt = meta_map.get(fname, ("", "", ""))
                    clean_ref = re.sub(r"[^A-Z' ]", "", exp_txt.upper()).strip().replace(" ", "|")
                    t_ids = [char_to_id[c] for c in clean_ref if c in char_to_id]
                    out_T = int(out_lens[b_i].item())
                    if len(t_ids) > 0 and out_T > len(t_ids) + 2:
                        target_seqs.extend(t_ids)
                        target_lens.append(len(t_ids))
                        valid_ctc.append(b_i)

                ctc_nll_map: Dict[int, float] = {}
                if valid_ctc:
                    v_idx = torch.tensor(valid_ctc, dtype=torch.long, device="cuda")
                    lp_sub = log_probs.index_select(0, v_idx).transpose(0, 1)  # (T, B_sub, C)
                    in_l = out_lens.index_select(0, v_idx)
                    tg_t = torch.tensor(target_seqs, dtype=torch.long, device="cuda")
                    tg_l = torch.tensor(target_lens, dtype=torch.long, device="cuda")
                    losses = F.ctc_loss(lp_sub, tg_t, in_l, tg_l, blank=0, reduction="none", zero_infinity=True)
                    losses_np = (losses / tg_l.float()).cpu().numpy()
                    for k_i, b_i in enumerate(valid_ctc):
                        ctc_nll_map[b_i] = float(losses_np[k_i])

                # Pool L6, L9, L12 on GPU per clip over non-blank frames (or all valid frames if blank)
                l6, l9, l12 = feats[5], feats[8], feats[11]
                pred_ids_cpu = pred_ids.cpu().numpy()
                out_lens_cpu = out_lens.cpu().numpy()
                max_probs_cpu = torch.max(probs, dim=-1).values.cpu().numpy()
                ent_cpu = (-torch.sum(probs * log_probs, dim=-1)).cpu().numpy()

                pooled_layers = []
                for layer_t in (l6, l9, l12):
                    # Mask: non-blank & non-space (>1) within out_lens
                    T_max = layer_t.shape[1]
                    t_range = torch.arange(T_max, device="cuda").unsqueeze(0)
                    valid_mask = t_range < out_lens.unsqueeze(1)
                    speech_mask = valid_mask & (pred_ids > 1)
                    # Fallback to valid_mask where speech_mask is empty
                    has_sp = speech_mask.sum(dim=1, keepdim=True) >= 2
                    use_mask = torch.where(has_sp, speech_mask, valid_mask).unsqueeze(-1).float()
                    denom = torch.clamp(use_mask.sum(dim=1), min=1.0)
                    pooled = (layer_t * use_mask).sum(dim=1) / denom
                    pooled_layers.append(pooled.cpu().numpy())

            # Per-clip CPU decoding & fluency metrics
            for b_i, (fname, _, lead_sec) in enumerate(sub):
                sid, task, exp_txt = meta_map.get(fname, ("", "", ""))
                T_b = int(out_lens_cpu[b_i])
                pids = pred_ids_cpu[b_i, :T_b]
                mprobs = max_probs_cpu[b_i, :T_b]
                ents = ent_cpu[b_i, :T_b]

                # Collapse CTC repeats & remove blank (0)
                collapsed = []
                prev = -1
                sp_frames = []
                for f_i, tok in enumerate(pids):
                    if tok > 1:
                        sp_frames.append(f_i)
                    if tok != prev and tok != 0:
                        collapsed.append(labels[tok])
                    prev = int(tok)

                hyp_raw = "".join(collapsed).replace("|", " ").strip()
                hyp_clean = re.sub(r"\s+", " ", hyp_raw)
                ref_clean = re.sub(r"[^A-Z' ]", "", exp_txt.upper()).strip()

                non_empty = 1.0 if len(hyp_clean.replace(" ", "")) > 0 else 0.0
                hc = hyp_clean.replace(" ", "")
                rc = ref_clean.replace(" ", "")

                global_sim = difflib.SequenceMatcher(None, hc, rc, autojunk=False).ratio() if (hc and rc) else 0.0
                win_sim = best_window_similarity(hyp_clean, exp_txt) if non_empty else 0.0
                ph_sim = (
                    difflib.SequenceMatcher(None, to_phonetic_skeleton(hyp_clean), to_phonetic_skeleton(ref_clean), autojunk=False).ratio()
                    if (hc and rc) else 0.0
                )

                # Disfluency / extra speech / stutter repetitions
                len_ratio = len(hc) / max(len(rc), 1)
                disfl_ratio = max(0.0, len_ratio - 1.0)
                words = hyp_clean.split()
                rep_cnt = sum(1 for w_i in range(1, len(words)) if words[w_i] == words[w_i - 1])

                if sp_frames:
                    ctc_onset = lead_sec + sp_frames[0] * 0.020
                    ctc_span = max(0.04, (sp_frames[-1] - sp_frames[0] + 1) * 0.020)
                    ctc_conf = float(np.mean(mprobs[sp_frames]))
                    ctc_ent = float(np.mean(ents[sp_frames]))
                    chars_per_sec = len(hc) / ctc_span
                else:
                    ctc_onset = lead_sec + T_b * 0.020
                    ctc_span = 0.0
                    ctc_conf = 0.0
                    ctc_ent = float(np.mean(ents)) if T_b > 0 else 0.0
                    chars_per_sec = 0.0

                ctc_nll = ctc_nll_map.get(b_i, 8.0)

                clip_rows.append((
                    fname,
                    round(non_empty, 1),
                    round(global_sim, 4),
                    round(win_sim, 4),
                    round(ph_sim, 4),
                    round(ctc_nll, 4),
                    round(ctc_conf, 4),
                    round(ctc_ent, 4),
                    round(ctc_onset, 4),
                    round(ctc_span, 4),
                    round(chars_per_sec, 3),
                    round(len_ratio, 4),
                    round(disfl_ratio, 4),
                    float(rep_cnt),
                ))

                if sid in sid_to_idx and task in task_to_idx and non_empty > 0.5:
                    si = sid_to_idx[sid]
                    ti = task_to_idx[task]
                    emb_sum[si, ti, 0] += pooled_layers[0][b_i]
                    emb_sum[si, ti, 1] += pooled_layers[1][b_i]
                    emb_sum[si, ti, 2] += pooled_layers[2][b_i]
                    emb_cnt[si, ti] += 1

    processed = 0
    for tar_name in ("train_audio.tar", "test_audio.tar"):
        chunk: List[Tuple[str, np.ndarray, float]] = []
        with tarfile.open(data_dir / tar_name, "r") as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".flac"):
                    continue
                fname = os.path.basename(m.name)
                raw = tf.extractfile(m).read()
                y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                if y.ndim > 1:
                    y = y.mean(axis=1)
                trimmed, lead_sec = trim_dead_edges(y, sr)
                chunk.append((fname, trimmed, lead_sec))
                if len(chunk) >= 768:
                    process_chunk(chunk)
                    processed += len(chunk)
                    chunk.clear()
                    print(f"  [{tar_name}] processed {processed}/24518 clips ({time.time()-t0:.1f}s)", flush=True)
        if chunk:
            process_chunk(chunk)
            processed += len(chunk)
            chunk.clear()
            print(f"  [{tar_name}] DONE -> {processed}/24518 clips ({time.time()-t0:.1f}s)", flush=True)

    # Save per-clip CSV
    out_csv = data_dir / "w2v_clip_features.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "filename", "non_empty", "global_sim", "window_sim", "phonetic_sim",
            "ctc_nll", "ctc_conf", "ctc_ent", "ctc_onset_sec", "ctc_span_sec",
            "phonemes_per_sec", "len_ratio", "disfluency_ratio", "word_repeats",
        ])
        w.writerows(clip_rows)

    # Normalize student embeddings by count
    denom = np.maximum(emb_cnt[:, :, None, None], 1)
    emb_mean = (emb_sum / denom).astype(np.float32)  # (902, 3, 3, 768)
    np.savez_compressed(
        data_dir / "w2v_student_task_emb.npz",
        subject_ids=np.array(all_sids),
        tasks=np.array(tasks),
        emb_mean=emb_mean,
        emb_cnt=emb_cnt,
    )
    print(f"ALL DONE: {len(clip_rows)} clips + {n_students} student embeddings in {(time.time()-t0)/60:.2f} min!")


if __name__ == "__main__":
    main()
