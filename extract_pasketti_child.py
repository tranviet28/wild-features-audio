"""
GPU Child-Speech Phonetic & Acoustic-Phonological Extractor (`drivendata/pasketti-phonetic`)
for DrivenData `Where the Wild Features Are` ($50,000 USD).

Uses DrivenData's 1st-place Children's IPA ASR model (`WavLMForCTC`, 24 layers, 1024d, 55 child-IPA tokens)
running solo in native FP32 on GTX 1050 Ti (<2.3 GB VRAM, zero PCIe paging) with length-sorted batching.

Outputs:
  1. `data/pasketti_clip_features.csv` (24,518 clips):
     - Exact child-IPA CTC forced-alignment NLL (`pask_ctc_nll`) against native-mapped IPA target
     - Canonical child-IPA global similarity (`pask_global_sim`)
     - Proctor-invariant best-window child-IPA similarity (`pask_window_sim`)
     - Developmental phonological-class skeleton similarity (`pask_skel_sim`)
     - Word/token boundary count, child phoneme speaking rate (`pask_ipa_per_sec`), onset, active span
     - Child-IPA posterior confidence (`pask_conf`), frame entropy (`pask_ent`), vowel/consonant ratio,
       repetition/stutter ratio, and extra-speech (proctor/chatter) ratio
  2. `data/pasketti_student_emb.npz` (902 students):
     - `emb_task_mean`: (902, 3 tasks, 3 layers [L12, L18, L22], 1024d) + `emb_task_cnt`: (902, 3)
     - `emb_score_mean`: (902, 2 score_bins [c0, c1], 3 layers [L12, L18, L22], 1024d) + `emb_score_cnt`: (902, 2)
"""
from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import math
import os
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Block TensorFlow import inside transformers (saves 45s startup + 1.5 GB RAM)
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HOME"] = r"D:\kiem_tien_ai\du an\.cache\hf"
os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import eng_to_ipa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import WavLMForCTC

PASKETTI_SNAP = (
    r"D:\kiem_tien_ai\du an\.cache\hf\hub\models--drivendata--pasketti-phonetic"
    r"\snapshots\675dfe392a2af7050f1374eeab4458cb1f003b3e"
)

IPA_VOWELS = set("aeiouæɑɔəɚɛɪʊʌɐ")

# Developmental phonological equivalence classes (stops, fricatives, liquids/glides, vowels)
DEV_SKEL_MAP = str.maketrans({
    "b": "p", "d": "t", "g": "k", "ɟ": "k",
    "v": "f", "z": "s", "ð": "t", "θ": "s",
    "ʒ": "ʃ", "ʤ": "ʧ", "ç": "ʃ", "ʝ": "j", "χ": "h",
    "ŋ": "n", "m": "n",
    "ɹ": "r", "ʁ": "r", "ɫ": "l", "ɬ": "l", "ɾ": "t",
    "ɑ": "a", "æ": "a", "ɐ": "ə", "ʌ": "ə", "ɚ": "ə",
    "ɪ": "i", "ɛ": "e", "ʊ": "u", "ɔ": "o",
})


def canon_ipa(s: str) -> str:
    """Normalizes both pasketti IPA output and eng_to_ipa reference into identical canonical IPA."""
    s = s.replace("|", " ").lower()
    # Remove tie-bars, length marks, nasalization, glottal stops, stress/punct
    for ch in ("\u0361", "͡", "ː", "̃", "ʔ", "'", "ˈ", "ˌ", "*"):
        s = s.replace(ch, "")
    s = s.replace("ɚ", "ər")
    s = (
        s.replace("ɹ", "r")
        .replace("ʁ", "r")
        .replace("ɫ", "l")
        .replace("ɬ", "l")
        .replace("ɾ", "d")
        .replace("ɑ", "a")
        .replace("ɐ", "ə")
        .replace("ʌ", "ə")
        .replace("tʃ", "ʧ")
        .replace("dʒ", "ʤ")
    )
    return re.sub(r"\s+", " ", s).strip()


def to_dev_skeleton(canon: str) -> str:
    s = canon.replace(" ", "").translate(DEV_SKEL_MAP)
    return re.sub(r"(.)\1+", r"\1", s)


def text_to_pasketti_ctc_ids(txt: str, vocab: Dict[str, int]) -> Tuple[List[int], str, str]:
    """
    Converts expected_text -> (pasketti CTC token IDs, canonical IPA ref, dev skeleton ref).
    Handles the single OOV compound 'windowsill' cleanly.
    """
    if not txt:
        return [], "", ""
    clean_txt = re.sub(r"\bwindowsill\b", "window sill", txt, flags=re.IGNORECASE)
    raw_ipa = eng_to_ipa.convert(clean_txt, stress_marks=False, keep_punct=False).replace("*", "")
    c_ref = canon_ipa(raw_ipa)
    sk_ref = to_dev_skeleton(c_ref)

    # Map eng_to_ipa symbols to pasketti-phonetic's native emission alphabet for exact CTC alignment
    p_str = raw_ipa.strip()
    p_str = p_str.replace("ər", "ɚ")
    p_str = (
        p_str.replace("aɪ", "ɑ͡ɪ")
        .replace("aʊ", "ɑ͡ʊ")
        .replace("oʊ", "o͡ʊ")
        .replace("eɪ", "e͡ɪ")
        .replace("ɔɪ", "ɔ͡ɪ")
    )
    p_str = p_str.replace("a", "ɑ").replace("r", "ɹ")
    p_str = re.sub(r"\s+", "|", p_str)
    ids = [vocab[ch] for ch in p_str if ch in vocab and vocab[ch] != 0]
    return ids, c_ref, sk_ref


def best_window_ipa_sim(hyp_canon: str, ref_canon: str) -> float:
    """Proctor-invariant sliding-window similarity over canonical child IPA."""
    hc = hyp_canon.replace(" ", "")
    rc = ref_canon.replace(" ", "")
    if not rc or not hc:
        return 0.0
    if len(hc) <= len(rc) + 2:
        return float(difflib.SequenceMatcher(None, hc, rc, autojunk=False).ratio())

    best = difflib.SequenceMatcher(None, hc, rc, autojunk=False).ratio()
    L = len(rc)
    for wlen in {max(1, int(0.80 * L)), L, min(len(hc), int(1.25 * L))}:
        step = max(1, wlen // 4)
        for start in range(0, max(1, len(hc) - wlen + 1), step):
            sub = hc[start : start + wlen]
            sc = difflib.SequenceMatcher(None, sub, rc, autojunk=False).ratio()
            if sc > best:
                best = sc
    return float(best)


def trim_and_normalize(y: np.ndarray, sr: int = 16000, task: str = "") -> Tuple[np.ndarray, float]:
    """
    Excises dead silence & long pauses (>200ms) while preserving 80ms natural margins around every
    speech burst, and tail-anchors if active vocalization exceeds max_sec (3.4s for 1-word
    blending/deletion, 5.2s for sentence_repetition) so child responses at the end of 10-25s clips
    are NEVER truncated! Then applies Wav2Vec2FeatureExtractor zero-mean unit-variance normalization.
    """
    max_sec = 5.2 if task == "sentence_repetition" else 3.4
    max_samples = int(sr * max_sec)

    if len(y) < 800:
        arr = y if len(y) > 0 else np.zeros((800,), dtype=np.float32)
        lead_sec = 0.0
    else:
        fl, hl = 400, 160  # 25ms frame, 10ms hop
        nf = 1 + (len(y) - fl) // hl
        frames = np.lib.stride_tricks.as_strided(
            y, shape=(nf, fl), strides=(y.strides[0] * hl, y.strides[0])
        )
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        noise_floor = float(np.percentile(rms, 15))
        peak = float(np.percentile(rms, 95))
        thr = max(0.0035, noise_floor * 2.0, peak * 0.06)
        active = rms >= thr
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            arr = y[:3200]
            lead_sec = 0.0
        else:
            lead_sec = max(0, int(idx[0]) - 6) * 0.010
            # Dilate active mask by +-8 frames (80ms) to merge intra-word stops & preserve plosive onsets
            dil = np.convolve(active.astype(np.int32), np.ones(17, dtype=np.int32), mode="same") > 0
            # Extract contiguous active speech bursts, excising dead pauses > 160ms
            diff = np.diff(dil.astype(np.int8), prepend=0, append=0)
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            pieces = []
            gap_pad = np.zeros((int(sr * 0.06),), dtype=np.float32)  # 60ms separator between bursts
            for si, ei in zip(starts, ends):
                s_samp = max(0, si * hl)
                e_samp = min(len(y), ei * hl + fl)
                if e_samp > s_samp:
                    if pieces:
                        pieces.append(gap_pad)
                    pieces.append(y[s_samp:e_samp])
            arr = np.concatenate(pieces) if pieces else y[:3200]
            # Tail-anchor: in long clips with proctor instructions first, child's final answer is at the tail!
            if len(arr) > max_samples:
                arr = arr[-max_samples:]

    arr = arr.astype(np.float32, copy=False)
    mean = float(np.mean(arr))
    var = float(np.var(arr))
    normed = (arr - mean) / math.sqrt(var + 1e-7)
    return normed.astype(np.float32, copy=False), lead_sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=0, help="Process only N clips for verification")
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"

    vocab: Dict[str, int] = json.loads((Path(PASKETTI_SNAP) / "vocab.json").read_text(encoding="utf-8"))
    id_to_tok = {v: k for k, v in vocab.items()}

    all_sids: List[str] = []
    for fn in ("train_student_metadata.csv", "test_student_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_sids.append(r["subject_id"])
    sid_to_idx = {sid: i for i, sid in enumerate(all_sids)}

    # Map filename -> (subject_id, task, expected_text, score_bin)
    meta_map: Dict[str, Tuple[str, str, str, int]] = {}
    unique_texts = set()
    for fn in ("train_clip_metadata.csv", "test_clip_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("expected_text") or "").strip()
                unique_texts.add(txt)
                sc_str = (r.get("item_score") or "").strip()
                try:
                    sc_val = float(sc_str)
                    sbin = 1 if sc_val >= 0.5 else 0
                except ValueError:
                    sbin = -1
                meta_map[r["filename"]] = (r["subject_id"], r["task"], txt, sbin)

    ref_cache: Dict[str, Tuple[List[int], str, str]] = {
        t: text_to_pasketti_ctc_ids(t, vocab) for t in unique_texts
    }

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.76, 0)
    model = WavLMForCTC.from_pretrained(PASKETTI_SNAP, local_files_only=True).to("cuda").eval()
    print(f"Loaded pasketti-phonetic WavLM-Large on CUDA | VRAM={torch.cuda.memory_allocated()/1e6:.1f} MB", flush=True)

    tasks = ["blending", "deletion", "sentence_repetition"]
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_students = len(all_sids)

    # Layers 12, 18, 22 (hidden_states[12], [18], [22], each 1024d)
    emb_task_sum = np.zeros((n_students, 3, 3, 1024), dtype=np.float64)
    emb_task_cnt = np.zeros((n_students, 3), dtype=np.int32)
    emb_score_sum = np.zeros((n_students, 2, 3, 1024), dtype=np.float64)
    emb_score_cnt = np.zeros((n_students, 2), dtype=np.int32)

    clip_rows: List[Tuple] = []

    def process_chunk(chunk: List[Tuple[str, np.ndarray, float]]) -> None:
        chunk.sort(key=lambda x: len(x[1]))
        idx = 0
        while idx < len(chunk):
            # Strict GDDR5-resident batch sizing (<2.2 GB total reserved VRAM on 4 GB WDDM GTX 1050 Ti -> P0 boost, zero PCIe paging!)
            probe_end = min(len(chunk) - 1, idx + 9)
            max_l = len(chunk[probe_end][1])
            if max_l <= 26000:
                bs = 10
            elif max_l <= 48000:
                bs = 6
            else:
                bs = 3
            sub = chunk[idx : idx + bs]
            idx += bs

            B = len(sub)
            L = max(len(x[1]) for x in sub)
            wav_t = torch.zeros((B, L), dtype=torch.float32, device="cuda")
            attn_mask = torch.zeros((B, L), dtype=torch.long, device="cuda")
            in_lens = torch.zeros((B,), dtype=torch.long, device="cuda")
            for b_i, (_, arr, _) in enumerate(sub):
                la = len(arr)
                wav_t[b_i, :la] = torch.from_numpy(arr)
                attn_mask[b_i, :la] = 1
                in_lens[b_i] = la

            with torch.inference_mode():
                out = model(wav_t, attention_mask=attn_mask, output_hidden_states=True)
                out_lens = model._get_feat_extract_output_lengths(in_lens).to(torch.long)
                logits = out.logits  # (B, T, 55)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_probs)
                pred_ids = torch.argmax(logits, dim=-1)

                # Exact child-IPA CTC forced alignment NLL
                target_seqs: List[int] = []
                target_lens: List[int] = []
                valid_ctc: List[int] = []
                for b_i, (fname, _, _) in enumerate(sub):
                    _, _, exp_txt, _ = meta_map.get(fname, ("", "", "", -1))
                    t_ids, _, _ = ref_cache.get(exp_txt, ([], "", ""))
                    out_T = int(out_lens[b_i].item())
                    if len(t_ids) > 0 and out_T > len(t_ids) + 2:
                        target_seqs.extend(t_ids)
                        target_lens.append(len(t_ids))
                        valid_ctc.append(b_i)

                ctc_nll_map: Dict[int, float] = {}
                if valid_ctc:
                    v_idx = torch.tensor(valid_ctc, dtype=torch.long, device="cuda")
                    lp_sub = log_probs.index_select(0, v_idx).transpose(0, 1)  # (T, B_sub, 55)
                    in_l = out_lens.index_select(0, v_idx)
                    tg_t = torch.tensor(target_seqs, dtype=torch.long, device="cuda")
                    tg_l = torch.tensor(target_lens, dtype=torch.long, device="cuda")
                    losses = F.ctc_loss(
                        lp_sub, tg_t, in_l, tg_l, blank=0, reduction="none", zero_infinity=True
                    )
                    losses_np = (losses / tg_l.float()).cpu().numpy()
                    for k_i, b_i in enumerate(valid_ctc):
                        ctc_nll_map[b_i] = float(losses_np[k_i])

                hs = out.hidden_states  # tuple of 25 tensors (B, T, 1024)
                sel_layers = (hs[12], hs[18], hs[22])
                T_max = logits.shape[1]
                t_range = torch.arange(T_max, device="cuda").unsqueeze(0)
                valid_mask = t_range < out_lens.unsqueeze(1)
                speech_mask = valid_mask & (pred_ids > 1)
                has_sp = speech_mask.sum(dim=1, keepdim=True) >= 2
                use_mask = torch.where(has_sp, speech_mask, valid_mask).unsqueeze(-1).float()
                denom = torch.clamp(use_mask.sum(dim=1), min=1.0)

                pooled_layers = [
                    ((lt * use_mask).sum(dim=1) / denom).cpu().numpy() for lt in sel_layers
                ]

                pred_ids_cpu = pred_ids.cpu().numpy()
                out_lens_cpu = out_lens.cpu().numpy()
                max_probs_cpu = torch.max(probs, dim=-1).values.cpu().numpy()
                blank_probs_cpu = probs[:, :, 0].cpu().numpy()
                ent_cpu = (-torch.sum(probs * log_probs, dim=-1)).cpu().numpy()

            for b_i, (fname, _, lead_sec) in enumerate(sub):
                sid, task, exp_txt, sbin = meta_map.get(fname, ("", "", "", -1))
                _, c_ref, sk_ref = ref_cache.get(exp_txt, ([], "", ""))
                T_b = max(1, int(out_lens_cpu[b_i]))
                pids = pred_ids_cpu[b_i, :T_b]
                mprobs = max_probs_cpu[b_i, :T_b]
                bprobs = blank_probs_cpu[b_i, :T_b]
                ents = ent_cpu[b_i, :T_b]

                collapsed: List[str] = []
                prev = -1
                sp_frames: List[int] = []
                for f_i, tok in enumerate(pids):
                    tok_i = int(tok)
                    if tok_i > 1:
                        sp_frames.append(f_i)
                    if tok_i != prev:
                        if tok_i != 0:
                            collapsed.append(id_to_tok.get(tok_i, ""))
                        prev = tok_i

                raw_hyp = "".join(collapsed)
                c_hyp = canon_ipa(raw_hyp)
                sk_hyp = to_dev_skeleton(c_hyp)
                hc_nosp = c_hyp.replace(" ", "")
                rc_nosp = c_ref.replace(" ", "")

                non_empty = 1 if len(hc_nosp) > 0 else 0
                if rc_nosp and hc_nosp:
                    g_sim = float(difflib.SequenceMatcher(None, hc_nosp, rc_nosp, autojunk=False).ratio())
                    w_sim = best_window_ipa_sim(c_hyp, c_ref)
                    sk_sim = float(
                        difflib.SequenceMatcher(None, sk_hyp, sk_ref, autojunk=False).ratio()
                    ) if sk_ref and sk_hyp else g_sim
                else:
                    g_sim, w_sim, sk_sim = 0.0, 0.0, 0.0

                if sp_frames:
                    onset_sec = lead_sec + sp_frames[0] * 0.020
                    span_sec = max(0.040, (sp_frames[-1] - sp_frames[0] + 1) * 0.020)
                    ipa_per_sec = len(hc_nosp) / span_sec
                    conf_sp = float(np.mean(mprobs[sp_frames]))
                    ent_sp = float(np.mean(ents[sp_frames]))
                else:
                    onset_sec = lead_sec
                    span_sec = 0.0
                    ipa_per_sec = 0.0
                    conf_sp = float(np.mean(mprobs))
                    ent_sp = float(np.mean(ents))

                blank_ratio = float(np.mean(bprobs))
                n_vowels = sum(1 for ch in hc_nosp if ch in IPA_VOWELS)
                vowel_ratio = n_vowels / max(len(hc_nosp), 1)
                extra_ratio = max(0.0, (len(hc_nosp) - len(rc_nosp)) / max(len(rc_nosp), 1))

                hyp_words = [w for w in c_hyp.split(" ") if w]
                word_repeats = sum(
                    1 for wi in range(1, len(hyp_words)) if hyp_words[wi] == hyp_words[wi - 1]
                )

                nll = ctc_nll_map.get(b_i, 12.0)

                clip_rows.append((
                    fname,
                    non_empty,
                    len(hc_nosp),
                    round(nll, 4),
                    round(g_sim, 4),
                    round(w_sim, 4),
                    round(sk_sim, 4),
                    round(onset_sec, 4),
                    round(span_sec, 4),
                    round(ipa_per_sec, 4),
                    round(conf_sp, 4),
                    round(ent_sp, 4),
                    round(blank_ratio, 4),
                    round(vowel_ratio, 4),
                    round(extra_ratio, 4),
                    word_repeats,
                ))

                if sid in sid_to_idx:
                    s_i = sid_to_idx[sid]
                    if task in task_to_idx:
                        t_i = task_to_idx[task]
                        emb_task_cnt[s_i, t_i] += 1
                        for l_i in range(3):
                            emb_task_sum[s_i, t_i, l_i] += pooled_layers[l_i][b_i]
                    if sbin in (0, 1):
                        emb_score_cnt[s_i, sbin] += 1
                        for l_i in range(3):
                            emb_score_sum[s_i, sbin, l_i] += pooled_layers[l_i][b_i]
        torch.cuda.empty_cache()

    def save_outputs() -> None:
        out_csv = data_dir / (
            "pasketti_clip_features_dry.csv" if args.dry_run else "pasketti_clip_features.csv"
        )
        header = [
            "filename", "pask_non_empty", "pask_ipa_len", "pask_ctc_nll",
            "pask_global_sim", "pask_window_sim", "pask_skel_sim",
            "pask_onset_sec", "pask_span_sec", "pask_ipa_per_sec",
            "pask_conf", "pask_ent", "pask_blank_ratio",
            "pask_vowel_ratio", "pask_extra_ratio", "pask_word_repeats",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(clip_rows)

        if not args.dry_run:
            t_denom = np.maximum(emb_task_cnt[:, :, None, None], 1).astype(np.float64)
            emb_task_mean = (emb_task_sum / t_denom).astype(np.float32)
            s_denom = np.maximum(emb_score_cnt[:, :, None, None], 1).astype(np.float64)
            emb_score_mean = (emb_score_sum / s_denom).astype(np.float32)
            np.savez_compressed(
                data_dir / "pasketti_student_emb.npz",
                subject_ids=np.array(all_sids),
                tasks=np.array(tasks),
                layers=np.array([12, 18, 22]),
                emb_task_mean=emb_task_mean,
                emb_task_cnt=emb_task_cnt,
                emb_score_mean=emb_score_mean,
                emb_score_cnt=emb_score_cnt,
            )

    processed = 0
    chunk_buf: List[Tuple[str, np.ndarray, float]] = []
    CHUNK_SIZE = 1024

    for tar_name in ("train_audio.tar", "test_audio.tar"):
        tar_path = data_dir / tar_name
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".flac"):
                    continue
                fname = os.path.basename(member.name)
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read()
                tk_name = meta_map.get(fname, ("", "", "", -1))[1]
                try:
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    if arr.ndim > 1:
                        arr = np.mean(arr, axis=1)
                    normed, lead_sec = trim_and_normalize(arr, sr, tk_name)
                except Exception:
                    normed, lead_sec = np.zeros((1600,), dtype=np.float32), 0.0

                chunk_buf.append((fname, normed, lead_sec))
                if args.dry_run and len(chunk_buf) >= args.dry_run:
                    process_chunk(chunk_buf)
                    processed += len(chunk_buf)
                    chunk_buf.clear()
                    break
                if len(chunk_buf) >= CHUNK_SIZE:
                    process_chunk(chunk_buf)
                    processed += len(chunk_buf)
                    chunk_buf.clear()
                    el = time.time() - t0
                    rate = processed / max(el, 1e-6)
                    vram = torch.cuda.max_memory_allocated() / 1e6
                    print(
                        f"[{tar_name}] {processed}/24518 clips ({rate:.1f} clips/s, {el:.0f}s, peakVRAM={vram:.0f}MB)",
                        flush=True,
                    )
                    if processed % 4096 == 0:
                        save_outputs()
        if chunk_buf:
            process_chunk(chunk_buf)
            processed += len(chunk_buf)
            chunk_buf.clear()
        save_outputs()
        if args.dry_run:
            break

    el = time.time() - t0
    print(
        f"DONE pasketti-phonetic: {len(clip_rows)} clips in {el/60:.2f} min "
        f"(peak VRAM={torch.cuda.max_memory_allocated()/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
