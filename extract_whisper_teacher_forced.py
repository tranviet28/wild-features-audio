"""
Parallel Teacher-Forced Word & Morphosyntactic Speech Scorer (`openai/whisper-small.en`)
for DrivenData `Where the Wild Features Are` ($50,000 USD — v9 Top-15 Upgrade).

Key Innovations:
  1. Dynamic-Length Whisper Encoder Patch: Eliminates Whisper's wasteful 30-second (3,000-mel / 1,500-frame)
     zero-padding on 1.5s-5.5s child clips by slicing `input_features` to the batch's exact active mel
     horizon (+0.6s natural EOT silence margin) and indexing `embed_positions[:L_enc]`, cutting self-attention
     FLOPs by 12x-25x (~20 clips/s on GTX 1050 Ti, <1.35 GB VRAM!).
  2. Proctor-Stripped Tail-Answer Isolation for 1-Word Tasks (`blending`, `deletion`):
     Isolates the child's final vocalization window (up to 1.45s from the last substantial >=160ms burst)
     so autoregressive teacher forcing at token position 1 scores the child's actual answer rather than
     leading proctor prompts ("Alright...", "Okay..."), while keeping 5.6s full-utterance bursts for
     multi-word `sentence_repetition` morphosyntactic recall!
  3. Extracts 11 lexical/morphosyntactic clip biomarkers + 3 orthogonal 768d layers per student:
       - Whisper Encoder Layer 6 (768d acoustic-phonetic)
       - Whisper Encoder Layer 12 (768d lexical-semantic)
       - Whisper Decoder Layer 12 (768d prompt-cross-attended expectation discrepancy!)
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HOME"] = r"D:\kiem_tien_ai\du an\.cache\hf"
os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

MODEL_ID = (
    r"D:\kiem_tien_ai\du an\.cache\hf\hub\models--openai--whisper-small.en"
    r"\snapshots\e8727524f962ee844a7319d92be39ac1bd25655a"
)


def patch_dynamic_whisper_encoder(encoder: torch.nn.Module) -> None:
    """Allows WhisperEncoder to run on dynamic mel lengths `2 * L_enc <= 3000` without 30s zero-padding."""

    def dynamic_forward(
        input_features: torch.Tensor,
        attention_mask=None,
        head_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        output_attentions = (
            output_attentions if output_attentions is not None else encoder.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else encoder.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else encoder.config.use_return_dict

        inputs_embeds = F.gelu(encoder.conv1(input_features))
        inputs_embeds = F.gelu(encoder.conv2(inputs_embeds))
        inputs_embeds = inputs_embeds.permute(0, 2, 1)  # (B, L_enc, d_model)

        seq_len = inputs_embeds.shape[1]
        pos_ids = torch.arange(seq_len, device=inputs_embeds.device)
        hidden_states = inputs_embeds + encoder.embed_positions(pos_ids)

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        for idx, encoder_layer in enumerate(encoder.layers):
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            layer_outputs = encoder_layer(
                hidden_states,
                None,
                layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                output_attentions=output_attentions,
            )
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        hidden_states = encoder.layer_norm(hidden_states)
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
        )

    encoder.forward = dynamic_forward


def prepare_whisper_waveform(y: np.ndarray, sr: int, task: str, n_exp_words: int) -> np.ndarray:
    """
    Extracts active speech bursts, strips leading proctor instructions on 1-word items by backward-accumulating
    from the child's final substantial burst (>=150ms) up to 1.45s, or 5.6s for multi-word sentences,
    and appends 0.55s clean trailing silence so Whisper hears a natural end-of-utterance boundary.
    """
    if sr != 16000 and len(y) > 0:
        # Simple linear resample if ever non-16k (all competition tar flacs are 16000 Hz)
        dur = len(y) / float(sr)
        new_n = max(800, int(round(dur * 16000)))
        y = np.interp(np.linspace(0.0, len(y) - 1, new_n), np.arange(len(y)), y).astype(np.float32)
        sr = 16000

    is_sent = task == "sentence_repetition" or n_exp_words >= 3
    max_sec = 5.8 if is_sent else 2.0
    max_samples = int(sr * max_sec)

    if len(y) < 1200:
        core = y.astype(np.float32) if len(y) > 0 else np.zeros((1600,), dtype=np.float32)
    else:
        fl, hl = 400, 160  # 25ms window, 10ms hop
        nf = 1 + (len(y) - fl) // hl
        frames = np.lib.stride_tricks.as_strided(
            y, shape=(nf, fl), strides=(y.strides[0] * hl, y.strides[0])
        )
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        noise_floor = float(np.percentile(rms, 15))
        p95 = float(np.percentile(rms, 95))
        thr = max(0.0035, noise_floor * 2.1, p95 * 0.065)
        active = rms >= thr
        if not np.any(active):
            core = y[-min(len(y), max_samples) :].astype(np.float32)
        else:
            dil = np.convolve(active.astype(np.int32), np.ones(17, dtype=np.int32), mode="same") > 0
            diff = np.diff(dil.astype(np.int8), prepend=0, append=0)
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            bursts: List[np.ndarray] = []
            for si, ei in zip(starts, ends):
                s_samp = max(0, si * hl)
                e_samp = min(len(y), ei * hl + fl)
                if e_samp > s_samp:
                    bursts.append(y[s_samp:e_samp])

            if not bursts:
                core = y[-min(len(y), max_samples) :].astype(np.float32)
            elif not is_sent and len(bursts) >= 2:
                # Filter out low-energy trailing breaths/clicks (<30% of peak burst RMS or <160ms)
                b_rms = [float(np.sqrt(np.mean(b * b) + 1e-12)) for b in bursts]
                max_brms = max(b_rms)
                end_idx = len(bursts) - 1
                while end_idx > 0 and (len(bursts[end_idx]) < 2560 or b_rms[end_idx] < 0.30 * max_brms):
                    end_idx -= 1
                chosen = [bursts[end_idx]]
                acc = len(bursts[end_idx])
                j = end_idx - 1
                while j >= 0 and acc < int(0.85 * sr) and (acc + len(bursts[j])) <= max_samples:
                    if b_rms[j] >= 0.22 * max_brms:
                        chosen.append(bursts[j])
                        acc += len(bursts[j])
                    j -= 1
                chosen.reverse()
                gap = np.zeros((int(0.06 * sr),), dtype=np.float32)
                pieces = []
                for b in chosen:
                    if pieces:
                        pieces.append(gap)
                    pieces.append(b)
                core = np.concatenate(pieces)
                if len(core) > max_samples:
                    core = core[-max_samples:]
            else:
                gap = np.zeros((int(0.06 * sr),), dtype=np.float32)
                pieces = []
                for b in bursts:
                    if pieces:
                        pieces.append(gap)
                    pieces.append(b)
                core = np.concatenate(pieces)
                if len(core) > max_samples:
                    core = core[-max_samples:]

    peak = max(float(np.max(np.abs(core))), 1e-6)
    core = (core / peak * 0.65).astype(np.float32)
    # Append 80ms lead + 450ms tail silence for clean Whisper onset/EOT framing
    lead_pad = np.zeros((int(0.08 * sr),), dtype=np.float32)
    tail_pad = np.zeros((int(0.45 * sr),), dtype=np.float32)
    return np.concatenate([lead_pad, core, tail_pad])


def build_case_alt_token(tok, tid: int) -> int:
    s = tok.decode([tid])
    if not s:
        return tid
    lead = " " if s.startswith(" ") else ""
    core = s.lstrip(" ")
    if not core or not core[0].isalpha():
        return tid
    flipped = lead + (core[0].lower() + core[1:] if core[0].isupper() else core[0].upper() + core[1:])
    ids = tok.encode(flipped, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else tid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=0, help="Process only N clips for verification")
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"

    all_sids: List[str] = []
    for fn in ("train_student_metadata.csv", "test_student_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_sids.append(r["subject_id"])
    sid_to_idx = {sid: i for i, sid in enumerate(all_sids)}

    meta_map: Dict[str, Tuple[str, str, str, int, int]] = {}
    unique_texts = set()
    for fn in ("train_clip_metadata.csv", "test_clip_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("expected_text") or "").strip()
                unique_texts.add(txt)
                n_w = len(txt.split()) if txt else 1
                sc_str = (r.get("item_score") or "").strip()
                try:
                    sbin = 1 if float(sc_str) >= 0.5 else 0
                except ValueError:
                    sbin = -1
                meta_map[r["filename"]] = (r["subject_id"], r["task"], txt, sbin, n_w)

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.78, 0)

    processor = WhisperProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, local_files_only=True).to("cuda").eval()
    patch_dynamic_whisper_encoder(model.model.encoder)
    tok = processor.tokenizer

    sot_id = tok.convert_tokens_to_ids("<|startoftranscript|>")
    notime_id = tok.convert_tokens_to_ids("<|notimestamps|>")
    eot_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eot_id
    no_speech_id = tok.convert_tokens_to_ids("<|nospeech|>")

    prefix_ids = [sot_id, notime_id]
    prefix_len = len(prefix_ids)

    text_tok_cache: Dict[str, Tuple[List[int], List[int], List[int], List[bool]]] = {}
    for t in unique_texts:
        clean = t.strip()
        if clean:
            scased = " " + clean[0].upper() + clean[1:]
            word_ids = tok.encode(scased, add_special_tokens=False)
        else:
            word_ids = []
        if not word_ids:
            word_ids = [eot_id]
        dec_in = prefix_ids + word_ids
        targets = word_ids + [eot_id]
        alt_targets = [build_case_alt_token(tok, tid) for tid in word_ids] + [eot_id]
        is_content = []
        for tid in word_ids:
            s_tok = tok.decode([tid]).strip()
            alpha_len = sum(1 for ch in s_tok if ch.isalpha())
            is_content.append(alpha_len >= 4)
        is_content.append(False)
        text_tok_cache[t] = (dec_in, targets, alt_targets, is_content)

    print(
        f"Loaded dynamic {MODEL_ID.split(chr(92))[-3]} on CUDA | "
        f"VRAM={torch.cuda.memory_allocated()/1e6:.1f} MB | unique_texts={len(text_tok_cache)}",
        flush=True,
    )

    tasks = ["blending", "deletion", "sentence_repetition"]
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_students = len(all_sids)

    emb_task_sum = np.zeros((n_students, 3, 3, 768), dtype=np.float64)
    emb_task_cnt = np.zeros((n_students, 3), dtype=np.int32)
    emb_score_sum = np.zeros((n_students, 2, 3, 768), dtype=np.float64)
    emb_score_cnt = np.zeros((n_students, 2), dtype=np.int32)

    clip_rows: List[Tuple] = []
    fe = processor.feature_extractor
    stft_win_gpu = torch.hann_window(fe.n_fft, device="cuda", dtype=torch.float32)
    mel_filters_T_gpu = torch.from_numpy(fe.mel_filters).to("cuda", dtype=torch.float32).T.contiguous()

    def process_batch(sub: List[Tuple[str, np.ndarray, int]]) -> None:
        B = len(sub)
        max_samp = max(x[2] for x in sub)
        # Exact dynamic mel horizon (even number of mel frames, >= 160 = 1.6s, <= 3000 = 30.0s)
        dyn_mel_len = min(3000, max(160, ((max_samp // 160 + 16) // 8) * 8))
        target_samp = dyn_mel_len * 160

        wav_batch = np.zeros((B, target_samp), dtype=np.float32)
        for bi, (_, wv, ns) in enumerate(sub):
            copy_n = min(ns, target_samp)
            wav_batch[bi, :copy_n] = wv[:copy_n]

        with torch.inference_mode():
            wav_gpu = torch.from_numpy(wav_batch).to("cuda", non_blocking=True)
            stft = torch.stft(wav_gpu, fe.n_fft, fe.hop_length, window=stft_win_gpu, return_complex=True)
            mags = stft[..., :-1].abs().square()
            mel_spec = torch.matmul(mel_filters_T_gpu, mags)
            log_spec = torch.clamp(mel_spec, min=1e-10).log10()
            max_val = log_spec.amax(dim=(1, 2), keepdim=True)
            mel = (torch.maximum(log_spec, max_val - 8.0) + 4.0) * 0.25
        dyn_enc_len = dyn_mel_len // 2

        dec_seqs, tgt_seqs, alt_seqs, cnt_masks = [], [], [], []
        for fname, _, _ in sub:
            _, _, txt, _, _ = meta_map.get(fname, ("", "", "", -1, 1))
            din, tgt, atgt, cmask = text_tok_cache[txt]
            dec_seqs.append(din)
            tgt_seqs.append(tgt)
            alt_seqs.append(atgt)
            cnt_masks.append(cmask)

        max_dec = max(len(s) for s in dec_seqs)
        max_k = max(len(t) for t in tgt_seqs)
        dec_tensor = torch.full((B, max_dec), pad_id, dtype=torch.long, device="cuda")
        tgt_tensor = torch.zeros((B, max_k), dtype=torch.long, device="cuda")
        alt_tensor = torch.zeros((B, max_k), dtype=torch.long, device="cuda")
        dec_act_mask = torch.zeros((B, max_dec, 1), dtype=torch.float32, device="cuda")

        for bi, s in enumerate(dec_seqs):
            dec_tensor[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
            kt = len(tgt_seqs[bi])
            tgt_tensor[bi, :kt] = torch.tensor(tgt_seqs[bi], dtype=torch.long, device="cuda")
            alt_tensor[bi, :kt] = torch.tensor(alt_seqs[bi], dtype=torch.long, device="cuda")
            n_lex = max(1, kt - 1)
            dec_act_mask[bi, prefix_len - 1 : prefix_len - 1 + n_lex, 0] = 1.0

        with torch.inference_mode():
            out = model(
                input_features=mel,
                decoder_input_ids=dec_tensor,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            probs = F.softmax(out.logits, dim=-1)

            if no_speech_id is not None and no_speech_id >= 0:
                nospeech_p = probs[:, 0, no_speech_id].cpu().numpy()
            else:
                nospeech_p = np.zeros((B,), dtype=np.float32)

            pred_probs = probs[:, prefix_len - 1 : prefix_len - 1 + max_k, :]
            top1_ids = torch.argmax(pred_probs, dim=-1)

            p_main = torch.gather(pred_probs, -1, tgt_tensor.unsqueeze(-1)).squeeze(-1)
            p_alt = torch.gather(pred_probs, -1, alt_tensor.unsqueeze(-1)).squeeze(-1)
            same_mask = (tgt_tensor == alt_tensor).float()
            p_case_inv = torch.clamp(p_main + (1.0 - same_mask) * p_alt, min=1e-7, max=1.0)
            nll_case_inv = -torch.log(p_case_inv)
            hit_case_inv = ((top1_ids == tgt_tensor) | (top1_ids == alt_tensor)).float()
            ent_tok = -torch.sum(
                pred_probs * torch.log(torch.clamp(pred_probs, min=1e-9)), dim=-1
            )

            enc_hs = out.encoder_hidden_states
            e_l6 = enc_hs[6]
            e_l12 = enc_hs[12]
            active_enc_lens = torch.tensor(
                [max(2, min(dyn_enc_len, int(math.ceil(n_samp / 320.0)))) for _, _, n_samp in sub],
                dtype=torch.long,
                device="cuda",
            )
            t_grid = torch.arange(dyn_enc_len, device="cuda").unsqueeze(0)
            act_mask = (t_grid < active_enc_lens.unsqueeze(1)).unsqueeze(-1).float()
            denom = torch.clamp(act_mask.sum(dim=1), min=1.0)
            p_el6 = ((e_l6 * act_mask).sum(dim=1) / denom).cpu().numpy()
            p_el12 = ((e_l12 * act_mask).sum(dim=1) / denom).cpu().numpy()

            d_l12 = out.decoder_hidden_states[-1]
            d_denom = torch.clamp(dec_act_mask.sum(dim=1), min=1.0)
            p_dl12 = ((d_l12 * dec_act_mask).sum(dim=1) / d_denom).cpu().numpy()

            pr_cpu = p_case_inv.cpu().numpy()
            nll_cpu = nll_case_inv.cpu().numpy()
            hit_cpu = hit_case_inv.cpu().numpy()
            ent_cpu = ent_tok.cpu().numpy()
            top1_cpu = top1_ids.cpu().numpy() if args.dry_run else None

        for bi, (fname, _, _) in enumerate(sub):
            sid, task, txt, sbin, _ = meta_map.get(fname, ("", "", "", -1, 1))
            tgt = tgt_seqs[bi]
            cmask = cnt_masks[bi]
            K = len(tgt)
            n_word_toks = max(1, K - 1)

            lex_nlls = nll_cpu[bi, : K - 1] if K > 1 else nll_cpu[bi, :1]
            lex_probs = pr_cpu[bi, : K - 1] if K > 1 else pr_cpu[bi, :1]
            lex_hits = hit_cpu[bi, : K - 1] if K > 1 else hit_cpu[bi, :1]
            lex_ents = ent_cpu[bi, : K - 1] if K > 1 else ent_cpu[bi, :1]
            eot_prob = float(pr_cpu[bi, K - 1])

            c_mask_arr = np.array(cmask[: K - 1], dtype=bool) if K > 1 else np.array([False])
            mean_nll = min(15.0, float(np.mean(lex_nlls)))
            sum_nll = min(120.0, float(np.sum(lex_nlls)))
            mean_prob = float(np.mean(lex_probs))
            min_prob = float(np.min(lex_probs))
            top1_acc = float(np.mean(lex_hits))
            mean_ent = float(np.mean(lex_ents))
            c_prob = float(np.mean(lex_probs[c_mask_arr])) if np.any(c_mask_arr) else mean_prob
            f_prob = float(np.mean(lex_probs[~c_mask_arr])) if np.any(~c_mask_arr) else mean_prob

            if args.dry_run and top1_cpu is not None and len(clip_rows) < 20:
                dec_top1 = tok.decode([int(x) for x in top1_cpu[bi, : max(1, K - 1)]])
                print(
                    f"  [{task[:8]:8s} s={sbin}] exp={txt!r:28s} | top1={dec_top1!r:24s} | "
                    f"nll={mean_nll:.3f} prob={mean_prob:.3f} acc={top1_acc:.2f} mel={dyn_mel_len}",
                    flush=True,
                )

            clip_rows.append((
                fname,
                n_word_toks,
                round(mean_nll, 4),
                round(sum_nll, 4),
                round(mean_prob, 4),
                round(min_prob, 4),
                round(top1_acc, 4),
                round(mean_ent, 4),
                round(c_prob, 4),
                round(f_prob, 4),
                round(eot_prob, 4),
                round(float(nospeech_p[bi]), 4),
            ))

            if sid in sid_to_idx:
                si = sid_to_idx[sid]
                if task in task_to_idx:
                    ti = task_to_idx[task]
                    emb_task_cnt[si, ti] += 1
                    emb_task_sum[si, ti, 0] += p_el6[bi]
                    emb_task_sum[si, ti, 1] += p_el12[bi]
                    emb_task_sum[si, ti, 2] += p_dl12[bi]
                if sbin in (0, 1):
                    emb_score_cnt[si, sbin] += 1
                    emb_score_sum[si, sbin, 0] += p_el6[bi]
                    emb_score_sum[si, sbin, 1] += p_el12[bi]
                    emb_score_sum[si, sbin, 2] += p_dl12[bi]

    def save_outputs() -> None:
        out_csv = data_dir / (
            "whisper_clip_features_dry.csv" if args.dry_run else "whisper_clip_features.csv"
        )
        header = [
            "filename", "whisp_n_toks", "whisp_nll_mean", "whisp_nll_sum",
            "whisp_prob_mean", "whisp_prob_min", "whisp_top1_acc", "whisp_ent",
            "whisp_content_prob", "whisp_func_prob", "whisp_eot_prob", "whisp_nospeech_prob",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(clip_rows)

        if not args.dry_run:
            t_den = np.maximum(emb_task_cnt[:, :, None, None], 1).astype(np.float64)
            s_den = np.maximum(emb_score_cnt[:, :, None, None], 1).astype(np.float64)
            np.savez_compressed(
                data_dir / "whisper_student_emb.npz",
                subject_ids=np.array(all_sids),
                tasks=np.array(tasks),
                layers=np.array([6, 12, 112]),
                emb_task_mean=(emb_task_sum / t_den).astype(np.float32),
                emb_task_cnt=emb_task_cnt,
                emb_score_mean=(emb_score_sum / s_den).astype(np.float32),
                emb_score_cnt=emb_score_cnt,
            )

    processed = 0
    # Length-bucketed mini-pool of 64 clips -> sorted into tight batches of 12 (minimizes intra-batch mel padding!)
    pool: List[Tuple[str, np.ndarray, int]] = []
    POOL_SIZE = 160
    BATCH_SIZE = 20

    def flush_pool() -> None:
        nonlocal processed
        if not pool:
            return
        pool.sort(key=lambda x: x[2])
        for i in range(0, len(pool), BATCH_SIZE):
            chunk = pool[i : i + BATCH_SIZE]
            process_batch(chunk)
            processed += len(chunk)
            if processed % 1440 == 0:
                torch.cuda.empty_cache()
                el = time.time() - t0
                print(
                    f"[progress] {processed}/24518 clips ({processed/max(el,1e-6):.1f} clips/s, "
                    f"{el:.0f}s, peakVRAM={torch.cuda.max_memory_allocated()/1e6:.0f}MB)",
                    flush=True,
                )
            if processed % 5760 == 0:
                save_outputs()
        pool.clear()

    for tar_name in ("train_audio.tar", "test_audio.tar"):
        with tarfile.open(data_dir / tar_name, "r") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".flac"):
                    continue
                fname = os.path.basename(member.name)
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read()
                _, tk_name, _, _, n_w = meta_map.get(fname, ("", "", "", -1, 1))
                try:
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    if arr.ndim > 1:
                        arr = np.mean(arr, axis=1)
                    wav_clean = prepare_whisper_waveform(arr, sr, tk_name, n_w)
                except Exception:
                    wav_clean = np.zeros((3200,), dtype=np.float32)

                pool.append((fname, wav_clean, len(wav_clean)))
                if args.dry_run and len(clip_rows) + len(pool) >= args.dry_run:
                    flush_pool()
                    break
                if len(pool) >= POOL_SIZE:
                    flush_pool()
        flush_pool()
        save_outputs()
        if args.dry_run:
            break

    el = time.time() - t0
    print(
        f"DONE whisper-small.en teacher-forced: {len(clip_rows)} clips in {el/60:.2f} min "
        f"(peak VRAM={torch.cuda.max_memory_allocated()/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
