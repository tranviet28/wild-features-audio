"""
Backbone #6 (`drivendata/pasketti-word`, `Qwen3-ASR-1.7B` Child-Speech Audio-Lexical Tower)
for DrivenData `Where the Wild Features Are` ($50,000 USD — v12 Top-15 Upgrade).

License: `bigcode-openrail-m` (Official organizer-released child-speech word ASR model, explicitly
approved in Discuss Thread #7 / #125; fine-tuned on 372 hours of >3,600 children's speech).

Architectural Breakthrough:
  Decomposes `drivendata/pasketti-word` into its exact 24-layer `Qwen3ASRAudioEncoder` (`thinker.audio_tower.*`,
  `d_model=1024 -> output_dim=2048`) + `Qwen3` lexical embedding matrix (`thinker.model.embed_tokens.weight`,
  `151,936 x 2,048`), running in ~1.3 GB FP32 VRAM on GTX 1050 Ti with packed zero-padding block-diagonal
  `cu_seqlens` SDPA (~70-100 clips/s -> all 24,518 clips in ~5 minutes!).

Outputs:
  1. `data/pasketti_word_clip_features.csv` (24,518 clips x 10 lexical-alignment & child-word dynamics biomarkers)
  2. `data/pasketti_word_student_emb.npz` (902 students x task/score pooled [L12(1024d), L24(1024d), Proj(2048d)] = 4096d)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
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
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, WhisperFeatureExtractor

from extract_whisper_teacher_forced import prepare_whisper_waveform

TOWER_DIR = Path(r"D:\kiem_tien_ai\du an\.cache\hf\pasketti_word_tower")


def _get_feat_extract_output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
    """Exact official Qwen3-ASR 3x-stride2 Conv2D length formula per 100-mel-frame chunk."""
    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    return output_lengths


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length: int = 1500, channels: int = 1024, max_timescale: float = 10000.0) -> None:
        super().__init__()
        log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2, dtype=torch.float32))
        scaled_time = torch.arange(length, dtype=torch.float32)[:, None] * inv_timescales[None, :]
        pos_emb = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)
        self.register_buffer("positional_embedding", pos_emb, persistent=False)


class Qwen3AudioSelfAttention(nn.Module):
    def __init__(self, d_model: int = 1024, num_heads: int = 16) -> None:
        super().__init__()
        self.embed_dim = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.size(0)
        q = self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        k = self.k_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        v = self.v_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        out = out.squeeze(0).transpose(0, 1).contiguous().view(seq_len, self.embed_dim)
        return self.out_proj(out)


class Qwen3AudioEncoderLayer(nn.Module):
    def __init__(self, d_model: int = 1024, num_heads: int = 16, ffn_dim: int = 4096) -> None:
        super().__init__()
        self.self_attn = Qwen3AudioSelfAttention(d_model, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.final_layer_norm = nn.LayerNorm(d_model)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states, attn_mask)
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = residual + self.fc2(F.gelu(self.fc1(hidden_states)))
        return hidden_states


class Qwen3AudioTower(nn.Module):
    """Exact 24-layer Qwen3-ASR Audio Encoder matching `thinker.audio_tower.*` keys 1-to-1."""

    def __init__(
        self,
        num_mel_bins: int = 128,
        downsample_hidden_size: int = 480,
        d_model: int = 1024,
        encoder_layers: int = 24,
        num_heads: int = 16,
        ffn_dim: int = 4096,
        output_dim: int = 2048,
        max_source_positions: int = 1500,
        n_window: int = 50,
        n_window_infer: int = 800,
    ) -> None:
        super().__init__()
        self.n_window = n_window
        self.n_window_infer = n_window_infer
        self.positional_embedding = SinusoidsPositionEmbedding(max_source_positions, d_model)
        self.conv2d1 = nn.Conv2d(1, downsample_hidden_size, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(downsample_hidden_size, downsample_hidden_size, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(downsample_hidden_size, downsample_hidden_size, 3, 2, padding=1)
        freq_out = (((num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = nn.Linear(downsample_hidden_size * freq_out, d_model, bias=False)
        self.layers = nn.ModuleList([Qwen3AudioEncoderLayer(d_model, num_heads, ffn_dim) for _ in range(encoder_layers)])
        self.ln_post = nn.LayerNorm(d_model)
        self.proj1 = nn.Linear(d_model, d_model)
        self.proj2 = nn.Linear(d_model, output_dim)

    def forward_packed(
        self, mel_list: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """
        Packs a batch of variable-length (128, T_i) mel spectrograms into 100-frame chunks with zero
        cross-clip leakage via exact block-diagonal `cu_seqlens` masking.
        Returns `(h_l12, h_l24_ln, h_proj2048, clip_token_lens)`.
        """
        device = mel_list[0].device
        feat_lens = torch.tensor([m.size(1) for m in mel_list], dtype=torch.long, device=device)
        aftercnn_lens = _get_feat_extract_output_lengths(feat_lens)
        win2 = self.n_window * 2  # 100 mel frames = 1.0s

        chunks: List[torch.Tensor] = []
        chunk_lens_list: List[int] = []
        for m in mel_list:
            T = m.size(1)
            for s in range(0, T, win2):
                ch = m[:, s : s + win2]  # (128, L_ch)
                chunks.append(ch.T)      # (L_ch, 128)
                chunk_lens_list.append(ch.size(1))

        chunk_lengths = torch.tensor(chunk_lens_list, dtype=torch.long, device=device)
        padded_feature = nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)  # (N_ch, 1, 128, <=100)
        feat_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
        max_t_cnn = int(feat_lens_after_cnn.max().item())
        t_idx = torch.arange(max_t_cnn, device=device).unsqueeze(0)
        padded_mask_after_cnn = t_idx < feat_lens_after_cnn.unsqueeze(1)

        x_parts = []
        for p_sub in padded_feature.split(12, dim=0):
            xs = F.gelu(self.conv2d1(p_sub))
            xs = F.gelu(self.conv2d2(xs))
            xs = F.gelu(self.conv2d3(xs))
            b_s, c_s, f_s, t_s = xs.size()
            x_parts.append(self.conv_out(xs.permute(0, 3, 1, 2).contiguous().view(b_s, t_s, c_s * f_s)))
            del xs
        x = torch.cat(x_parts, dim=0)
        del x_parts
        t = x.size(1)
        pos = self.positional_embedding.positional_embedding[:t, :].unsqueeze(0)
        x = x + pos

        hidden_states = x[padded_mask_after_cnn]  # (Total_Tokens, 1024)
        total_toks = hidden_states.size(0)

        # Exact official block-diagonal attention windowing per clip (`window_aftercnn = 13 * 8 = 104` tokens = 8.0s)
        window_aftercnn = 13 * (self.n_window_infer // win2)
        cu_lens = [0]
        clip_tok_lens = [int(v) for v in aftercnn_lens.tolist()]
        for cnn_len in clip_tok_lens:
            n_full = cnn_len // window_aftercnn
            if n_full > 0:
                cu_lens.extend([window_aftercnn] * n_full)
            rem = cnn_len % window_aftercnn
            if rem > 0:
                cu_lens.append(rem)
        cu_seqlens = np.cumsum(cu_lens)

        attn_mask = torch.full((1, 1, total_toks, total_toks), -1e9, dtype=hidden_states.dtype, device=device)
        for i in range(1, len(cu_seqlens)):
            s_i, e_i = int(cu_seqlens[i - 1]), int(cu_seqlens[i])
            attn_mask[:, :, s_i:e_i, s_i:e_i] = 0.0

        h_l12 = hidden_states
        for li, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, attn_mask)
            if li == 11:
                h_l12 = hidden_states

        h_l24_ln = self.ln_post(hidden_states)
        h_proj = self.proj2(F.gelu(self.proj1(h_l24_ln)))
        return h_l12, h_l24_ln, h_proj, clip_tok_lens


def compute_lexical_alignment_biomarkers(
    a_proj: np.ndarray,
    prompt_emb: np.ndarray,
    content_mask: np.ndarray,
) -> Tuple[float, float, float, float, float, float, float, float, float, int]:
    """
    Computes 10 child-word lexical alignment & speech-token dynamics biomarkers between
    the clip's projected 2048-d Qwen3 audio tokens `a_proj (T, 2048)` and L2-normalized
    prompt BPE word embeddings `prompt_emb (K, 2048)`.
    """
    T = int(a_proj.shape[0])
    norms = np.linalg.norm(a_proj, axis=1)
    norm_mean = float(np.mean(norms)) if T > 0 else 0.0
    norm_std = float(np.std(norms)) if T > 1 else 0.0

    a_unit = a_proj / np.maximum(norms[:, None], 1e-8)
    if T > 1:
        vel_cos = float(np.mean(1.0 - np.sum(a_unit[1:] * a_unit[:-1], axis=1)))
    else:
        vel_cos = 0.0

    if prompt_emb.shape[0] == 0 or T == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, norm_mean, norm_std, vel_cos, T

    S = a_unit @ prompt_emb.T  # (T, K) cosine similarity matrix in Qwen3 lexical embedding space!
    K = int(prompt_emb.shape[0])
    tok_max = np.max(S, axis=0)  # (K,)
    tok_mean = np.mean(S, axis=0)  # (K,)

    maxsim_mean = float(np.mean(tok_max))
    maxsim_min = float(np.min(tok_max))
    margin = float(np.mean(tok_max - tok_mean))
    content_sim = float(np.mean(tok_max[content_mask])) if np.any(content_mask) else maxsim_mean

    # Monotonic DP alignment along time t=0..T-1 and tokens k=0..K-1 (penalizes metathesis / order reversal!)
    if K == 1:
        mono_sim = maxsim_mean
    else:
        dp = np.full(K, -1e9, dtype=np.float64)
        for t in range(T):
            row = S[t]
            # Token k can advance from k-1 or refresh at k
            for k in range(K - 1, 0, -1):
                cand = max(dp[k], dp[k - 1] + float(row[k]))
                if cand > dp[k]:
                    dp[k] = cand
            if float(row[0]) > dp[0]:
                dp[0] = float(row[0])
        mono_sim = float(dp[K - 1] / K) if dp[K - 1] > -1e6 else maxsim_mean

    a_mean = np.mean(a_proj, axis=0)
    a_mean /= max(float(np.linalg.norm(a_mean)), 1e-8)
    p_mean = np.mean(prompt_emb, axis=0)
    p_mean /= max(float(np.linalg.norm(p_mean)), 1e-8)
    global_cos = float(np.dot(a_mean, p_mean))

    return (
        maxsim_mean,
        maxsim_min,
        mono_sim,
        global_cos,
        content_sim,
        margin,
        norm_mean,
        norm_std,
        vel_cos,
        T,
    )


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.46, 0)

    fe = WhisperFeatureExtractor.from_pretrained(str(TOWER_DIR), local_files_only=True)
    try:
        tok = AutoTokenizer.from_pretrained(str(TOWER_DIR), local_files_only=True, fix_mistral_regex=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(str(TOWER_DIR), local_files_only=True)

    raw_sd = load_file(str(TOWER_DIR / "audio_tower_and_embed.safetensors"), device="cpu")
    embed_weight = raw_sd.pop("thinker.model.embed_tokens.weight")  # Keep BF16 on CPU; slice only used IDs!

    tower_sd = {}
    prefix = "thinker.audio_tower."
    for k, v in raw_sd.items():
        if k.startswith(prefix):
            tower_sd[k[len(prefix) :]] = v.to(torch.float32)
    del raw_sd

    tower = Qwen3AudioTower()
    miss, unexp = tower.load_state_dict(tower_sd, strict=False)
    assert len(miss) == 0 and len(unexp) == 0, f"State dict mismatch: miss={miss}, unexp={unexp}"
    del tower_sd
    tower = tower.to(device).eval()

    # Pre-cache L2-normalized Qwen3 word embeddings for all unique prompt texts (case-averaged!)
    prompt_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for t in unique_texts:
        clean = t.strip()
        if not clean:
            prompt_cache[t] = (np.zeros((0, 2048), dtype=np.float32), np.zeros((0,), dtype=bool))
            continue
        ids_low = tok.encode(" " + clean.lower(), add_special_tokens=False)
        ids_cap = tok.encode(" " + clean[0].upper() + clean[1:], add_special_tokens=False)
        ids = ids_low if ids_low else tok.encode(clean, add_special_tokens=False)
        embs = embed_weight[ids].to(torch.float32).numpy().copy()
        if len(ids_cap) == len(ids):
            embs = 0.5 * (embs + embed_weight[ids_cap].to(torch.float32).numpy())
        embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
        cmask = np.array([sum(1 for ch in tok.decode([tid]).strip() if ch.isalpha()) >= 4 for tid in ids], dtype=bool)
        prompt_cache[t] = (embs.astype(np.float32), cmask)
    del embed_weight

    print(
        f"Loaded Qwen3AudioTower (pasketti-word, missing=0, unexpected=0) on {device} | "
        f"VRAM={torch.cuda.memory_allocated()/1e6:.1f} MB | prompts={len(prompt_cache)}",
        flush=True,
    )

    stft_win_gpu = torch.hann_window(fe.n_fft, device=device, dtype=torch.float32)
    mel_filters_T_gpu = torch.from_numpy(fe.mel_filters).to(device, dtype=torch.float32).T.contiguous()

    tasks = ["blending", "deletion", "sentence_repetition"]
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_students = len(all_sids)

    # Concatenate [L12 (1024d) | L24_ln (1024d) | Proj_2048 (2048d)] = 4096d per student!
    emb_task_sum = np.zeros((n_students, 3, 4096), dtype=np.float64)
    emb_task_cnt = np.zeros((n_students, 3), dtype=np.int32)
    emb_score_sum = np.zeros((n_students, 2, 4096), dtype=np.float64)
    emb_score_cnt = np.zeros((n_students, 2), dtype=np.int32)
    clip_rows: List[Tuple] = []
    # Also store ALL 24,518 individual clip embeddings [L12_mean(1024) | L24_mean(1024) | L24_std(1024)] in FP16 (~150 MB)
    # to unlock exact Clip-Level Prompt-Residual Pooling + 14,704-Clip Supervised Session Attention-MIL!
    clip_fnames: List[str] = []
    clip_embs_fp16 = np.zeros((25000, 3072), dtype=np.float16)

    def process_batch(sub: List[Tuple[str, np.ndarray, int]]) -> None:
        mel_list: List[torch.Tensor] = []
        with torch.inference_mode():
            for _, wv, ns in sub:
                # Exact per-clip WhisperFeatureExtractor 128-bin log-mel without cross-clip padding normalization bias!
                w_gpu = torch.from_numpy(wv[: max(1600, ns)]).to(device)
                stft = torch.stft(w_gpu, fe.n_fft, fe.hop_length, window=stft_win_gpu, return_complex=True)
                mags = stft[..., :-1].abs().square()
                mel_spec = torch.matmul(mel_filters_T_gpu, mags)
                log_spec = torch.clamp(mel_spec, min=1e-10).log10()
                max_val = log_spec.amax()
                mel = (torch.maximum(log_spec, max_val - 8.0) + 4.0) * 0.25  # (128, T_mel)
                mel_list.append(mel)

            h_l12, h_l24, h_proj, tok_lens = tower.forward_packed(mel_list)
            l12_np = h_l12.cpu().numpy()
            l24_np = h_l24.cpu().numpy()
            prj_np = h_proj.cpu().numpy()

        cursor = 0
        for bi, (fname, _, _) in enumerate(sub):
            tl = tok_lens[bi]
            c_l12 = l12_np[cursor : cursor + tl]
            c_l24 = l24_np[cursor : cursor + tl]
            c_prj = prj_np[cursor : cursor + tl]
            cursor += tl

            sid, task, txt, sbin, _ = meta_map.get(fname, ("", "", "", -1, 1))
            p_emb, c_mask = prompt_cache[txt]
            (
                ms_mean,
                ms_min,
                mono_s,
                g_cos,
                cnt_s,
                marg,
                n_mean,
                n_std,
                v_cos,
                n_fr,
            ) = compute_lexical_alignment_biomarkers(c_prj, p_emb, c_mask)

            if args.dry_run and len(clip_rows) < 12:
                print(
                    f"  [{task[:8]:8s} s={sbin}] exp={txt!r:26s} | maxsim={ms_mean:.3f} mono={mono_s:.3f} "
                    f"gcos={g_cos:.3f} norm={n_mean:.2f} T={n_fr}",
                    flush=True,
                )

            clip_rows.append((
                fname,
                n_fr,
                round(ms_mean, 5),
                round(ms_min, 5),
                round(mono_s, 5),
                round(g_cos, 5),
                round(cnt_s, 5),
                round(marg, 5),
                round(n_mean, 4),
                round(n_std, 4),
                round(v_cos, 5),
            ))

            cidx = len(clip_fnames)
            clip_fnames.append(fname)
            if tl > 0:
                m_l12 = c_l12.mean(axis=0)
                m_l24 = c_l24.mean(axis=0)
                s_l24 = c_l24.std(axis=0) if tl > 1 else np.zeros((1024,), dtype=np.float32)
                m_prj = c_prj.mean(axis=0)
                l12_u = m_l12 / max(float(np.linalg.norm(m_l12)), 1e-8)
                l24_u = m_l24 / max(float(np.linalg.norm(m_l24)), 1e-8)
                sl24_u = s_l24 / max(float(np.linalg.norm(s_l24)), 1e-8)
                clip_embs_fp16[cidx, :1024] = l12_u.astype(np.float16)
                clip_embs_fp16[cidx, 1024:2048] = l24_u.astype(np.float16)
                clip_embs_fp16[cidx, 2048:] = sl24_u.astype(np.float16)

            if sid in sid_to_idx and tl > 0:
                vec4096 = np.concatenate([m_l12, m_l24, m_prj])
                si = sid_to_idx[sid]
                if task in task_to_idx:
                    ti = task_to_idx[task]
                    emb_task_cnt[si, ti] += 1
                    emb_task_sum[si, ti] += vec4096
                if sbin in (0, 1):
                    emb_score_cnt[si, sbin] += 1
                    emb_score_sum[si, sbin] += vec4096

    def save_outputs(save_all_clips: bool = False) -> None:
        out_csv = data_dir / (
            "pasketti_word_clip_features_dry.csv" if args.dry_run else "pasketti_word_clip_features.csv"
        )
        header = [
            "filename",
            "pword_n_frames",
            "pword_maxsim_mean",
            "pword_maxsim_min",
            "pword_mono_sim",
            "pword_global_cos",
            "pword_content_sim",
            "pword_margin",
            "pword_tok_norm_mean",
            "pword_tok_norm_std",
            "pword_vel_cos",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(clip_rows)

        if not args.dry_run:
            t_den = np.maximum(emb_task_cnt[:, :, None], 1).astype(np.float64)
            s_den = np.maximum(emb_score_cnt[:, :, None], 1).astype(np.float64)
            np.savez_compressed(
                data_dir / "pasketti_word_student_emb.npz",
                subject_ids=np.array(all_sids),
                tasks=np.array(tasks),
                emb_task_mean=(emb_task_sum / t_den).astype(np.float32),
                emb_task_cnt=emb_task_cnt,
                emb_score_mean=(emb_score_sum / s_den).astype(np.float32),
                emb_score_cnt=emb_score_cnt,
            )
            if save_all_clips and clip_fnames:
                np.savez(
                    data_dir / "pasketti_word_all_clips_fp16.npz",
                    filenames=np.array(clip_fnames),
                    clip_emb=clip_embs_fp16[: len(clip_fnames)],
                )

    processed = 0
    pool: List[Tuple[str, np.ndarray, int]] = []
    POOL_SIZE = 144
    BATCH_SIZE = 12

    def flush_pool() -> None:
        nonlocal processed
        if not pool:
            return
        pool.sort(key=lambda x: x[2])
        for i in range(0, len(pool), BATCH_SIZE):
            chunk = pool[i : i + BATCH_SIZE]
            process_batch(chunk)
            processed += len(chunk)
            if processed % 320 == 0:
                torch.cuda.empty_cache()
            if processed % 1280 == 0:
                el = time.time() - t0
                print(
                    f"[pasketti-word] {processed}/24518 clips ({processed/max(el,1e-6):.1f} clips/s, "
                    f"{el:.0f}s, peakVRAM={torch.cuda.max_memory_allocated()/1e6:.0f}MB, resvVRAM={torch.cuda.max_memory_reserved()/1e6:.0f}MB)",
                    flush=True,
                )
            if processed % 6400 == 0:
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
                    # Strip Whisper's 390ms artificial EOT silence tail so Qwen3AudioTower pools strictly over active vocalization!
                    if len(wav_clean) > 8000:
                        wav_clean = wav_clean[:-6240]
                except Exception:
                    wav_clean = np.zeros((3200,), dtype=np.float32)

                pool.append((fname, wav_clean, len(wav_clean)))
                if args.dry_run and len(clip_rows) + len(pool) >= args.dry_run:
                    flush_pool()
                    break
                if len(pool) >= POOL_SIZE:
                    flush_pool()
        flush_pool()
        save_outputs(save_all_clips=True)
        if args.dry_run:
            break

    el = time.time() - t0
    print(
        f"DONE pasketti-word Qwen3AudioTower: {len(clip_rows)} clips in {el/60:.2f} min "
        f"(peak VRAM={torch.cuda.max_memory_allocated()/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
