"""
Full 28-Layer `Qwen3-ASR-1.7B` (`drivendata/pasketti-word`, `bigcode-openrail-m`, 17% WER Child-Speech LLM)
Multimodal Teacher-Forced Lexical Scorer & Cross-Attended L14/L28 Representation Extractor for v14 Top-15.

100% On `D:` (`D:\\kiem_tien_ai\\du an\\`), Zero `C:` writes, 100% Rule-4 Test-Sample Independent:
  1. Streams ONLY the contiguous 2,818.8 MB decoder byte range (`309` BF16 tensors: `thinker.model.layers.0..27`
     + `thinker.model.norm.weight`) from `drivendata/pasketti-word/model.safetensors`, quantizing linear weights
     on-the-fly to per-channel symmetric INT8 (`qwen3_decoder_int8.pt`, 1.41 GB on `D:`).
  2. Reconstructs exact `2048d` `Qwen3AudioTower` output tokens from cached `pword_l21_packed_fp16.npz` +
     `pword_top_l22_23_ln.pt` (`L22 -> L23 -> ln_post -> proj1 -> gelu -> proj2`), matching official
     `Qwen3ASRAudioEncoder.forward()` identically (every clip length <= 77 <= 104 `window_aftercnn`).
  3. Runs exact `qwen-asr==0.0.6` multimodal sequence:
       `<|im_start|>system\\n<|im_end|>\\n<|im_start|>user\\n<|audio_start|>[AUDIO_TOKENS]<|audio_end|><|im_end|>\\n<|im_start|>assistant\\nlanguage English<asr_text>[EXPECTED_TEXT]<|im_end|>`
     across all 28 `Qwen3ASRThinkerTextDecoderLayer` layers (`q_norm`/`k_norm` RMSNorm on `head_dim=128`,
     GQA `16Q/8KV`, `rope_theta=1,000,000`, tied `embed_tokens` `lm_head`).
  4. Outputs:
     - `data/qwen3_llm_clip_features.csv` (24,518 clips x 12 child-speech LLM lexical/morphological biomarkers)
     - `data/qwen3_llm_student_emb.npz` (902 students x [3 tasks + 2 score_bins] x [Dec-L14(2048), Dec-L28(2048)])
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import struct
import sys
import time
import urllib.request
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from cache_v13_qwen3_l21_frames import CACHE_OUT, TOP_LAYERS_OUT
from extract_v12_pasketti_word_tower import TOWER_DIR
from train_v13_top15_e2e_contrast_grandmaster import BatchedQwen3Layer

DECODER_INT8_PATH = TOWER_DIR / "qwen3_decoder_int8.pt"
HF_SAFETENSORS_URL = "https://huggingface.co/drivendata/pasketti-word/resolve/main/model.safetensors"

# Exact token IDs verified against `qwen_asr==0.0.6` & `pasketti-word` tokenizer:
# '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>'
PRE_AUDIO_IDS = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
# '<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>'
POST_AUDIO_IDS = [151670, 151645, 198, 151644, 77091, 198, 11528, 6364, 151704]
IM_END_ID = 151645
TOK_ENGLISH_ID = 6364  # ' English'


def clean_asr_target_text(txt: str) -> str:
    """Normalizes prompt text to pasketti-word's orthographic child-ASR format ('the cat sat down')."""
    s = (txt or "").strip().lower()
    # Keep letters, digits, apostrophes (e.g. "weren't"), and spaces; strip trailing periods/commas
    s = re.sub(r"[^a-z0-9'\s-]", " ", s)
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else "a"


def ensure_qwen3_decoder_int8() -> Dict[str, torch.Tensor]:
    """Streams the 309 BF16 decoder tensors from HuggingFace once and saves symmetric per-row INT8 to D:."""
    if DECODER_INT8_PATH.exists() and DECODER_INT8_PATH.stat().st_size > 1_350_000_000:
        print(f"Loading cached INT8 Qwen3-1.7B decoder from {DECODER_INT8_PATH}...", flush=True)
        return torch.load(str(DECODER_INT8_PATH), map_location="cpu", weights_only=True)

    print("Fetching safetensors header for drivendata/pasketti-word...", flush=True)
    req0 = urllib.request.Request(HF_SAFETENSORS_URL, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req0, timeout=30) as r:
        hdr_len = struct.unpack("<Q", r.read(8))[0]
    req1 = urllib.request.Request(HF_SAFETENSORS_URL, headers={"Range": f"bytes=8-{8 + hdr_len - 1}"})
    with urllib.request.urlopen(req1, timeout=30) as r:
        hdr = json.loads(r.read().decode("utf-8"))

    data_base = 8 + hdr_len
    dec_items: List[Tuple[int, int, str, List[int]]] = []
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        if k.startswith("thinker.audio_tower.") or k == "thinker.model.embed_tokens.weight":
            continue
        s_off, e_off = info["data_offsets"]
        dec_items.append((s_off, e_off, k, info["shape"]))

    dec_items.sort(key=lambda x: x[0])
    assert len(dec_items) == 309, f"Expected 309 decoder tensors, found {len(dec_items)}"
    start_byte = data_base + dec_items[0][0]
    end_byte = data_base + dec_items[-1][1] - 1
    total_mb = (end_byte - start_byte + 1) / 1e6
    print(f"Streaming 309 BF16 decoder tensors ({total_mb:.1f} MB) -> INT8 on D: ...", flush=True)

    t0 = time.time()
    req_stream = urllib.request.Request(
        HF_SAFETENSORS_URL,
        headers={"Range": f"bytes={start_byte}-{end_byte}", "User-Agent": "Mozilla/5.0"},
    )
    out_dict: Dict[str, torch.Tensor] = {}
    base_rel = dec_items[0][0]

    with urllib.request.urlopen(req_stream, timeout=120) as resp:
        buf = bytearray()
        stream_pos = 0  # bytes consumed before `buf[0]`
        for idx_t, (s_off, e_off, key, shape) in enumerate(dec_items):
            rel_s = s_off - base_rel
            rel_e = e_off - base_rel
            need_bytes = rel_e - rel_s
            # Read until buf covers rel_e
            while stream_pos + len(buf) < rel_e:
                chunk = resp.read(min(8 * 1024 * 1024, rel_e - (stream_pos + len(buf)) + 4 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError(f"Unexpected EOF while streaming {key} at {stream_pos + len(buf)}/{rel_e}")
                buf.extend(chunk)
            local_s = rel_s - stream_pos
            raw_slice = bytes(buf[local_s : local_s + need_bytes])
            # Drop consumed prefix to keep RAM < 64 MB!
            del buf[: local_s + need_bytes]
            stream_pos = rel_e

            t_bf16 = torch.frombuffer(bytearray(raw_slice), dtype=torch.bfloat16).view(*shape)
            short_k = key.replace("thinker.model.", "")
            if t_bf16.ndim == 2:
                w_f32 = t_bf16.to(torch.float32)
                max_abs = torch.amax(torch.abs(w_f32), dim=1).clamp_(min=1e-8)
                scale = (max_abs / 127.0).to(torch.float16)
                w_i8 = torch.clamp(torch.round(w_f32 / (max_abs[:, None] / 127.0)), -127, 127).to(torch.int8)
                out_dict[short_k + ".i8"] = w_i8
                out_dict[short_k + ".sc"] = scale
            else:
                out_dict[short_k] = t_bf16.to(torch.float32)

            if (idx_t + 1) % 50 == 0 or (idx_t + 1) == len(dec_items):
                dt = time.time() - t0
                mb_done = rel_e / 1e6
                print(f"  [{idx_t+1:3d}/309] {mb_done:7.1f}/{total_mb:.1f} MB ({mb_done/max(dt,0.1):.1f} MB/s)", flush=True)

    tmp_p = DECODER_INT8_PATH.with_suffix(".tmp.pt")
    torch.save(out_dict, str(tmp_p))
    tmp_p.replace(DECODER_INT8_PATH)
    print(f"Saved {DECODER_INT8_PATH} ({DECODER_INT8_PATH.stat().st_size/1e6:.1f} MB)", flush=True)
    return out_dict


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(var + eps)) * weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


class Qwen3FullChildASRRunner:
    """GPU-resident INT8-weight / FP32-compute 28-layer Qwen3-ASR-1.7B Thinker runner (<2.35 GB VRAM)."""

    def __init__(self, dec_sd: Dict[str, torch.Tensor], device: str = "cuda") -> None:
        self.device = device
        self.num_layers = 28
        self.num_heads = 16
        self.num_kv_heads = 8
        self.head_dim = 128

        # Load top audio layers L22, L23, ln_post, proj1, proj2 onto GPU
        top_st = torch.load(str(TOP_LAYERS_OUT), map_location="cpu", weights_only=True)
        self.layer22 = BatchedQwen3Layer(top_st["layer22"], use_lora=False).to(device).eval()
        self.layer23 = BatchedQwen3Layer(top_st["layer23"], use_lora=False).to(device).eval()
        self.ln_post = nn.LayerNorm(1024)
        self.ln_post.load_state_dict(top_st["ln_post"])
        self.ln_post = self.ln_post.to(device).eval()
        self.proj1 = nn.Linear(1024, 1024)
        self.proj1.load_state_dict(top_st["proj1"])
        self.proj1 = self.proj1.to(device).eval()
        self.proj2 = nn.Linear(1024, 2048)
        self.proj2.load_state_dict(top_st["proj2"])
        self.proj2 = self.proj2.to(device).eval()

        # Load tied `embed_tokens` (151,936 x 2048) as FP16 on GPU (622 MB VRAM)
        with safe_open(str(TOWER_DIR / "audio_tower_and_embed.safetensors"), framework="pt", device="cpu") as f:
            emb_bf16 = f.get_tensor("thinker.model.embed_tokens.weight")
        self.embed_fp16 = emb_bf16.to(dtype=torch.float16, device=device)
        del emb_bf16

        # Move all 28 INT8 decoder layers + FP32 norms onto GPU (~1.41 GB VRAM)
        self.layers_gpu: List[Dict[str, torch.Tensor]] = []
        for li in range(self.num_layers):
            p = f"layers.{li}."
            ld = {
                "in_ln": dec_sd[p + "input_layernorm.weight"].to(device),
                "post_ln": dec_sd[p + "post_attention_layernorm.weight"].to(device),
                "q_ln": dec_sd[p + "self_attn.q_norm.weight"].to(device),
                "k_ln": dec_sd[p + "self_attn.k_norm.weight"].to(device),
            }
            for proj in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                ld[proj + ".i8"] = dec_sd[p + proj + ".weight.i8"].to(device)
                ld[proj + ".sc"] = dec_sd[p + proj + ".weight.sc"].to(device=device, dtype=torch.float32)
            self.layers_gpu.append(ld)
        self.final_norm = dec_sd["norm.weight"].to(device)

        # Precompute RoPE inv_freq (head_dim=128, theta=1,000,000.0)
        inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))
        pos = torch.arange(256, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cache = emb.cos()  # (256, 128)
        self.sin_cache = emb.sin()  # (256, 128)

    @staticmethod
    def _lin_i8(x: torch.Tensor, w_i8: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        return F.linear(x, w_i8.to(torch.float32)) * sc

    @torch.inference_mode()
    def encode_audio_top(self, l21_pad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Runs exact L22 -> L23 -> ln_post -> proj1 -> gelu -> proj2 -> (B, T_aud, 2048) FP32."""
        h = self.layer22(l21_pad, valid_mask)
        h = self.layer23(h, valid_mask)
        h = self.ln_post(h)
        return self.proj2(F.gelu(self.proj1(h)))

    @torch.inference_mode()
    def lm_head_logits(self, h_vecs: torch.Tensor) -> torch.Tensor:
        """Computes exact FP32 logits (N, 151936) in 38k-vocab chunks to keep peak temp VRAM < 60 MB."""
        N = h_vecs.size(0)
        V = self.embed_fp16.size(0)
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        chunk_v = 38000
        for s in range(0, V, chunk_v):
            e = min(V, s + chunk_v)
            out[:, s:e] = F.linear(h_vecs, self.embed_fp16[s:e].to(torch.float32))
        return out

    @torch.inference_mode()
    def forward_decoder(
        self,
        inputs_embeds: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Runs all 28 Qwen3 decoder layers on right-padded `(B, S, 2048)` with `valid_mask` `(B, S)` bool.
        Returns `(h_layer14_normed_raw, h_final_normed)` each `(B, S, 2048)`.
        """
        B, S, _ = inputs_embeds.shape
        pos_ids = (valid_mask.to(torch.long).cumsum(dim=-1) - 1).clamp_(min=0)  # (B, S)
        cos = self.cos_cache[pos_ids].unsqueeze(1)  # (B, 1, S, 128)
        sin = self.sin_cache[pos_ids].unsqueeze(1)  # (B, 1, S, 128)

        # Causal + key-padding additive mask: (B, 1, S, S)
        causal = torch.tril(torch.ones((S, S), dtype=torch.bool, device=self.device))
        allow = causal.unsqueeze(0) & valid_mask[:, None, :] & valid_mask[:, :, None]
        # Ensure padded query rows don't get all -inf NaN in softmax
        diag = torch.eye(S, dtype=torch.bool, device=self.device).unsqueeze(0)
        allow = allow | diag
        attn_mask = torch.where(allow.unsqueeze(1), 0.0, -1e9).to(torch.float32)

        h = inputs_embeds
        h_l14 = h
        for li, ld in enumerate(self.layers_gpu):
            norm_h = rms_norm(h, ld["in_ln"])
            q = self._lin_i8(norm_h, ld["self_attn.q_proj.i8"], ld["self_attn.q_proj.sc"]).view(B, S, 16, 128)
            k = self._lin_i8(norm_h, ld["self_attn.k_proj.i8"], ld["self_attn.k_proj.sc"]).view(B, S, 8, 128)
            v = self._lin_i8(norm_h, ld["self_attn.v_proj.i8"], ld["self_attn.v_proj.sc"]).view(B, S, 8, 128)

            q = rms_norm(q, ld["q_ln"]).transpose(1, 2)  # (B, 16, S, 128)
            k = rms_norm(k, ld["k_ln"]).transpose(1, 2)  # (B, 8, S, 128)
            v = v.transpose(1, 2)                        # (B, 8, S, 128)

            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            # GQA 8 -> 16 heads (repeat_interleave 2)
            k = k.repeat_interleave(2, dim=1)
            v = v.repeat_interleave(2, dim=1)

            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            ao = ao.transpose(1, 2).contiguous().view(B, S, 2048)
            h = h + self._lin_i8(ao, ld["self_attn.o_proj.i8"], ld["self_attn.o_proj.sc"])

            mlp_in = rms_norm(h, ld["post_ln"])
            gate = F.silu(self._lin_i8(mlp_in, ld["mlp.gate_proj.i8"], ld["mlp.gate_proj.sc"]))
            up = self._lin_i8(mlp_in, ld["mlp.up_proj.i8"], ld["mlp.up_proj.sc"])
            h = h + self._lin_i8(gate * up, ld["mlp.down_proj.i8"], ld["mlp.down_proj.sc"])

            if li == 13:
                h_l14 = h

        h_out = rms_norm(h, self.final_norm)
        return h_l14, h_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=28)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"
    dec_sd = ensure_qwen3_decoder_int8()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = Qwen3FullChildASRRunner(dec_sd, device=device)
    del dec_sd
    if device == "cuda":
        torch.cuda.empty_cache()
        print(f"Qwen3-ASR-1.7B Full 28-Layer Decoder resident on CUDA | allocVRAM={torch.cuda.memory_allocated()/1e6:.1f} MB", flush=True)

    try:
        tok = AutoTokenizer.from_pretrained(str(TOWER_DIR), local_files_only=True, fix_mistral_regex=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(str(TOWER_DIR), local_files_only=True)
    none_ids = tok.encode(" None", add_special_tokens=False)
    tok_none_id = none_ids[0]

    all_sids: List[str] = []
    for fn in ("train_student_metadata.csv", "test_student_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_sids.append(r["subject_id"])
    sid_to_idx = {s: i for i, s in enumerate(all_sids)}
    task_to_idx = {"blending": 0, "deletion": 1, "sentence_repetition": 2}

    meta_map: Dict[str, Tuple[str, str, str, int]] = {}
    unique_clean_texts = set()
    for fn in ("train_clip_metadata.csv", "test_clip_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ctxt = clean_asr_target_text(r.get("expected_text") or "")
                unique_clean_texts.add(ctxt)
                try:
                    sbin = 1 if float(r.get("item_score") or "") >= 0.5 else 0
                except ValueError:
                    sbin = -1
                meta_map[r["filename"]] = (r["subject_id"], r["task"], ctxt, sbin)

    txt_tok_cache: Dict[str, List[int]] = {}
    for ct in unique_clean_texts:
        ids = tok.encode(ct, add_special_tokens=False)
        txt_tok_cache[ct] = ids if ids else [64]

    z_l21 = np.load(str(CACHE_OUT), allow_pickle=True)
    fnames = [str(x) for x in z_l21["filenames"]]
    offsets = z_l21["offsets"]
    tokens_fp16 = z_l21["tokens_fp16"]

    n_clips = len(fnames) if args.dry_run <= 0 else min(args.dry_run, len(fnames))
    # Sort clip indices by total token length (audio + text) to minimize padding waste!
    order = list(range(n_clips))
    order.sort(key=lambda idx: int(offsets[idx + 1] - offsets[idx]) + len(txt_tok_cache[meta_map[fnames[idx]][2]]))

    pre_ids_t = torch.tensor(PRE_AUDIO_IDS, dtype=torch.long, device=device)
    post_ids_t = torch.tensor(POST_AUDIO_IDS, dtype=torch.long, device=device)
    pre_emb = runner.embed_fp16[pre_ids_t].to(torch.float32)   # (9, 2048)
    post_emb = runner.embed_fp16[post_ids_t].to(torch.float32) # (9, 2048)
    n_pre = len(PRE_AUDIO_IDS)
    n_post = len(POST_AUDIO_IDS)

    n_stu = len(all_sids)
    emb_task_sum = np.zeros((n_stu, 3, 4096), dtype=np.float64)
    emb_task_cnt = np.zeros((n_stu, 3), dtype=np.int32)
    emb_score_sum = np.zeros((n_stu, 2, 4096), dtype=np.float64)
    emb_score_cnt = np.zeros((n_stu, 2), dtype=np.int32)

    clip_rows: List[Tuple] = []
    bs = args.batch_size
    t_infer = time.time()

    for b0 in range(0, n_clips, bs):
        batch_idx = order[b0 : b0 + bs]
        B = len(batch_idx)
        aud_lens = [max(1, int(offsets[i + 1] - offsets[i])) for i in batch_idx]
        max_aud = max(aud_lens)

        l21_np = np.zeros((B, max_aud, 1024), dtype=np.float16)
        aud_m_np = np.zeros((B, max_aud), dtype=bool)
        for bi, ci in enumerate(batch_idx):
            al = aud_lens[bi]
            st = int(offsets[ci])
            l21_np[bi, :al] = tokens_fp16[st : st + al]
            aud_m_np[bi, :al] = True

        aud_proj = runner.encode_audio_top(
            torch.from_numpy(l21_np).to(device=device, dtype=torch.float32),
            torch.from_numpy(aud_m_np).to(device=device),
        )  # (B, max_aud, 2048)

        txt_id_lists = [txt_tok_cache[meta_map[fnames[ci]][2]] for ci in batch_idx]
        seq_lens = [n_pre + aud_lens[bi] + n_post + len(txt_id_lists[bi]) for bi in range(B)]
        max_S = max(seq_lens)

        seq_emb = torch.zeros((B, max_S, 2048), dtype=torch.float32, device=device)
        seq_mask = torch.zeros((B, max_S), dtype=torch.bool, device=device)

        # Track the exact query positions needed for scoring per sample:
        # 1) pos_lang = n_pre + al + 6 ('language' token -> predicts ' English' vs ' None')
        # 2) pos_asr_tag = n_pre + al + 8 ('<asr_text>' token -> predicts target[0])
        # 3) pos_txt[0..K-1] = n_pre + al + 9 + k (predicts target[1..K-1] and <|im_end|> at k=K-1!)
        flat_b: List[int] = []
        flat_pos: List[int] = []
        sample_slices: List[Tuple[int, int, List[int]]] = []

        for bi in range(B):
            al = aud_lens[bi]
            t_ids = txt_id_lists[bi]
            K = len(t_ids)
            t_emb = runner.embed_fp16[torch.tensor(t_ids, dtype=torch.long, device=device)].to(torch.float32)

            p0 = 0
            p1 = n_pre
            p2 = p1 + al
            p3 = p2 + n_post
            p4 = p3 + K

            seq_emb[bi, p0:p1] = pre_emb
            seq_emb[bi, p1:p2] = aud_proj[bi, :al]
            seq_emb[bi, p2:p3] = post_emb
            seq_emb[bi, p3:p4] = t_emb
            seq_mask[bi, :p4] = True

            pos_lang = p2 + 6
            pos_tag = p2 + 8
            q_positions = [pos_lang, pos_tag] + list(range(p3, p4))
            st_flat = len(flat_b)
            flat_b.extend([bi] * len(q_positions))
            flat_pos.extend(q_positions)
            sample_slices.append((st_flat, len(q_positions), t_ids))

        h_l14, h_out = runner.forward_decoder(seq_emb, seq_mask)

        fb_t = torch.tensor(flat_b, dtype=torch.long, device=device)
        fp_t = torch.tensor(flat_pos, dtype=torch.long, device=device)
        sel_h = h_out[fb_t, fp_t]  # (N_queries, 2048)
        logits_all = runner.lm_head_logits(sel_h)  # (N_queries, 151936)
        log_probs_all = F.log_softmax(logits_all, dim=-1)

        for bi, ci in enumerate(batch_idx):
            fn = fnames[ci]
            sid, tk, ctxt, sbin = meta_map[fn]
            st_f, n_q, t_ids = sample_slices[bi]
            K = len(t_ids)

            lp_sample = log_probs_all[st_f : st_f + n_q]
            lg_sample = logits_all[st_f : st_f + n_q]

            # 0: 'language' -> ' None' vs ' English'
            lp_lang = lp_sample[0]
            p_none = float(torch.exp(lp_lang[tok_none_id]).item())
            p_eng = float(torch.exp(lp_lang[TOK_ENGLISH_ID]).item())
            nonspeech_prob = p_none / max(p_none + p_eng, 1e-8)

            # 1..K: teacher-forced predictions for t_ids[0..K-1]
            lp_pred = lp_sample[1 : 1 + K]  # (K, V)
            lg_pred = lg_sample[1 : 1 + K]  # (K, V)
            tgt_t = torch.tensor(t_ids, dtype=torch.long, device=device)
            ar_k = torch.arange(K, device=device)

            tok_nlls = (-lp_pred[ar_k, tgt_t]).detach().cpu().numpy()
            nll_mean = float(np.mean(tok_nlls))
            nll_sum = float(np.sum(tok_nlls))
            nll_max = float(np.max(tok_nlls))
            first_nll = float(tok_nlls[0])
            last_nll = float(tok_nlls[-1])

            # Continuous logit margin: target_logit - max_other_logit
            tgt_logits = lg_pred[ar_k, tgt_t].clone()
            lg_other = lg_pred.clone()
            lg_other[ar_k, tgt_t] = -1e9
            max_other, _ = lg_other.max(dim=-1)
            margins = (tgt_logits - max_other).detach().cpu().numpy()
            logit_margin = float(np.mean(margins))
            tok_acc = float(np.mean(margins > 0.0))

            # Top-5 accuracy (phonological near-miss neighborhood)
            # Since lg_other excluded target, count how many other tokens exceed target_logit!
            n_higher = (lg_other > tgt_logits.unsqueeze(1)).sum(dim=-1).detach().cpu().numpy()
            top5_acc = float(np.mean(n_higher < 5))

            # Unconditioned entropy at <asr_text>
            p_onset = torch.exp(lp_sample[1])
            onset_ent = float((-torch.sum(p_onset * lp_sample[1])).item())

            # Clean EOS probability right after last expected token: query index `1 + K`
            eos_after_prob = float(torch.exp(lp_sample[1 + K, IM_END_ID]).item())

            if args.dry_run > 0:
                # Print greedy top-1 token predicted at each teacher-forced step!
                pred_toks = torch.argmax(lg_pred, dim=-1).tolist()
                print(
                    f"  [{fn}] sc={sbin} task={tk:19s} ref={ctxt!r:34s} | tf_top1={tok.decode(pred_toks)!r:34s} "
                    f"| nll={nll_mean:.3f} margin={logit_margin:+.2f} eos={eos_after_prob:.2f} nonsp={nonspeech_prob:.3f}",
                    flush=True,
                )

            clip_rows.append((
                fn,
                round(nll_mean, 5),
                round(nll_sum, 5),
                round(nll_max, 5),
                round(tok_acc, 5),
                round(top5_acc, 5),
                round(logit_margin, 5),
                round(first_nll, 5),
                round(last_nll, 5),
                round(eos_after_prob, 5),
                round(nonspeech_prob, 5),
                round(onset_ent, 5),
                round(last_nll - first_nll, 5),
            ))

            # Pool cross-attended L14 & L28 hidden states across the `<asr_text> + expected_text` span!
            al = aud_lens[bi]
            p_tag = n_pre + al + 8
            p_end = n_pre + al + n_post + K
            v14 = h_l14[bi, p_tag:p_end].mean(dim=0).detach().cpu().numpy().astype(np.float64)
            v28 = h_out[bi, p_tag:p_end].mean(dim=0).detach().cpu().numpy().astype(np.float64)
            v_cat = np.concatenate([v14, v28])

            s_i = sid_to_idx.get(sid, -1)
            t_i = task_to_idx.get(tk, -1)
            if s_i >= 0 and t_i >= 0:
                emb_task_sum[s_i, t_i] += v_cat
                emb_task_cnt[s_i, t_i] += 1
            if s_i >= 0 and sbin in (0, 1):
                emb_score_sum[s_i, sbin] += v_cat
                emb_score_cnt[s_i, sbin] += 1

        done = min(b0 + bs, n_clips)
        if args.dry_run == 0 and (done % (bs * 30) == 0 or done == n_clips):
            dt = time.time() - t_infer
            rate = done / max(dt, 0.1)
            vram = torch.cuda.max_memory_reserved() / 1e6 if device == "cuda" else 0.0
            print(f"  Processed {done:5d}/{n_clips} ({rate:.1f} clips/s, ETA={(n_clips-done)/max(rate,0.1):.0f}s, resvVRAM={vram:.0f}MB)", flush=True)

    if args.dry_run > 0:
        print(f"Dry-run {n_clips} clips succeeded in {time.time() - t0:.1f}s!", flush=True)
        return

    clip_rows.sort(key=lambda r: r[0])
    out_csv = data_dir / "qwen3_llm_clip_features.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow([
            "filename",
            "qllm_nll_mean",
            "qllm_nll_sum",
            "qllm_nll_max",
            "qllm_tok_acc",
            "qllm_top5_acc",
            "qllm_logit_margin",
            "qllm_first_nll",
            "qllm_last_nll",
            "qllm_eos_after_prob",
            "qllm_nonspeech_prob",
            "qllm_onset_entropy",
            "qllm_coda_minus_onset_nll",
        ])
        wr.writerows(clip_rows)

    emb_task_mean = (emb_task_sum / np.maximum(emb_task_cnt[:, :, None], 1)).astype(np.float32)
    emb_score_mean = (emb_score_sum / np.maximum(emb_score_cnt[:, :, None], 1)).astype(np.float32)
    out_npz = data_dir / "qwen3_llm_student_emb.npz"
    np.savez_compressed(
        out_npz,
        subject_ids=np.array(all_sids),
        emb_task_mean=emb_task_mean,
        emb_task_cnt=emb_task_cnt,
        emb_score_mean=emb_score_mean,
        emb_score_cnt=emb_score_cnt,
    )
    print(f"DONE in {(time.time()-t0)/60:.2f} min! Wrote {out_csv} ({len(clip_rows)} rows) & {out_npz}", flush=True)


if __name__ == "__main__":
    main()
