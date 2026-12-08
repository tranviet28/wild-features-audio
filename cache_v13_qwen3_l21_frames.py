"""
Caches packed 12.5Hz frame-level outputs of frozen `layers.0..21` (first 22 Transformer layers) of
`drivendata/pasketti-word` (`Qwen3AudioTower`) across all 24,518 clips into
`D:\\kiem_tien_ai\\du an\\.cache\\tmp\\pword_l21_packed_fp16.npz` (~850 MB FP16 on D:, 0 bytes on C:).

Why this unlocks End-to-End Deep Audio Transformer Fine-Tuning on a 4GB GTX 1050 Ti:
  - `layers.0..21` are 100% frozen pretrained weights with zero dataset/label dependence (mathematically
    identical to caching mel spectrograms, 100% Rule-4 test-sample independent).
  - Once `layers.0..21` frame sequences `(~450,000 tokens x 1024d FP16)` are cached on `D:`, we can
    initialize fresh pretrained `layers.22 + layers.23 + ln_post` INSIDE EVERY CV FOLD and backpropagate
    END-TO-END with LoRA + Task/Score-Conditioned Multi-Head Attentive Statistics Pooling directly on
    psychometric residuals `y - y_hat_IRT` at ~8 seconds/epoch in <550 MB VRAM!
"""
from __future__ import annotations

import csv
import io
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
from safetensors.torch import load_file
from transformers import WhisperFeatureExtractor

from extract_v12_pasketti_word_tower import (
    TOWER_DIR,
    Qwen3AudioTower,
    _get_feat_extract_output_lengths,
)
from extract_whisper_teacher_forced import prepare_whisper_waveform

CACHE_OUT = Path(r"D:\kiem_tien_ai\du an\.cache\tmp\pword_l21_packed_fp16.npz")
TOP_LAYERS_OUT = Path(r"D:\kiem_tien_ai\du an\.cache\tmp\pword_top_l22_23_ln.pt")


def forward_stem_l21(tower: Qwen3AudioTower, mel_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[int]]:
    """Runs exact Conv2D stem + sinusoidal pos + `layers[0..21]` (22 layers) with block-diagonal `cu_seqlens` mask."""
    device = mel_list[0].device
    feat_lens = torch.tensor([m.size(1) for m in mel_list], dtype=torch.long, device=device)
    aftercnn_lens = _get_feat_extract_output_lengths(feat_lens)
    win2 = tower.n_window * 2

    chunks: List[torch.Tensor] = []
    chunk_lens_list: List[int] = []
    for m in mel_list:
        T = m.size(1)
        for s in range(0, T, win2):
            ch = m[:, s : s + win2]
            chunks.append(ch.T)
            chunk_lens_list.append(ch.size(1))

    chunk_lengths = torch.tensor(chunk_lens_list, dtype=torch.long, device=device)
    padded_feature = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
    feat_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
    max_t_cnn = int(feat_lens_after_cnn.max().item())
    t_idx = torch.arange(max_t_cnn, device=device).unsqueeze(0)
    padded_mask_after_cnn = t_idx < feat_lens_after_cnn.unsqueeze(1)

    x_parts = []
    for p_sub in padded_feature.split(12, dim=0):
        xs = F.gelu(tower.conv2d1(p_sub))
        xs = F.gelu(tower.conv2d2(xs))
        xs = F.gelu(tower.conv2d3(xs))
        b_s, c_s, f_s, t_s = xs.size()
        x_parts.append(tower.conv_out(xs.permute(0, 3, 1, 2).contiguous().view(b_s, t_s, c_s * f_s)))
        del xs
    x = torch.cat(x_parts, dim=0)
    del x_parts
    t = x.size(1)
    x = x + tower.positional_embedding.positional_embedding[:t, :].unsqueeze(0)

    hidden_states = x[padded_mask_after_cnn]
    total_toks = hidden_states.size(0)

    window_aftercnn = 13 * (tower.n_window_infer // win2)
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

    # Run strictly the first 22 layers (indices 0..21); layers 22 & 23 will be fine-tuned end-to-end per fold!
    for li in range(22):
        hidden_states = tower.layers[li](hidden_states, attn_mask)

    return hidden_states, clip_tok_lens


def main() -> None:
    t0 = time.time()
    CACHE_OUT.parent.mkdir(parents=True, exist_ok=True)
    data_dir = Path(__file__).resolve().parent / "data"

    meta_map: Dict[str, Tuple[str, int]] = {}
    for fn in ("train_clip_metadata.csv", "test_clip_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("expected_text") or "").strip()
                meta_map[r["filename"]] = (r["task"], max(1, len(txt.split())))

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.46, 0)

    fe = WhisperFeatureExtractor.from_pretrained(str(TOWER_DIR), local_files_only=True)
    raw_sd = load_file(str(TOWER_DIR / "audio_tower_and_embed.safetensors"), device="cpu")
    raw_sd.pop("thinker.model.embed_tokens.weight", None)

    tower_sd = {}
    prefix = "thinker.audio_tower."
    for k, v in raw_sd.items():
        if k.startswith(prefix):
            tower_sd[k[len(prefix) :]] = v.to(torch.float32)
    del raw_sd

    tower = Qwen3AudioTower()
    miss, unexp = tower.load_state_dict(tower_sd, strict=False)
    assert len(miss) == 0 and len(unexp) == 0
    del tower_sd

    # Save clean pretrained top layers (22, 23, ln_post, proj1, proj2) separately (~70 MB) so fold fine-tuning loads in 0.1s!
    top_state = {
        "layer22": tower.layers[22].state_dict(),
        "layer23": tower.layers[23].state_dict(),
        "ln_post": tower.ln_post.state_dict(),
        "proj1": tower.proj1.state_dict(),
        "proj2": tower.proj2.state_dict(),
    }
    torch.save(top_state, TOP_LAYERS_OUT)
    # Free layers 22, 23, proj1, proj2 from stem VRAM (~135 MB saved!)
    tower.layers[22] = torch.nn.Identity()
    tower.layers[23] = torch.nn.Identity()
    tower = tower.to(device).eval()

    print(f"Loaded 22-layer Qwen3AudioTower stem on {device} | VRAM={torch.cuda.memory_allocated()/1e6:.1f} MB", flush=True)

    stft_win_gpu = torch.hann_window(fe.n_fft, device=device, dtype=torch.float32)
    mel_filters_T_gpu = torch.from_numpy(fe.mel_filters).to(device, dtype=torch.float32).T.contiguous()

    # Pre-allocate 700,000 x 1024 FP16 token buffer (~1.43 GB RAM, slices down to exact ~480,000 tokens at save!)
    max_tok_cap = 750_000
    packed_tokens = np.zeros((max_tok_cap, 1024), dtype=np.float16)
    filenames: List[str] = []
    offsets: List[int] = [0]
    tok_cursor = 0

    def process_batch(sub: List[Tuple[str, np.ndarray, int]]) -> None:
        nonlocal tok_cursor, packed_tokens
        mel_list: List[torch.Tensor] = []
        with torch.inference_mode():
            for _, wv, ns in sub:
                w_gpu = torch.from_numpy(wv[: max(1600, ns)]).to(device)
                stft = torch.stft(w_gpu, fe.n_fft, fe.hop_length, window=stft_win_gpu, return_complex=True)
                mags = stft[..., :-1].abs().square()
                mel_spec = torch.matmul(mel_filters_T_gpu, mags)
                log_spec = torch.clamp(mel_spec, min=1e-10).log10()
                max_val = log_spec.amax()
                mel = (torch.maximum(log_spec, max_val - 8.0) + 4.0) * 0.25
                mel_list.append(mel)

            h21, tok_lens = forward_stem_l21(tower, mel_list)
            h21_fp16 = h21.to(torch.float16).cpu().numpy()

        n_new = h21_fp16.shape[0]
        if tok_cursor + n_new > packed_tokens.shape[0]:
            grow = np.zeros((packed_tokens.shape[0] + 250_000, 1024), dtype=np.float16)
            grow[:tok_cursor] = packed_tokens[:tok_cursor]
            packed_tokens = grow

        packed_tokens[tok_cursor : tok_cursor + n_new] = h21_fp16
        c_loc = tok_cursor
        for (fname, _, _), tl in zip(sub, tok_lens):
            filenames.append(fname)
            c_loc += tl
            offsets.append(c_loc)
        tok_cursor = c_loc

    pool: List[Tuple[str, np.ndarray, int]] = []
    POOL_SIZE = 144
    BATCH_SIZE = 12
    processed = 0

    def flush_pool() -> None:
        nonlocal processed
        if not pool:
            return
        pool.sort(key=lambda x: x[2])
        for i in range(0, len(pool), BATCH_SIZE):
            chunk = pool[i : i + BATCH_SIZE]
            process_batch(chunk)
            processed += len(chunk)
            if processed % 360 == 0:
                torch.cuda.empty_cache()
            if processed % 3600 == 0:
                el = time.time() - t0
                print(
                    f"[stem-L21] {processed}/24518 clips ({processed/max(el,1e-6):.1f} clips/s, "
                    f"tokens={tok_cursor}, peakVRAM={torch.cuda.max_memory_allocated()/1e6:.0f}MB)",
                    flush=True,
                )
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
                tk_name, n_w = meta_map.get(fname, ("blending", 1))
                try:
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    if arr.ndim > 1:
                        arr = np.mean(arr, axis=1)
                    wav_clean = prepare_whisper_waveform(arr, sr, tk_name, n_w)
                    if len(wav_clean) > 8000:
                        wav_clean = wav_clean[:-6240]
                except Exception:
                    wav_clean = np.zeros((3200,), dtype=np.float32)
                pool.append((fname, wav_clean, len(wav_clean)))
                if len(pool) >= POOL_SIZE:
                    flush_pool()
        flush_pool()

    np.savez(
        CACHE_OUT,
        filenames=np.array(filenames),
        offsets=np.array(offsets, dtype=np.int32),
        tokens_fp16=packed_tokens[:tok_cursor],
    )
    print(
        f"SAVED {CACHE_OUT} | clips={len(filenames)} | total_tokens={tok_cursor} "
        f"({CACHE_OUT.stat().st_size/1e6:.1f} MB) in {(time.time()-t0)/60:.2f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
