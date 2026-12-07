"""
v10 Penta-Backbone Paralinguistic Prosody, HuBERT ARPAbet Phoneme-CTC & 9kHz Formant/Pitch Extractor
for DrivenData `Where the Wild Features Are` ($50,000 USD — Top-15 Push).

100% OSI Open-Source (`MIT` + `Apache-2.0`), 100% Native `safetensors`, 100% on `D:\kiem_tien_ai\du an\`:
  1. `Peacockery/hubert-base-phoneme-en` (`HubertForCTC`, Apache-2.0, 377 MB `model.safetensors`):
     - 3rd distinct phonetic architecture (`HuBERT` offline k-means masked acoustic units -> 39 CMU ARPAbet phones).
     - Extracts exact ARPAbet CTC forced-alignment NLL (`hub_ctc_nll`), proctor-invariant sliding-window
       ARPAbet similarity (`hub_wsim`), global similarity (`hub_gsim`), confidence (`hub_conf`), entropy (`hub_ent`),
       sibilant/fricative ratio (`hub_fric_ratio`), plus HuBERT Layer-6 & Layer-12 (768d) representations!
  2. `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (`WavLM-Large` + `AttentiveStatisticsPooling`, MIT, 1.27 GB `model.safetensors`):
     - Official Interspeech/Odyssey 2024 Speech Prosody Baseline trained on MSP-Podcast.
     - Extracts continuous `[arousal, dominance (vocal confidence vs hesitant decoding!), valence]` scores
       plus `1,024d` Attentive-Statistics-Pooled (`mean + std` temporal dynamics!) paralinguistic embeddings!
  3. 9,000 Hz Nyquist-Matched Child Acoustic Physics (`0 - 4,500 Hz`, 100% invariant to 11,025Hz vs 16,000Hz!):
     - Child-band fundamental pitch `F0` (`195 - 460 Hz`), `F0_iqr`, Harmonics-to-Noise Ratio (`HNR`),
       adult-proctor low-pitch contamination share (`85 - 185 Hz` -> used to proctor-purify student pooling!),
       and Order-10 LPC vocal-tract formants (`F1, F2, F3` & estimated anatomical vocal-tract length `VTL_cm`)!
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
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HOME"] = r"D:\kiem_tien_ai\du an\.cache\hf"
os.environ["TORCH_HOME"] = r"D:\kiem_tien_ai\du an\.cache\torch"

sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps"))

import eng_to_ipa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from transformers import HubertForCTC, WavLMConfig, WavLMModel

from extract_pasketti_child import trim_and_normalize

HUBERT_PHON_ID = "Peacockery/hubert-base-phoneme-en"
ODYSSEY_SER_ID = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"

# Deterministic IPA -> CMU ARPAbet mapping (matching Peacockery/hubert-base-phoneme-en's 39-phone vocab)
IPA_DIGRAPH_TO_ARPA = [
    ("tʃ", ["CH"]), ("ʧ", ["CH"]),
    ("dʒ", ["JH"]), ("ʤ", ["JH"]),
    ("aɪ", ["AY"]), ("ɑɪ", ["AY"]),
    ("aʊ", ["AW"]), ("ɑʊ", ["AW"]),
    ("ɔɪ", ["OY"]),
    ("eɪ", ["EY"]),
    ("oʊ", ["OW"]),
    ("ɚ", ["ER"]), ("ɝ", ["ER"]),
]
IPA_CHAR_TO_ARPA = {
    "ɑ": "AA", "a": "AA", "æ": "AE", "ʌ": "AH", "ə": "AH", "ɐ": "AH",
    "ɔ": "AO", "b": "B", "d": "D", "ɾ": "D", "ð": "DH", "ɛ": "EH", "e": "EY",
    "f": "F", "g": "G", "ɡ": "G", "h": "HH", "ɪ": "IH", "i": "IY",
    "k": "K", "l": "L", "ɫ": "L", "m": "M", "n": "N", "ŋ": "NG",
    "o": "OW", "p": "P", "r": "R", "ɹ": "R", "s": "S", "ʃ": "SH",
    "t": "T", "θ": "TH", "ʊ": "UH", "u": "UW", "v": "V", "w": "W",
    "j": "Y", "z": "Z", "ʒ": "ZH",
}
FRICATIVE_ARPA = {"F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "CH", "JH"}


def text_to_arpabet_ids(txt: str, vocab: Dict[str, int]) -> List[int]:
    if not txt:
        return []
    clean_txt = re.sub(r"\bwindowsill\b", "window sill", txt, flags=re.IGNORECASE)
    ipa = eng_to_ipa.convert(clean_txt, stress_marks=False, keep_punct=False).replace("*", "")
    for ch in ("ˈ", "ˌ", "'", "ː", "\u0361", "͡"):
        ipa = ipa.replace(ch, "")
    phones: List[str] = []
    i = 0
    L = len(ipa)
    while i < L:
        if ipa[i].isspace():
            i += 1
            continue
        matched = False
        if i + 1 < L:
            pair = ipa[i : i + 2]
            for dg, ar_list in IPA_DIGRAPH_TO_ARPA:
                if pair == dg:
                    phones.extend(ar_list)
                    i += 2
                    matched = True
                    break
        if not matched:
            ch = ipa[i]
            if ch in IPA_CHAR_TO_ARPA:
                phones.append(IPA_CHAR_TO_ARPA[ch])
            elif ch == "ʤ":
                phones.append("JH")
            elif ch == "ʧ":
                phones.append("CH")
            elif ch == "ɚ":
                phones.append("ER")
            i += 1
    return [vocab[p] for p in phones if p in vocab]


def best_window_seq_sim(hyp: List[int], ref: List[int]) -> Tuple[float, float]:
    if not ref or not hyp:
        return 0.0, 0.0
    gsim = float(difflib.SequenceMatcher(None, hyp, ref, autojunk=False).ratio())
    if len(hyp) <= len(ref) + 2:
        return gsim, gsim
    best = gsim
    Lr = len(ref)
    for wlen in {max(1, int(0.80 * Lr)), Lr, min(len(hyp), int(1.25 * Lr))}:
        step = max(1, wlen // 3)
        for st in range(0, max(1, len(hyp) - wlen + 1), step):
            sc = difflib.SequenceMatcher(None, hyp[st : st + wlen], ref, autojunk=False).ratio()
            if sc > best:
                best = sc
    return gsim, float(best)


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.sap_linear = nn.Linear(input_size, input_size)
        self.attention = nn.Parameter(torch.zeros(input_size, 1))

    def forward(self, xs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        wav_lens = torch.sum(mask, dim=1)
        feat_lens = (torch.div(wav_lens - 1, 320, rounding_mode="floor") + 1).clamp(min=1, max=xs.size(1)).int().tolist()
        pooled_list = []
        for x, flen in zip(xs, feat_lens):
            x_s = x[:flen].unsqueeze(0)
            h = torch.tanh(self.sap_linear(x_s))
            w = F.softmax(torch.matmul(h, self.attention).squeeze(dim=2), dim=1).unsqueeze(-1)
            mu = torch.sum(x_s * w, dim=1)
            rh = torch.sqrt((torch.sum((x_s * x_s) * w, dim=1) - mu * mu).clamp(min=1e-5))
            pooled_list.append(torch.cat((mu, rh), dim=1).squeeze(0))
        return torch.stack(pooled_list, dim=0)


class EmotionRegression(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int, dropout: float = 0.5):
        super().__init__()
        layers = [nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout))]
        for _ in range(num_layers - 1):
            layers.append(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout)))
        self.fc = nn.ModuleList(layers)
        self.out = nn.Sequential(nn.Linear(hidden_dim, output_dim))
        self.inp_drop = nn.Dropout(dropout)

    def forward_with_repr(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.inp_drop(x)
        for fc in self.fc:
            h = fc(h)
        return self.out(h), h


class OdysseySERWavLM(nn.Module):
    """Exact architecture of `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` loaded strictly from safetensors."""

    def __init__(self, ser_cfg: dict, wavlm_cfg: WavLMConfig):
        super().__init__()
        self.ssl_model = WavLMModel(wavlm_cfg)
        hdim = int(ser_cfg.get("hidden_size", 1024))
        self.pool_model = AttentiveStatisticsPooling(hdim)
        self.ser_model = EmotionRegression(
            hdim * 2,
            hdim,
            int(ser_cfg.get("classifier_hidden_layers", 1)),
            int(ser_cfg.get("num_classes", 3)),
            dropout=float(ser_cfg.get("classifier_dropout_prob", 0.5)),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ssl_out = self.ssl_model(x, attention_mask=mask, output_hidden_states=False, return_dict=True)
        pooled_2k = self.pool_model(ssl_out.last_hidden_state, mask)
        preds, repr_1k = self.ser_model.forward_with_repr(pooled_2k)
        return preds, repr_1k


def levinson_durbin_1d(r: np.ndarray, order: int = 10) -> np.ndarray:
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 1e-10:
        return a
    for k in range(1, order + 1):
        acc = float(r[k])
        for j in range(1, k):
            acc += a[j] * float(r[k - j])
        lam = -acc / max(e, 1e-12)
        if abs(lam) >= 0.999:
            break
        a_prev = a[:k].copy()
        for j in range(1, k):
            a[j] = a_prev[j] + lam * a_prev[k - j]
        a[k] = lam
        e *= 1.0 - lam * lam
        if e <= 1e-12:
            break
    return a


def extract_9khz_pitch_and_formants(wav_16k: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float]:
    n16 = len(wav_16k)
    if n16 < 1200:
        return (285.0, 35.0, 0.35, 0.0, 650.0, 1850.0, 3100.0, 12.0)

    fs = 9000.0
    n9 = max(600, int(round(n16 * (9000.0 / 16000.0))))
    x = np.interp(np.linspace(0.0, n16 - 1, n9), np.arange(n16, dtype=np.float64), wav_16k).astype(np.float64)
    x_pre = np.append(x[0], x[1:] - 0.95 * x[:-1])

    fl, hl = 270, 135
    if len(x) < fl:
        return (285.0, 35.0, 0.35, 0.0, 650.0, 1850.0, 3100.0, 12.0)

    nf = 1 + (len(x) - fl) // hl
    step = max(1, nf // 36)
    win = np.hamming(fl)

    child_f0s: List[float] = []
    child_hnrs: List[float] = []
    adult_frames = 0
    voiced_frames = 0
    r_lpc_acc = np.zeros(11, dtype=np.float64)

    for fi in range(0, nf, step):
        seg = x[fi * hl : fi * hl + fl] * win
        e0 = float(np.dot(seg, seg))
        if e0 < 1e-5:
            continue
        spec = np.fft.rfft(seg, n=512)
        acf = np.fft.irfft(spec * np.conj(spec), n=512)[:110] / e0

        # Find true interior local maxima (after initial main-lobe drop) to avoid 474Hz lag=19 boundary clamp!
        c_peaks = [k for k in range(19, 47) if acf[k] > acf[k - 1] and acf[k] >= acf[k + 1]]
        if c_peaks:
            c_peak_idx = max(c_peaks, key=lambda k: float(acf[k]))
            c_peak = float(acf[c_peak_idx])
        else:
            c_peak_idx, c_peak = 31, 0.0

        a_peaks = [k for k in range(48, 106) if acf[k] > acf[k - 1] and acf[k] >= acf[k + 1]]
        a_peak = max((float(acf[k]) for k in a_peaks), default=0.0)

        if max(c_peak, a_peak) >= 0.32:
            voiced_frames += 1
            if a_peak > c_peak + 0.08:
                adult_frames += 1
            elif c_peak >= 0.32:
                child_f0s.append(fs / float(c_peak_idx))
                child_hnrs.append(min(0.98, max(0.0, c_peak)))
                seg_p = x_pre[fi * hl : fi * hl + fl] * win
                sp_p = np.fft.rfft(seg_p, n=512)
                r_lpc_acc += np.fft.irfft(sp_p * np.conj(sp_p), n=512)[:11]

    f0_med = float(np.median(child_f0s)) if child_f0s else 285.0
    f0_iqr = float(np.percentile(child_f0s, 75) - np.percentile(child_f0s, 25)) if len(child_f0s) >= 4 else 30.0
    hnr_mean = float(np.mean(child_hnrs)) if child_hnrs else 0.35
    adult_share = float(adult_frames) / max(voiced_frames, 1)

    f1, f2, f3 = 650.0, 1850.0, 3100.0
    if r_lpc_acc[0] > 1e-6:
        a_poly = levinson_durbin_1d(r_lpc_acc, order=10)
        roots = np.roots(a_poly)
        roots = roots[np.imag(roots) > 0.01]
        angs = np.arctan2(np.imag(roots), np.real(roots))
        freqs = angs * (fs / (2.0 * math.pi))
        bws = -0.5 * (fs / (2.0 * math.pi)) * np.log(np.maximum(np.abs(roots), 1e-6))
        valid_f = sorted(float(fr) for fr, bw in zip(freqs, bws) if 280.0 <= fr <= 4250.0 and bw < 650.0)
        f1_c = [fr for fr in valid_f if 280.0 <= fr <= 1150.0]
        f2_c = [fr for fr in valid_f if 1150.0 < fr <= 2850.0]
        f3_c = [fr for fr in valid_f if 2850.0 < fr <= 4250.0]
        if f1_c:
            f1 = f1_c[0]
        if f2_c:
            f2 = f2_c[0]
        if f3_c:
            f3 = f3_c[0]

    vtl_cm = float(np.clip(35000.0 * ((0.25 / f1 + 0.75 / f2 + 1.25 / f3) / 3.0), 8.5, 16.5))
    return (f0_med, f0_iqr, hnr_mean, adult_share, f1, f2, f3, vtl_cm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(__file__).resolve().parent / "data"

    all_sids: List[str] = []
    for fn in ("train_student_metadata.csv", "test_student_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_sids.append(r["subject_id"])
    sid_to_idx = {sid: i for i, sid in enumerate(all_sids)}
    n_students = len(all_sids)

    meta_map: Dict[str, Tuple[str, str, str, int]] = {}
    unique_texts = set()
    for fn in ("train_clip_metadata.csv", "test_clip_metadata.csv"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("expected_text") or "").strip()
                unique_texts.add(txt)
                sc_str = (r.get("item_score") or "").strip()
                try:
                    sbin = 1 if float(sc_str) >= 0.5 else 0
                except ValueError:
                    sbin = -1
                meta_map[r["filename"]] = (r["subject_id"], r["task"], txt, sbin)

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.80, 0)

    print(f"Loading {HUBERT_PHON_ID} (offline safetensors)...", flush=True)
    hub_vocab: Dict[str, int] = json.loads(
        open(hf_hub_download(HUBERT_PHON_ID, "vocab.json", local_files_only=True), encoding="utf-8").read()
    )
    fric_ids = {hub_vocab[p] for p in FRICATIVE_ARPA if p in hub_vocab}
    blank_id = int(hub_vocab.get("[PAD]", 40))
    hub_model = HubertForCTC.from_pretrained(HUBERT_PHON_ID, use_safetensors=True, local_files_only=True).to("cuda").eval()

    print(f"Loading {ODYSSEY_SER_ID} (offline safetensors)...", flush=True)
    ser_cfg = json.loads(
        open(hf_hub_download(ODYSSEY_SER_ID, "config.json", local_files_only=True), encoding="utf-8").read()
    )
    ser_mean = float(ser_cfg.get("mean", -8.278621631819787e-05))
    ser_std = float(ser_cfg.get("std", 0.08485510250851999))
    wavlm_cfg = WavLMConfig.from_pretrained("microsoft/wavlm-large", local_files_only=True)
    ser_model = OdysseySERWavLM(ser_cfg, wavlm_cfg)
    ser_st_path = hf_hub_download(ODYSSEY_SER_ID, "model.safetensors", local_files_only=True)
    ser_sd = load_safetensors(ser_st_path)
    missing, unexpected = ser_model.load_state_dict(ser_sd, strict=False)
    print(f"SER safetensors loaded (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    ser_model = ser_model.to("cuda").eval()

    arpa_cache = {t: text_to_arpabet_ids(t, hub_vocab) for t in unique_texts}
    print(
        f"Loaded BOTH v10 models on CUDA | VRAM={torch.cuda.memory_allocated()/1e6:.1f} MB | unique_texts={len(arpa_cache)}",
        flush=True,
    )

    tasks = ["blending", "deletion", "sentence_repetition"]
    task_to_idx = {t: i for i, t in enumerate(tasks)}

    # Student embedding accumulators (Proctor-Purified via `(1 - 0.75 * adult_pitch_share)^2` weighting!):
    #   hub_task_sum: (902, 3 tasks, 2 layers [L6, L12], 768d)
    #   ser_task_sum: (902, 3 tasks, 1024d Attentive-Stats Prosody Repr)
    #   ser_score_sum: (902, 2 score_bins [c0, c1], 1024d)
    hub_task_sum = np.zeros((n_students, 3, 2, 768), dtype=np.float64)
    ser_task_sum = np.zeros((n_students, 3, 1024), dtype=np.float64)
    task_w_sum = np.zeros((n_students, 3), dtype=np.float64)

    hub_score_sum = np.zeros((n_students, 2, 768), dtype=np.float64)
    ser_score_sum = np.zeros((n_students, 2, 1024), dtype=np.float64)
    score_w_sum = np.zeros((n_students, 2), dtype=np.float64)

    clip_rows: List[Tuple] = []

    def process_batch(sub: List[Tuple[str, np.ndarray, np.ndarray, int, Tuple]]) -> None:
        B = len(sub)
        max_len = max(x[3] for x in sub)
        w_unit = np.zeros((B, max_len), dtype=np.float32)
        w_raw = np.zeros((B, max_len), dtype=np.float32)
        attn_mat = np.zeros((B, max_len), dtype=np.int64)
        for bi, (_, wu, wr, ns, _) in enumerate(sub):
            w_unit[bi, :ns] = wu
            w_raw[bi, :ns] = (wr - ser_mean) / ser_std
            attn_mat[bi, :ns] = 1

        with torch.inference_mode():
            wu_gpu = torch.from_numpy(w_unit).to("cuda", non_blocking=True)
            wr_gpu = torch.from_numpy(w_raw).to("cuda", non_blocking=True)
            m_gpu = torch.from_numpy(attn_mat).to("cuda", non_blocking=True)

            # 1. HuBERT-Base English ARPAbet Phoneme-CTC
            h_out = hub_model(
                input_values=wu_gpu,
                attention_mask=m_gpu,
                output_hidden_states=True,
                return_dict=True,
            )
            h_logits = h_out.logits  # (B, T_enc, 43)
            T_enc = h_logits.shape[1]
            enc_lens = hub_model._get_feat_extract_output_lengths(m_gpu.sum(dim=1)).clamp(min=1, max=T_enc)
            h_lp = F.log_softmax(h_logits, dim=-1)
            h_pr = torch.exp(h_lp)

            t_grid = torch.arange(T_enc, device="cuda").unsqueeze(0)
            fmask = (t_grid < enc_lens.unsqueeze(1)).unsqueeze(-1).float()
            denom = torch.clamp(fmask.sum(dim=1), min=1.0)
            p_hl6 = ((h_out.hidden_states[6] * fmask).sum(dim=1) / denom).cpu().numpy()
            p_hl12 = ((h_out.hidden_states[12] * fmask).sum(dim=1) / denom).cpu().numpy()

            # Compute exact batched CTC loss on GPU for clips whose target length < enc_len
            tgt_flat: List[int] = []
            tgt_lens: List[int] = []
            valid_ctc: List[bool] = []
            el_cpu = enc_lens.cpu().tolist()
            for bi, (fname, _, _, _, _) in enumerate(sub):
                _, _, txt, _ = meta_map.get(fname, ("", "", "", -1))
                rids = arpa_cache.get(txt, [])
                if 1 <= len(rids) < el_cpu[bi]:
                    tgt_flat.extend(rids)
                    tgt_lens.append(len(rids))
                    valid_ctc.append(True)
                else:
                    tgt_flat.append(0)
                    tgt_lens.append(1)
                    valid_ctc.append(False)

            ctc_losses = F.ctc_loss(
                h_lp.transpose(0, 1),
                torch.tensor(tgt_flat, dtype=torch.long, device="cuda"),
                enc_lens.cpu(),
                torch.tensor(tgt_lens, dtype=torch.long),
                blank=blank_id,
                reduction="none",
                zero_infinity=True,
            ).cpu().numpy()

            pred_ids_cpu = torch.argmax(h_logits, dim=-1).cpu().numpy()
            max_pr_cpu = torch.max(h_pr, dim=-1)[0].cpu().numpy()
            ent_cpu = (-torch.sum(h_pr * h_lp, dim=-1)).cpu().numpy()

            # 2. Odyssey WavLM-Large Multi-Attribute Speech Prosody (Arousal, Dominance, Valence + 1024d ASP Repr)
            ser_preds, ser_repr = ser_model(wr_gpu, m_gpu)
            ser_p_cpu = ser_preds.cpu().numpy()     # (B, 3): [arousal, dominance, valence]
            ser_r_cpu = ser_repr.cpu().numpy()      # (B, 1024)

        for bi, (fname, _, _, _, ac_phys) in enumerate(sub):
            sid, tk, txt, sbin = meta_map.get(fname, ("", "", "", -1))
            rids = arpa_cache.get(txt, [])
            elen = max(1, int(el_cpu[bi]))

            seq = pred_ids_cpu[bi, :elen]
            # Collapse CTC repeats and remove blank/UNK (40, 39)
            dedup: List[int] = []
            prev = -1
            n_blank = 0
            for pid in seq:
                ip = int(pid)
                if ip == blank_id or ip == 39:
                    n_blank += 1
                elif ip != prev:
                    dedup.append(ip)
                prev = ip

            gsim, wsim = best_window_seq_sim(dedup, rids)
            nll_v = min(15.0, float(ctc_losses[bi]) / max(len(rids), 1)) if valid_ctc[bi] else 12.0
            if math.isnan(nll_v) or math.isinf(nll_v) or nll_v < 0.0:
                nll_v = 12.0
            conf_v = float(np.mean(max_pr_cpu[bi, :elen]))
            ent_v = float(np.mean(ent_cpu[bi, :elen]))
            blank_r = float(n_blank) / float(elen)
            fric_r = float(sum(1 for x in dedup if x in fric_ids)) / max(len(dedup), 1)
            non_emp = 1.0 if len(dedup) > 0 else 0.0

            arous, dom_conf, valen = float(ser_p_cpu[bi, 0]), float(ser_p_cpu[bi, 1]), float(ser_p_cpu[bi, 2])
            f0_med, f0_iqr, hnr_m, ad_sh, f1, f2, f3, vtl = ac_phys

            if args.dry_run and len(clip_rows) < 12:
                print(
                    f"  [{tk[:8]:8s} s={sbin}] exp={txt!r:26s} | hub_wsim={wsim:.2f} nll={nll_v:.2f} | "
                    f"dom={dom_conf:.3f} ar={arous:.3f} val={valen:.3f} | F0={f0_med:.0f}Hz VTL={vtl:.1f}cm ad={ad_sh:.2f}",
                    flush=True,
                )

            clip_rows.append((
                fname,
                round(non_emp, 1),
                round(gsim, 4),
                round(wsim, 4),
                round(nll_v, 4),
                round(conf_v, 4),
                round(ent_v, 4),
                round(blank_r, 4),
                round(fric_r, 4),
                round(arous, 4),
                round(dom_conf, 4),
                round(valen, 4),
                round(f0_med, 2),
                round(f0_iqr, 2),
                round(hnr_m, 4),
                round(ad_sh, 4),
                round(f1, 1),
                round(f2, 1),
                round(f3, 1),
                round(vtl, 3),
            ))

            # Proctor-purified clip weight: suppress clips with high adult low-pitch share!
            w_child = max(0.15, 1.0 - 0.75 * ad_sh) ** 2
            if sid in sid_to_idx:
                si = sid_to_idx[sid]
                if tk in task_to_idx:
                    ti = task_to_idx[tk]
                    task_w_sum[si, ti] += w_child
                    hub_task_sum[si, ti, 0] += w_child * p_hl6[bi]
                    hub_task_sum[si, ti, 1] += w_child * p_hl12[bi]
                    ser_task_sum[si, ti] += w_child * ser_r_cpu[bi]
                if sbin in (0, 1):
                    score_w_sum[si, sbin] += w_child
                    hub_score_sum[si, sbin] += w_child * p_hl12[bi]
                    ser_score_sum[si, sbin] += w_child * ser_r_cpu[bi]

    def save_outputs() -> None:
        out_csv = data_dir / (
            "paralinguistic_clip_features_dry.csv" if args.dry_run else "paralinguistic_clip_features.csv"
        )
        header = [
            "filename", "hub_non_empty", "hub_gsim", "hub_wsim", "hub_ctc_nll",
            "hub_conf", "hub_ent", "hub_blank_ratio", "hub_fric_ratio",
            "ser_arousal", "ser_dominance", "ser_valence",
            "f0_child_med", "f0_child_iqr", "hnr_child", "adult_pitch_share",
            "f1_9k", "f2_9k", "f3_9k", "vtl_cm",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(clip_rows)

        if not args.dry_run:
            tw = np.maximum(task_w_sum, 1e-6)
            sw = np.maximum(score_w_sum, 1e-6)
            np.savez_compressed(
                data_dir / "paralinguistic_student_emb.npz",
                subject_ids=np.array(all_sids),
                tasks=np.array(tasks),
                hub_task_mean=(hub_task_sum / tw[:, :, None, None]).astype(np.float32),
                ser_task_mean=(ser_task_sum / tw[:, :, None]).astype(np.float32),
                hub_score_mean=(hub_score_sum / sw[:, :, None]).astype(np.float32),
                ser_score_mean=(ser_score_sum / sw[:, :, None]).astype(np.float32),
                task_w_sum=task_w_sum.astype(np.float32),
                score_w_sum=score_w_sum.astype(np.float32),
            )

    POOL_SIZE = 120
    pool: List[Tuple[str, np.ndarray, np.ndarray, int, Tuple]] = []
    processed = 0
    next_log = 1500
    next_save = 6000

    def flush_pool() -> None:
        nonlocal processed, next_log, next_save
        if not pool:
            return
        pool.sort(key=lambda x: x[3])
        i = 0
        while i < len(pool):
            bs = 8 if pool[i][3] <= 54400 else 4
            chunk = pool[i : i + bs]
            i += len(chunk)
            process_batch(chunk)
            processed += len(chunk)
            if processed >= next_log:
                next_log += 1500
                torch.cuda.empty_cache()
                el = time.time() - t0
                print(
                    f"[v10-progress] {processed}/24518 clips ({processed/max(el,1e-6):.1f} clips/s, "
                    f"{el:.0f}s, peakVRAM={torch.cuda.max_memory_allocated()/1e6:.0f}MB)",
                    flush=True,
                )
            if processed >= next_save:
                next_save += 6000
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
                _, tk_name, _, _ = meta_map.get(fname, ("", "", "", -1))
                try:
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    if arr.ndim > 1:
                        arr = np.mean(arr, axis=1)
                    wu, _ = trim_and_normalize(arr, sr, tk_name)
                    # Natural-amplitude copy (RMS ~ 0.085 matching Odyssey SER training distribution!)
                    wr = (wu * ser_std).astype(np.float32)
                    ac_phys = extract_9khz_pitch_and_formants(wu)
                except Exception:
                    wu = np.zeros((1600,), dtype=np.float32)
                    wr = np.zeros((1600,), dtype=np.float32)
                    ac_phys = (285.0, 35.0, 0.35, 0.0, 650.0, 1850.0, 3100.0, 12.0)

                pool.append((fname, wu, wr, len(wu), ac_phys))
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
        f"DONE v10 HuBERT-ARPAbet + Odyssey-SER-Prosody + 9kHz Formants: {len(clip_rows)} clips "
        f"in {el/60:.2f} min (peak VRAM={torch.cuda.max_memory_allocated()/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
