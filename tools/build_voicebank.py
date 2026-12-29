#!/usr/bin/env python3
"""
Custom Voicebank Builder for Rozmovlyalka (ip2f / lp2f / Sd2f).

Supports 3 workflows:
  1. --generate-reclist <file.txt>
     Generates a Russian/Ukrainian VCV nonsense-syllable recording list
     (168 minimal MVP entries or 366 full stressed+unstressed+VV entries).

  2. --from-wavs <wav_dir> --output <bank_dir> --reclist <file.txt>
     Automatically trims, splits (energy valley detector), resamples to
     11025 Hz unsigned 8-bit mono PCM, and compiles ip2f/lp2f/Sd2f compatible
     with both Python Rozmovlyalka and original Rozm.exe (snf2/snf3 slots).

  3. --from-utau <utau_bank_dir> --output <bank_dir> [--pitch-hint D4]
     Universal UTAU -> Rozmovlyalka compiler supporting:
       - Japanese VCV+CV banks (Hiragana, Katakana ヴ, extended kana, 'v R' releases)
       - CV-only banks (synthesizes missing VC, VV, C_, and partial CV transitions)
       - Multipitch banks (auto-picks median pitch layer, or explicit --pitch-hint)
       - Romaji CV/VCV banks (including native la/li/lu/le/lo, va/vi/vu/ve/vo)
       - Balanced RMS leveling for quiet banks (e.g. Ruko♂)
       - Full Russian/Ukrainian coverage (including л/л' fallback from р/р' when absent)

  4. --from-vocaloid <ddb_or_dir> --output <bank_dir> [--pitch-hint C4]
     VOCALOID (.ddi + unencrypted .ddb) -> Rozmovlyalka compiler:
       - Uses native ART diphones (V->C, C->V, V->V, Sil->V, V->Sil) directly
       - Uses snd_cutoff + EpR frame spans for accurate transition windows
       - Supports multipitch banks (auto-picks natural speaking pitch layer or --pitch-hint)
       - Maps Japanese & English VOCALOID X-SAMPA (including palatalized b'/k'/t'/d'/J/4'/C/Z)
"""

import argparse
import json
import os
import re
import struct
import sys
import tempfile
import unicodedata
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as signal

SAMPLE_RATE = 11025
HQ_SAMPLE_RATE = 44100
MATRIX_SIZE = 42  # 42 x 42 = 1764 diphone slots
SUPPORTED_FORMATS = ('snf3', 'snf2', 'snf1', 'hq')
SNF2_OMIT_STOPS = {12, 13, 24, 29, 32, 36, 37}  # т', ц', к, п, т, ц, ч (Rozm.exe snf2 rule 0x466f0c)

# Phoneme indices (matching phoneme_synth.py & Rozm.exe 0xd2..0xfb)
STRESSED_VOWELS = {'А': 0, 'Е': 1, 'И': 2, 'І': 3, 'О': 4, 'У': 5}
UNSTRESSED_VOWELS = {'а': 14, 'е': 19, 'и': 22, 'і': 39, 'о': 28, 'у': 33}
VOWEL_STRESS_PAIR = {0: 14, 1: 19, 2: 22, 3: 39, 4: 28, 5: 33}
VOWEL_ALL = set(STRESSED_VOWELS.values()) | set(UNSTRESSED_VOWELS.values())
STRESSED_VOWEL_LIST = [0, 1, 2, 3, 4, 5]

CONSONANTS = {
    "д’": 6, "з’": 7, "л’": 8, "н’": 9, "р’": 10, "с’": 11, "т’": 12, "ц’": 13,
    "б": 15, "в": 16, "г": 17, "д": 18, "ж": 20, "з": 21, "й": 23, "к": 24,
    "л": 25, "м": 26, "н": 27, "п": 29, "р": 30, "с": 31, "т": 32, "ф": 34,
    "х": 35, "ц": 36, "ч": 37, "ш": 38,
}
ID_TO_NAME = {
    0: 'А', 1: 'Е', 2: 'И', 3: 'І', 4: 'О', 5: 'У',
    6: "д’", 7: "з’", 8: "л’", 9: "н’", 10: "р’", 11: "с’", 12: "т’", 13: "ц’",
    14: 'а', 15: 'б', 16: 'в', 17: 'г', 18: 'д', 19: 'е', 20: 'ж', 21: 'з',
    22: 'и', 23: 'й', 24: 'к', 25: 'л', 26: 'м', 27: 'н', 28: 'о', 29: 'п',
    30: 'р', 31: 'с', 32: 'т', 33: 'у', 34: 'ф', 35: 'х', 36: 'ц', 37: 'ч',
    38: 'ш', 39: 'і', 40: '_', 41: '._',
}
SOFT_HARD_MIRROR = {
    6: 18, 18: 6, 7: 21, 21: 7, 8: 25, 25: 8, 9: 27, 27: 9,
    10: 30, 30: 10, 11: 31, 31: 11, 12: 32, 32: 12, 13: 36, 36: 13,
}

# Phonetic classes for accurate Rozmovlyalka diphone midpoint splitting
FRICATIVE_IDS = {7, 11, 16, 20, 21, 31, 34, 35, 38}              # з',с',в,ж,з,с,ф,х,ш
STOP_AFFRICATE_IDS = {6, 12, 13, 15, 17, 18, 24, 29, 32, 36, 37} # д',т',ц',б,г,д,к,п,т,ц,ч
NASAL_IDS = {9, 26, 27}                                          # н',м,н
TAP_GLIDE_IDS = {8, 10, 23, 25, 30}                              # л',р',й,л,р
SONORANT_IDS = NASAL_IDS | TAP_GLIDE_IDS
# Stops, affricates, and single-tap/glide consonants must NOT emit (_->C), matching original snf3:
# otherwise (_->C) + (C->V) plays the burst/flap twice (e.g. 'п-привет', 'к-карл', 'р-рама')!
OMIT_INITIAL_ATTACK_IDS = STOP_AFFRICATE_IDS | TAP_GLIDE_IDS

SLUG_MAP = {
    0: 'A', 1: 'E', 2: 'Y', 3: 'I', 4: 'O', 5: 'U',
    6: 'dj', 7: 'zj', 8: 'lj', 9: 'nj', 10: 'rj', 11: 'sj', 12: 'tj', 13: 'tsj',
    14: 'a', 15: 'b', 16: 'v', 17: 'g', 18: 'd', 19: 'e', 20: 'zh', 21: 'z',
    22: 'y', 23: 'j', 24: 'k', 25: 'l', 26: 'm', 27: 'n', 28: 'o', 29: 'p',
    30: 'r', 31: 's', 32: 't', 33: 'u', 34: 'f', 35: 'h', 36: 'ts', 37: 'ch',
    38: 'sh', 39: 'i',
}

VOWEL_DISP_HARD = {0: 'а', 1: 'э', 2: 'ы', 3: 'и', 4: 'о', 5: 'у', 14: 'а', 19: 'э', 22: 'ы', 28: 'о', 33: 'у', 39: 'и'}
VOWEL_DISP_SOFT = {0: 'я', 1: 'е', 2: 'и', 3: 'и', 4: 'ё', 5: 'ю', 14: 'я', 19: 'е', 22: 'и', 28: 'ё', 33: 'ю', 39: 'и'}


def _load_wav_mono_float(path: str) -> Tuple[np.ndarray, int]:
    """Loads PCM WAV (8/16/24/32-bit) or soundfile-supported audio as float32 [-1, 1]."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32', always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data.astype(np.float32), int(sr)
    except Exception:
        with wave.open(path, 'rb') as w:
            ch = w.getnchannels()
            sw = w.getsampwidth()
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
        if sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            arr = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype='<i4').astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr.astype(np.float32), int(sr)


def _resample_to_sr(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if len(audio) == 0 or sr == target_sr:
        return audio.astype(np.float32)
    g = int(np.gcd(sr, target_sr))
    return signal.resample_poly(audio.astype(np.float32), target_sr // g, sr // g).astype(np.float32)


def _resample_to_11025(audio: np.ndarray, sr: int) -> np.ndarray:
    return _resample_to_sr(audio, sr, SAMPLE_RATE)


def _trim_silence(audio: np.ndarray, sr: int, thresh: float = 0.015, pad_ms: float = 18.0) -> np.ndarray:
    if len(audio) == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        return audio
    eff = max(thresh * peak, 0.003)
    idx = np.where(np.abs(audio) >= eff)[0]
    if len(idx) == 0:
        return audio
    pad = int(sr * pad_ms * 0.001)
    return audio[max(0, int(idx[0]) - pad):min(len(audio), int(idx[-1]) + pad)]


def _fade_edges(audio: np.ndarray, sr: int, ms: float = 4.0) -> np.ndarray:
    out = audio.copy()
    n = min(int(sr * ms * 0.001), len(out) // 4)
    if n > 2:
        out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return out


def _crossfade_join(a: np.ndarray, b: np.ndarray, xfade_samples: int) -> np.ndarray:
    """Equal-power Hann crossfade joining two short diphone halves."""
    if len(a) == 0:
        return b.copy()
    if len(b) == 0:
        return a.copy()
    ov = min(xfade_samples, len(a) // 2, len(b) // 2)
    if ov < 4:
        return np.concatenate([a, b]).astype(np.float32)
    t = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)
    mid = a[-ov:] * np.cos(t) + b[:ov] * np.sin(t)
    return np.concatenate([a[:-ov], mid, b[ov:]]).astype(np.float32)


def _float_to_u8(audio: np.ndarray) -> bytes:
    """Converts normalized float32 [-1, 1] audio into unsigned 8-bit 11025 Hz PCM bytes."""
    if len(audio) == 0:
        return b""
    a = audio - float(np.mean(audio))
    if len(a) > 32:
        b, ac = signal.butter(3, 4900.0 / (SAMPLE_RATE * 0.5), btype='lowpass')
        a = signal.filtfilt(b, ac, a).astype(np.float32)
    a = np.clip(a, -1.0, 1.0)
    return np.clip(np.round(a * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()


def _float_to_s16(audio: np.ndarray, sr: int = HQ_SAMPLE_RATE) -> bytes:
    """Converts normalized float32 [-1, 1] audio into lossless 16-bit signed LE mono PCM."""
    if len(audio) == 0:
        return b""
    a = audio - float(np.mean(audio))
    if len(a) > 48:
        # Gentle 30 Hz sub-bass DC cleanup only — preserve FULL studio spectrum up to Nyquist!
        b, ac = signal.butter(2, 30.0 / (sr * 0.5), btype='highpass')
        a = signal.filtfilt(b, ac, a).astype(np.float32)
    a = np.clip(a, -1.0, 1.0)
    return np.clip(np.round(a * 32767.0), -32768, 32767).astype('<i2').tobytes()


def _build_snf1_chunk(pcm_u8: bytes, p1: int, p2: int, med_f0_hz: float, is_female: bool) -> bytes:
    """
    Wraps unsigned 8-bit 11025 Hz PCM in an authentic Rozm.exe snf1 speed-block header
    (VA 0x467052..0x4673be): Type 1 (silence), Type 2 (unvoiced), Type 3 (voiced pitch periods).
    Enables working speed slider 1..9 inside original Rozm.exe's snf1 slot!
    """
    if len(pcm_u8) > 65500:
        pcm_u8 = pcm_u8[:65500]
    n = len(pcm_u8)
    if (p1, p2) == (40, 40):
        hdr = bytes([8, 1, 3, 1]) + struct.pack('<HH', 8, n)
        return hdr + pcm_u8
    if p1 in VOWEL_ALL or p2 in VOWEL_ALL:
        f0 = med_f0_hz if med_f0_hz >= 75.0 else (250.0 if is_female else 150.0)
        period = int(np.clip(round(SAMPLE_RATE / f0), 24, 150))
        avail = max(0, n - 8)  # Rozm.exe copies fade_half=8 initial samples on block 0
        num_periods = min(230, avail // period)
        if num_periods >= 2:
            hdr_len = 9 + num_periods
            hdr = (bytes([hdr_len, 1, 3, 3])
                   + struct.pack('<HH', hdr_len, n)
                   + bytes([num_periods])
                   + bytes([period] * num_periods))
            return hdr + pcm_u8
    # Pure consonant or ultra-short slice -> Type 2 unvoiced block
    hdr = bytes([8, 1, 3, 2]) + struct.pack('<HH', 8, n)
    return hdr + pcm_u8


def _populate_sentence_endings(diphones: Dict[Tuple[int, int], np.ndarray], target_sr: int, *, preserve_pitch: bool = True) -> int:
    """Populates slot 41 (V -> ._) with a slightly softer sentence-final fade (no pitch shift)."""
    added = 0
    for v_id in sorted(VOWEL_ALL):
        if (v_id, 41) in diphones or (v_id, 40) not in diphones:
            continue
        base = diphones[(v_id, 40)]
        if len(base) < int(target_sr * 0.03):
            continue
        if preserve_pitch:
            rel = base.astype(np.float32, copy=True)
        else:
            ext_len = int(round(len(base) * 1.16))
            rel = signal.resample(base, ext_len).astype(np.float32)
        fade_n = min(int(target_sr * 0.045), len(rel) // 2)
        if fade_n > 4:
            rel[-fade_n:] *= np.cos(np.linspace(0.0, np.pi * 0.5, fade_n, dtype=np.float32))
        diphones[(v_id, 41)] = rel
        added += 1
    return added


def _normalize_bank_slices(diphones: Dict[Tuple[int, int], np.ndarray], target_rms: float = 0.175) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Balanced global + gentle per-slice RMS leveling with soft tanh limiter.
    Handles quiet male banks (e.g. Ruko♂ rms=0.025) and uneven clips without
    over-boosting pure consonant-silence slices.
    """
    vowel_rms = []
    for (p1, p2), arr in diphones.items():
        if (p1, p2) == (40, 40) or len(arr) < 120:
            continue
        if p1 in VOWEL_ALL or p2 in VOWEL_ALL:
            r = float(np.sqrt(np.mean(arr * arr)))
            if r > 0.004:
                vowel_rms.append(r)

    med_rms = float(np.median(vowel_rms)) if vowel_rms else target_rms
    global_gain = float(np.clip(target_rms / max(med_rms, 1e-4), 0.5, 9.5))

    out: Dict[Tuple[int, int], np.ndarray] = {}
    for k, arr in diphones.items():
        if k == (40, 40):
            out[k] = arr
            continue
        p1, p2 = k
        r = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0
        if (p1 in VOWEL_ALL or p2 in VOWEL_ALL) and r > 0.003:
            local_gain = float(np.clip(target_rms / r, 0.4, 12.0))
            # Geometric blend: preserves natural loudness contrasts while fixing whispered clips
            eff_gain = float(np.sqrt(global_gain * local_gain))
            eff_gain = float(np.clip(eff_gain, global_gain * 0.55, global_gain * 2.1))
        else:
            # Pure consonant attack/release keeps global bank gain so stops don't hiss
            eff_gain = global_gain

        scaled = arr * eff_gain
        out[k] = (np.tanh(scaled * 1.18) / np.tanh(1.18)).astype(np.float32)
    return out


def _estimate_bank_f0_hz(diphones: Dict[Tuple[int, int], np.ndarray], sr: int = SAMPLE_RATE) -> Tuple[float, bool]:
    """
    Estimates the voicebank's median fundamental frequency (Hz) from vowel slices
    across 80..420 Hz so Rozmovlyalka's TD-PSOLA picks the right male/female F0
    range regardless of output folder name.
    """
    min_lag = max(10, int(sr / 420.0))
    max_lag = int(sr / 80.0)
    freqs: List[float] = []

    candidates = [
        (40, 0), (0, 40), (40, 4), (4, 40), (40, 3), (3, 40),
        (40, 1), (1, 40), (40, 5), (5, 40),
        (26, 0), (26, 4), (27, 0), (27, 4), (30, 0), (24, 0),
    ]
    for pair in candidates:
        arr = diphones.get(pair)
        if arr is None or len(arr) < max_lag * 2 + 16:
            continue
        # Focus on steady vowel half
        if pair[0] in VOWEL_ALL and pair[1] == 40:
            reg = arr[:int(len(arr) * 0.8)]
        elif pair[0] == 40 and pair[1] in VOWEL_ALL:
            reg = arr[int(len(arr) * 0.2):]
        else:
            reg = arr[int(len(arr) * 0.4):]
        if len(reg) < max_lag + 20:
            continue
        x = reg - float(np.mean(reg))
        denom = float(np.dot(x, x))
        if denom < 1e-6:
            continue
        hi = min(max_lag, len(x) - 2)
        if min_lag >= hi:
            continue
        nfft = 1 << int(np.ceil(np.log2(2 * len(x))))
        spec = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:hi + 1]
        nac = ac[min_lag:hi + 1] / denom
        # Favor highest-frequency strong peak (>= 85% of global max) to avoid half-pitch sub-harmonics
        gmax = float(np.max(nac))
        if gmax < 0.35:
            continue
        # Local maxima above 0.85 * gmax
        strong = []
        for idx in range(1, len(nac) - 1):
            if nac[idx] >= gmax * 0.85 and nac[idx] >= nac[idx - 1] and nac[idx] >= nac[idx + 1]:
                strong.append(min_lag + idx)
        lag = strong[0] if strong else (min_lag + int(np.argmax(nac)))
        freqs.append(sr / float(lag))

    if not freqs:
        return 0.0, False
    med_hz = float(np.median(freqs))
    return round(med_hz, 1), bool(med_hz >= 205.0)


def _normalize_bank_format(bank_format: str) -> str:
    fmt = (bank_format or 'snf3').strip().lower()
    if fmt == 'studio':
        fmt = 'hq'
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported bank format '{bank_format}'; choose one of: {', '.join(SUPPORTED_FORMATS)}")
    return fmt


def _write_rozm_bank(out_dir: str, diphones: Dict[Tuple[int, int], np.ndarray], meta: dict, *,
                     announce: bool = True, bank_format: str = 'snf3', target_sr: int = SAMPLE_RATE) -> dict:
    """
    Writes Rozmovlyalka voicebank in one of 4 formats:
      - snf3 : 11025 Hz 8-bit headerless (ip2f/lp2f/Sd2f), full matrix + slot 41 (._)
      - snf2 : 11025 Hz 8-bit headerless (ip2f/lp2f/Sd2f), Rozm.exe snf2 stop rule + slot 41 (._)
      - snf1 : 11025 Hz 8-bit WITH Rozm.exe snf1 Type 1/2/3 speed-block headers + pitch marks
      - hq   : EXCLUSIVE 44100 Hz 16-bit lossless PCM (ip2f_hq/lp2f_hq/Sd2f_hq) for upgraded engine
    """
    fmt = _normalize_bank_format(bank_format)
    os.makedirs(out_dir, exist_ok=True)
    ip = [-1] * (MATRIX_SIZE * MATRIX_SIZE)
    lp = [0] * (MATRIX_SIZE * MATRIX_SIZE)
    sd = bytearray()

    if (40, 40) not in diphones:
        diphones[(40, 40)] = np.zeros(int(target_sr * 0.22), dtype=np.float32)

    diphones = _normalize_bank_slices(diphones)
    med_f0_hz, is_female = _estimate_bank_f0_hz(diphones, sr=target_sr)
    sentence_endings = _populate_sentence_endings(diphones, target_sr, preserve_pitch=True)
    meta['sentence_ending_method'] = 'fade_only'

    if fmt == 'snf2':
        for k in list(diphones.keys()):
            if k[0] in VOWEL_ALL and k[1] in SNF2_OMIT_STOPS:
                del diphones[k]

    is_hq = (fmt == 'hq')
    for (p1, p2) in sorted(diphones.keys()):
        if not (0 <= p1 < MATRIX_SIZE and 0 <= p2 < MATRIX_SIZE):
            continue
        arr = diphones[(p1, p2)]
        if is_hq:
            pcm_bytes = (b'\x00\x00' * len(arr)) if (p1, p2) == (40, 40) else _float_to_s16(arr, sr=target_sr)
        else:
            raw_u8 = (b'\x80' * len(arr)) if (p1, p2) == (40, 40) else _float_to_u8(arr)
            if not raw_u8:
                continue
            pcm_bytes = _build_snf1_chunk(raw_u8, p1, p2, med_f0_hz, is_female) if fmt == 'snf1' else raw_u8
        if not pcm_bytes:
            continue
        idx = p1 * MATRIX_SIZE + p2
        ip[idx] = len(sd)
        lp[idx] = len(pcm_bytes)
        sd.extend(pcm_bytes)

    ip_name, lp_name, sd_name = ('ip2f_hq', 'lp2f_hq', 'Sd2f_hq') if is_hq else ('ip2f', 'lp2f', 'Sd2f')
    with open(os.path.join(out_dir, ip_name), 'wb') as f:
        f.write(struct.pack('<1764i', *ip))
    with open(os.path.join(out_dir, lp_name), 'wb') as f:
        f.write(struct.pack('<1764i', *lp))
    with open(os.path.join(out_dir, sd_name), 'wb') as f:
        f.write(sd)

    meta = dict(meta)
    meta['bank_format'] = fmt
    meta['sample_rate'] = target_sr
    meta['sample_width'] = 2 if is_hq else 1
    meta['sentence_endings'] = sentence_endings
    meta['total_diphones'] = sum(1 for x in lp if x > 0)
    meta['sd2f_bytes'] = len(sd)
    if med_f0_hz > 0.0:
        meta['median_f0_hz'] = med_f0_hz
        meta['is_female'] = is_female
    with open(os.path.join(out_dir, 'voice_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if announce:
        _announce_bank(out_dir, meta)
    return meta


def _announce_bank(out_dir: str, meta: dict):
    fmt = meta.get('bank_format', 'snf3')
    fmt_desc = {
        'hq': '44100Hz 16-bit lossless Studio HQ (Sd2f_hq)',
        'snf1': '11025Hz 8-bit WITH snf1 speed-block headers (Rozm.exe snf1)',
        'snf2': '11025Hz 8-bit headerless (Rozm.exe snf2)',
        'snf3': '11025Hz 8-bit headerless (snf3-compatible)',
    }.get(fmt, fmt)
    sd_lbl = 'Sd2f_hq' if fmt == 'hq' else 'Sd2f'
    print(f"Wrote Rozmovlyalka voicebank -> {out_dir}")
    print(f"  Total diphones: {meta['total_diphones']} / 1764 | {sd_lbl}: {meta['sd2f_bytes']:,} bytes | Format: {fmt_desc}")


def _mirror_unstressed_vowels(diphones: Dict[Tuple[int, int], np.ndarray]) -> int:
    """Fills missing unstressed vowel slots directly from stressed copies (preserves original pitch)."""
    added = 0
    for s_id, u_id in VOWEL_STRESS_PAIR.items():
        for (p1, p2), arr in list(diphones.items()):
            np1 = u_id if p1 == s_id else p1
            np2 = u_id if p2 == s_id else p2
            if (np1, np2) != (p1, p2) and (np1, np2) not in diphones:
                diphones[(np1, np2)] = arr.copy()
                added += 1
    return added


# --------------------------------------------------------------------------
# 1. Recording List Generator
# --------------------------------------------------------------------------
def generate_reclist(out_path: str, full: bool = False):
    """Generates a UTF-8 tab-separated Russian/Ukrainian VCV reclist."""
    lines = [
        "# Rozmovlyalka Custom Voicebank Recording List",
        "# Записывайте каждый слог ровным голосом (моно WAV, 44100 или 11025 Гц),",
        "# сохраняя файл в папку WAV под именем <id>.wav (например: vcv_p_A.wav).",
        "# Формат: id <TAB> произнести <TAB> v_id,c_id,v_id",
        "",
    ]

    v_ids = sorted(STRESSED_VOWELS.values()) + (sorted(UNSTRESSED_VOWELS.values()) if full else [])
    c_ids = sorted(CONSONANTS.values())
    entries = 0

    for c_id in c_ids:
        is_soft = c_id in (6, 7, 8, 9, 10, 11, 12, 13)
        c_disp = ID_TO_NAME[c_id].replace("’", "")
        vmap = VOWEL_DISP_SOFT if is_soft else VOWEL_DISP_HARD
        for v_id in v_ids:
            v_disp = vmap[v_id]
            slug = f"vcv_{SLUG_MAP[c_id]}_{SLUG_MAP[v_id]}"
            prompt = f"{v_disp}-{c_disp}{v_disp}"
            if is_soft and v_id in (2, 22):
                prompt = f"{v_disp}-{c_disp}и"
            lines.append(f"{slug}\t{prompt}\t{v_id},{c_id},{v_id}")
            entries += 1

    if full:
        for v1 in sorted(STRESSED_VOWELS.values()):
            for v2 in sorted(STRESSED_VOWELS.values()):
                if v1 == v2:
                    continue
                slug = f"vv_{SLUG_MAP[v1]}_{SLUG_MAP[v2]}"
                prompt = f"{VOWEL_DISP_HARD[v1]}-{VOWEL_DISP_HARD[v2]}"
                lines.append(f"{slug}\t{prompt}\t{v1},{v2}")
                entries += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated reclist: {out_path} ({entries} entries, full={full})")


# --------------------------------------------------------------------------
# 2. Custom WAV Folder Compiler (VCV auto-splitter)
# --------------------------------------------------------------------------
def _find_vcv_boundaries(audio: np.ndarray, sr: int) -> Tuple[int, int, int]:
    """Finds (v1_mid, c_mid, v2_mid) inside a trimmed V1-C-V2 utterance."""
    n = len(audio)
    win = max(64, int(sr * 0.015))
    hop = max(16, win // 3)
    env = np.array([
        float(np.sqrt(np.mean(audio[i:i + win] ** 2)))
        for i in range(0, max(1, n - win), hop)
    ], dtype=np.float32)

    if len(env) < 9:
        return n // 4, n // 2, (3 * n) // 4

    k = np.hanning(5)
    k /= np.sum(k)
    env = np.convolve(env, k, mode='same')

    m = len(env)
    left_half = env[:max(2, int(m * 0.45))]
    right_start = min(m - 2, int(m * 0.55))
    right_half = env[right_start:]

    p1 = int(np.argmax(left_half))
    p2 = right_start + int(np.argmax(right_half))
    if p2 <= p1 + 2:
        p1, p2 = m // 4, (3 * m) // 4

    c_mid_f = p1 + int(np.argmin(env[p1:p2]))
    v1_mid = min(n - 1, p1 * hop + win // 2)
    c_mid = min(n - 1, c_mid_f * hop + win // 2)
    v2_mid = min(n - 1, p2 * hop + win // 2)
    if not (v1_mid < c_mid < v2_mid):
        return n // 4, n // 2, (3 * n) // 4
    return v1_mid, c_mid, v2_mid


def compile_from_wavs(wav_dir: str, out_dir: str, reclist_path: str, fill_mirrors: bool = True,
                      bank_format: str = 'snf3'):
    fmt = _normalize_bank_format(bank_format)
    target_sr = HQ_SAMPLE_RATE if fmt == 'hq' else SAMPLE_RATE
    diphones: Dict[Tuple[int, int], np.ndarray] = {}
    loaded = 0

    with open(reclist_path, 'r', encoding='utf-8') as f:
        rows = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith('#')]

    min_clip = int(target_sr * 0.054)
    min_piece = int(target_sr * 0.011)
    min_edge = int(target_sr * 0.016)
    pad_a = int(target_sr * 0.018)
    pad_b = int(target_sr * 0.024)

    for row in rows:
        parts = row.split('\t')
        if len(parts) < 3:
            continue
        slug, _prompt, spec = parts[0], parts[1], parts[2]
        wav_path = os.path.join(wav_dir, f"{slug}.wav")
        if not os.path.exists(wav_path):
            continue

        audio, sr = _load_wav_mono_float(wav_path)
        audio = _trim_silence(_resample_to_sr(audio, sr, target_sr), target_sr)
        if len(audio) < min_clip:
            continue
        loaded += 1

        ids = [int(x) for x in spec.split(',')]
        if len(ids) == 3:
            v1, c_id, v2 = ids
            v1_mid, c_mid, v2_mid = _find_vcv_boundaries(audio, target_sr)
            vc = audio[v1_mid:c_mid]
            cv = audio[c_mid:v2_mid]
            _v = audio[:v1_mid]
            v_ = audio[v2_mid:]
            if len(vc) > min_piece:
                diphones.setdefault((v1, c_id), vc)
            if len(cv) > min_piece:
                diphones.setdefault((c_id, v2), cv)
            if len(_v) > min_piece:
                diphones.setdefault((40, v1), _v)
            if len(v_) > min_piece:
                diphones.setdefault((v2, 40), v_)
            if len(cv) > min_edge:
                diphones.setdefault((40, c_id), audio[max(0, c_mid - pad_a):min(len(audio), c_mid + pad_b)])
            if len(vc) > min_edge:
                diphones.setdefault((c_id, 40), audio[max(0, c_mid - pad_b):min(len(audio), c_mid + pad_a)])
        elif len(ids) == 2:
            p1, p2 = ids
            diphones[(p1, p2)] = audio

    if loaded == 0:
        raise RuntimeError(f"No matching WAV files found in {wav_dir} for reclist {reclist_path}")

    mirrored = _mirror_unstressed_vowels(diphones) if fill_mirrors else 0
    _write_rozm_bank(out_dir, diphones, {
        'source': 'custom_wavs',
        'wav_dir': wav_dir,
        'clips_loaded': loaded,
        'mirrored_unstressed': mirrored,
    }, bank_format=fmt, target_sr=target_sr)


# --------------------------------------------------------------------------
# 3. Universal UTAU -> Rozmovlyalka Compiler (VCV / CV / Multipitch / Romaji)
# --------------------------------------------------------------------------
# Alias syllable -> (consonant_id_or_None, vowel_id_or_None, quality_bonus)
# quality_bonus: higher wins for same (c_id, v_id) (e.g. Katakana ヴ beats わ for в)
_SYLLABLE_TO_ROZM: Dict[str, Tuple[Optional[int], Optional[int], int]] = {
    # Pure Japanese Hiragana vowels
    'あ': (None, 0, 2), 'い': (None, 3, 2), 'う': (None, 5, 2), 'え': (None, 1, 2), 'お': (None, 4, 2),
    # K / G
    'か': (24, 0, 2), 'き': (24, 3, 2), 'く': (24, 5, 2), 'け': (24, 1, 2), 'こ': (24, 4, 2),
    'きゃ': (24, 0, 1), 'きゅ': (24, 5, 1), 'きょ': (24, 4, 1), 'きぇ': (24, 1, 1),
    'が': (17, 0, 2), 'ぎ': (17, 3, 2), 'ぐ': (17, 5, 2), 'げ': (17, 1, 2), 'ご': (17, 4, 2),
    'ぎゃ': (17, 0, 1), 'ぎゅ': (17, 5, 1), 'ぎょ': (17, 4, 1), 'ぎぇ': (17, 1, 1),
    # S / SH / Z / ZH
    'さ': (31, 0, 2), 'す': (31, 5, 2), 'せ': (31, 1, 2), 'そ': (31, 4, 2),
    'すぃ': (11, 3, 3),  # Real palatalized [sʲi]
    'し': (38, 3, 2), 'しゃ': (38, 0, 2), 'しゅ': (38, 5, 2), 'しぇ': (38, 1, 2), 'しょ': (38, 4, 2),
    'ざ': (21, 0, 2), 'ず': (21, 5, 2), 'ぜ': (21, 1, 2), 'ぞ': (21, 4, 2),
    'ずぃ': (7, 3, 3),   # Real palatalized [zʲi]
    'じ': (20, 3, 2), 'じゃ': (20, 0, 2), 'じゅ': (20, 5, 2), 'じぇ': (20, 1, 2), 'じょ': (20, 4, 2),
    'ぢ': (20, 3, 1), 'づ': (21, 5, 1),
    # T / TS / CH / D
    'た': (32, 0, 2), 'て': (32, 1, 2), 'と': (32, 4, 2), 'とぅ': (32, 5, 2),
    'てぃ': (12, 3, 3), 'てゅ': (12, 5, 2), 'てゃ': (12, 0, 2), 'てょ': (12, 4, 2),
    'つ': (36, 5, 2), 'つぁ': (36, 0, 2), 'つぇ': (36, 1, 2), 'つぉ': (36, 4, 2),
    'つぃ': (13, 3, 3),
    'ち': (37, 3, 2), 'ちゃ': (37, 0, 2), 'ちゅ': (37, 5, 2), 'ちぇ': (37, 1, 2), 'ちょ': (37, 4, 2),
    'だ': (18, 0, 2), 'で': (18, 1, 2), 'ど': (18, 4, 2), 'どぅ': (18, 5, 2),
    'でぃ': (6, 3, 3),  'でゅ': (6, 5, 2),  'でゃ': (6, 0, 2),  'でょ': (6, 4, 2),
    # N / N'
    'な': (27, 0, 2), 'ぬ': (27, 5, 2), 'ね': (27, 1, 2), 'の': (27, 4, 2),
    'に': (9, 3, 3),  'にゃ': (9, 0, 3), 'にゅ': (9, 5, 3), 'にぇ': (9, 1, 3), 'にょ': (9, 4, 3),
    'ん': (27, None, 2),  # Syllabic nasal coda
    # H / F / B / P / M
    'は': (35, 0, 2), 'ひ': (35, 3, 2), 'へ': (35, 1, 2), 'ほ': (35, 4, 2),
    'ひゃ': (35, 0, 1), 'ひゅ': (35, 5, 2), 'ひょ': (35, 4, 1),
    'ふ': (34, 5, 2), 'ふぁ': (34, 0, 2), 'ふぃ': (34, 3, 2), 'ふぇ': (34, 1, 2), 'ふぉ': (34, 4, 2),
    'ば': (15, 0, 2), 'び': (15, 3, 2), 'ぶ': (15, 5, 2), 'べ': (15, 1, 2), 'ぼ': (15, 4, 2),
    'びゃ': (15, 0, 1), 'びゅ': (15, 5, 1), 'びょ': (15, 4, 1),
    'ぱ': (29, 0, 2), 'ぴ': (29, 3, 2), 'ぷ': (29, 5, 2), 'ぺ': (29, 1, 2), 'ぽ': (29, 4, 2),
    'ぴゃ': (29, 0, 1), 'ぴゅ': (29, 5, 1), 'ぴょ': (29, 4, 1),
    'ま': (26, 0, 2), 'み': (26, 3, 2), 'む': (26, 5, 2), 'め': (26, 1, 2), 'も': (26, 4, 2),
    'みゃ': (26, 0, 1), 'みゅ': (26, 5, 1), 'みょ': (26, 4, 1),
    # Y / R / R'
    'や': (23, 0, 2), 'ゆ': (23, 5, 2), 'いぇ': (23, 1, 2), 'よ': (23, 4, 2),
    'ら': (30, 0, 2), 'る': (30, 5, 2), 'れ': (30, 1, 2), 'ろ': (30, 4, 2),
    'り': (10, 3, 3), 'りゃ': (10, 0, 3), 'りゅ': (10, 5, 3), 'りぇ': (10, 1, 3), 'りょ': (10, 4, 3),
    # V / W (Katakana ヴ gets highest priority for authentic voiced [v]!)
    'ヴぁ': (16, 0, 4), 'ヴぃ': (16, 3, 4), 'ヴ': (16, 5, 4), 'ヴぇ': (16, 1, 4), 'ヴぉ': (16, 4, 4),
    'ゔぁ': (16, 0, 4), 'ゔぃ': (16, 3, 4), 'ゔ': (16, 5, 4), 'ゔぇ': (16, 1, 4), 'ゔぉ': (16, 4, 4),
    'わ': (16, 0, 1), 'うぃ': (16, 3, 1), 'うぇ': (16, 1, 1), 'うぉ': (16, 4, 1), 'を': (16, 4, 1),
}

# Add full Romaji CV & V coverage (supports Romaji CV/VCV/multilingual banks, including native L/V/Y)
_ROMAJI_V = {'a': 0, 'e': 1, 'y': 2, 'i': 3, 'o': 4, 'u': 5}
_ROMAJI_C = {
    '': None, 'k': 24, 'g': 17, 's': 31, 'sh': 38, 'z': 21, 'zh': 20, 'j': 20,
    't': 32, 'ts': 36, 'ch': 37, 'd': 18, 'n': 27, 'h': 35, 'x': 35, 'f': 34,
    'b': 15, 'p': 29, 'm': 26, 'r': 30, 'l': 25, 'w': 16, 'v': 16,
    'ny': 9, 'ry': 10, 'ly': 8, 'ty': 12, 'dy': 6, 'sy': 11, 'zy': 7,
}
for _rc, _cid in _ROMAJI_C.items():
    for _rv, _vid in _ROMAJI_V.items():
        if _rc == '' and _rv == 'y':
            continue  # bare 'y' is ambiguous
        _rom = _rc + _rv
        _q = 3 if _rc in ('v', 'l', 'ly', 'zh', 'ny', 'ry', 'sy', 'zy', 'ty', 'dy') else 1
        _SYLLABLE_TO_ROZM.setdefault(_rom, (_cid, _vid, _q))
for _rv, _vid in (('a', 0), ('e', 1), ('i', 3), ('o', 4), ('u', 5)):
    _SYLLABLE_TO_ROZM.setdefault('y' + _rv, (23, _vid, 2))
_SYLLABLE_TO_ROZM.setdefault('n', (27, None, 1))

_PREV_TO_PHONEME = {'a': 0, 'i': 3, 'u': 5, 'e': 1, 'o': 4, 'y': 2,
                   'あ': 0, 'い': 3, 'う': 5, 'え': 1, 'お': 4}
_VC_CONSONANTS = {k: v for k, v in _ROMAJI_C.items() if k}
_VC_CONSONANTS.update({'y': 23, "d'": 6, "z'": 7, "l'": 8, "n'": 9,
                       "r'": 10, "s'": 11, "t'": 12, "ts'": 13})
_ROMAJI_ALTERNATES = {'hu': 'ふ',
                      'kya': 'きゃ', 'kyu': 'きゅ', 'kyo': 'きょ', 'gya': 'ぎゃ',
                      'gyu': 'ぎゅ', 'gyo': 'ぎょ', 'bya': 'びゃ', 'byu': 'びゅ',
                      'byo': 'びょ', 'pya': 'ぴゃ', 'pyu': 'ぴゅ', 'pyo': 'ぴょ'}


def _normalize_utau_alias(alias: str) -> str:
    alias = unicodedata.normalize('NFKC', alias).lower().replace('’', "'")
    # Most katakana share the same pronunciation as hiragana; ヴ maps to ゔ.
    return ' '.join(''.join(chr(ord(ch) - 0x60) if 'ァ' <= ch <= 'ヶ' else ch
                            for ch in alias).split())


def _parse_utau_alias(alias: str):
    """Returns (kind, previous phone, consonant, vowel, source bonus), or None."""
    if not alias or any(ch in alias for ch in _BAD_ALIAS_CHARS):
        return None
    alias = _normalize_utau_alias(alias)
    prefix, space, syl = alias.partition(' ')
    if not space:
        prefix, syl = '', alias
    prev_id = _PREV_TO_PHONEME.get(prefix)
    if space and prefix != '-' and prev_id not in VOWEL_ALL:
        return None
    if prev_id is not None and syl in ('r', '-'):
        return 'release', prev_id, None, None, 0
    spec = _SYLLABLE_TO_ROZM.get(syl)
    if spec is None and syl in _ROMAJI_ALTERNATES:
        spec = _SYLLABLE_TO_ROZM[_ROMAJI_ALTERNATES[syl]]
    if spec is not None:
        return ('vcv' if prev_id is not None else 'initial' if prefix == '-' else 'cv',
                prev_id, *spec)
    if prev_id is not None and syl in _VC_CONSONANTS:
        return 'vc', prev_id, _VC_CONSONANTS[syl], None, 0
    return None
_BAD_FOLDER_KEYWORDS = ('おまけ', 'エクストラ', 'bonus', 'extra', 'breath', '弱', '息')
_BAD_ALIAS_CHARS = ('強', '弱', '息', '↓', '↑', '・', '★', '☆', '?', '!', '*')


def _strip_pitch_suffix(alias: str) -> Tuple[str, str]:
    # Case-sensitive note letter A-G so lowercase Romaji numbered takes like 'ka2'/'la4' are NOT stripped
    m = re.match(r'^(.+?)[_\-\s]*([A-G][#b]?[1-7])$', alias.strip())
    if m:
        return m.group(1).strip(), m.group(2)
    return alias.strip(), ''


def _trim_leading_silence_local(x: np.ndarray, sr: int, max_trim_ms: float = 250.0, thresh: float = 0.015) -> int:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak < 1e-4:
        return 0
    lim = min(len(x) - 1, int(sr * max_trim_ms * 0.001))
    eff = max(0.003, peak * thresh)
    idx = np.where(np.abs(x[:lim]) >= eff)[0]
    if len(idx) == 0:
        return 0
    return max(0, int(idx[0]) - int(sr * 0.008))


def _extract_adaptive_vc(seg: np.ndarray, pre_s: int, sr: int, c_id: int) -> Optional[np.ndarray]:
    """
    Midpoint-accurate VCV VC extraction: captures ~65 ms of the preceding vowel
    transitioning into the FIRST half of consonant C, stopping strictly BEFORE
    C's burst/release so (V->C) + (C->V) never double the consonant.
    """
    if pre_s < int(sr * 0.08):
        return None
    region = seg[:pre_s]
    win = max(64, int(sr * 0.016))
    hop = max(24, int(sr * 0.008))
    if len(region) < win + hop:
        return None
    env = np.array([
        float(np.sqrt(np.mean(region[i:i + win] ** 2)))
        for i in range(0, len(region) - win + 1, hop)
    ], dtype=np.float32)
    peak = float(np.max(env)) if len(env) else 0.0
    if peak < 0.006:
        return None

    if c_id in SONORANT_IDS:
        # Stop before consonant midpoint (CV starts at pre_s - 36ms)
        vc_e = max(int(sr * 0.065), pre_s - int(sr * 0.034))
        vc_s = max(0, vc_e - int(sr * 0.088))
        cand = seg[vc_s:vc_e]
        return cand if (len(cand) >= 180 and float(np.sqrt(np.mean(cand ** 2))) >= peak * 0.25) else None

    # Find last frame where preceding vowel energy is >= 35% of pre-region peak
    active = np.where(env >= peak * 0.35)[0]
    if len(active) == 0:
        return None
    v_end_s = int(active[-1]) * hop + win // 2
    vc_s = max(0, v_end_s - int(sr * 0.065))

    if c_id in FRICATIVE_IDS:
        # Stop inside first half of frication (CV starts at pre_s - 48ms)
        max_e = max(vc_s + int(sr * 0.075), pre_s - int(sr * 0.042))
        vc_e = min(max_e, v_end_s + int(sr * 0.045))
    else:
        # Stops/affricates: stop inside silent/voiced closure strictly before burst!
        max_e = max(vc_s + int(sr * 0.075), pre_s - int(sr * 0.055))
        vc_e = min(max_e, v_end_s + int(sr * 0.040))

    vc_e = min(pre_s, vc_e)
    if vc_e - vc_s < int(sr * 0.065):
        vc_s = max(0, vc_e - int(sr * 0.090))
    cand = seg[vc_s:vc_e]
    if len(cand) < 180 or float(np.sqrt(np.mean(cand ** 2))) < peak * 0.22:
        return None
    # Gentle decay into closure on stops so no accidental burst leaks at end
    if c_id in STOP_AFFRICATE_IDS:
        cand = cand.copy()
        fd = min(int(sr * 0.018), len(cand) // 3)
        if fd > 2:
            cand[-fd:] *= np.linspace(1.0, 0.05, fd, dtype=np.float32)
    return cand


def _extract_pure_consonant(seg: np.ndarray, pre_s: int, sr: int, c_id: int, for_release: bool = False) -> Optional[np.ndarray]:
    """
    Extracts consonant audio strictly BEFORE the following vowel onset (pre_s)
    so _->C and C->_ never leak a ghost vowel ('привет-а', 'друг-а').
    """
    if pre_s < int(sr * 0.025):
        return None
    if c_id in FRICATIVE_IDS:
        # Pure frication strictly before vowel onset
        end_margin_ms = 24.0 if for_release else 32.0
        span_ms = 60.0 if for_release else 52.0
        c_e = max(0, pre_s - int(sr * end_margin_ms * 0.001))
        c_s = max(0, c_e - int(sr * span_ms * 0.001))
    elif c_id in NASAL_IDS:
        end_margin_ms = 18.0 if for_release else 22.0
        span_ms = 55.0 if for_release else 46.0
        c_e = max(0, pre_s - int(sr * end_margin_ms * 0.001))
        c_s = max(0, c_e - int(sr * span_ms * 0.001))
    elif c_id in TAP_GLIDE_IDS:
        # Tap/glide release without vowel tail
        c_e = max(0, pre_s - int(sr * 0.014))
        c_s = max(0, c_e - int(sr * 0.048))
    else:
        # Stop/affricate burst release (for C->_ word-final/cluster release only)
        c_e = max(0, pre_s + int(sr * (0.004 if for_release else -0.004)))
        c_s = max(0, c_e - int(sr * 0.048))

    if c_e - c_s < int(sr * 0.024):
        return None
    piece = seg[c_s:c_e].copy()
    if for_release:
        # Smooth natural release decay (shorter on stops so burst stays crisp)
        fade_ms = 0.010 if c_id in STOP_AFFRICATE_IDS else 0.018
        fd = min(int(sr * fade_ms), len(piece) // 2)
        if fd > 2:
            piece[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
    return piece


def _slice_oto_audio(entry, wav_cache: Dict[str, Tuple[np.ndarray, int]], is_vcv: bool = False,
                     target_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, float, float, int]:
    """Extracts target_sr slice from an OtoEntry + returns (audio, pre_ms, cons_ms, sr)."""
    path = entry.wav_path
    if path not in wav_cache:
        try:
            wav_cache[path] = _load_wav_mono_float(path)
        except (OSError, RuntimeError, ValueError, EOFError, wave.Error):
            # Some oto.ini files reference missing or unreadable recordings.
            wav_cache[path] = (np.empty(0, dtype=np.float32), 0)
    raw, sr = wav_cache[path]
    if not sr or not np.isfinite((entry.offset, entry.cutoff, entry.preutterance, entry.consonant)).all():
        return np.empty(0, dtype=np.float32), 0.0, 0.0, target_sr

    duration_ms = len(raw) * 1000 / sr
    off_s = int(round(max(0.0, min(entry.offset, duration_ms)) * 0.001 * sr))
    cut_s = int(round(min(abs(entry.cutoff), duration_ms) * 0.001 * sr))
    if entry.cutoff < 0:
        end_s = min(len(raw), off_s + max(1, cut_s))
    elif entry.cutoff > 0:
        end_s = max(off_s + 1, len(raw) - cut_s)
    else:
        end_s = len(raw)

    seg = raw[off_s:end_s]
    if len(seg) < 100 or not np.isfinite(seg).all():
        return np.empty(0, dtype=np.float32), 0.0, 0.0, target_sr

    seg_t = _resample_to_sr(seg, sr, target_sr)
    pre_ms = max(0.0, float(entry.preutterance))
    cons_ms = max(0.0, float(entry.consonant))

    # Only strip leading dead silence on initial/bare CV entries (NOT VCV where preceding vowel sits at 0..pre)
    if not is_vcv and pre_ms > 70.0:
        skip = _trim_leading_silence_local(seg_t, target_sr, max_trim_ms=min(240.0, pre_ms * 0.85))
        if skip > 0:
            skip_ms = skip * 1000.0 / float(target_sr)
            seg_t = seg_t[skip:]
            pre_ms = max(0.0, pre_ms - skip_ms)
            cons_ms = max(0.0, cons_ms - skip_ms)

    return seg_t, pre_ms, cons_ms, target_sr


def _is_entry_clean(ent) -> bool:
    folder_l = (ent.source_folder or '').lower()
    if any(k in folder_l for k in _BAD_FOLDER_KEYWORDS):
        return False
    raw = ent.raw_alias or ''
    if any(ch in raw for ch in _BAD_ALIAS_CHARS):
        return False
    return True


def _load_oto_parser_module():
    """Loads utau_tts/oto_parser.py without poisoning sys.path[0] (prevents prosody.py name collision!)."""
    import importlib.util
    utau_tools = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'utau_tts'))
    parser_path = os.path.join(utau_tools, 'oto_parser.py')
    if not os.path.isfile(parser_path):
        raise ValueError(f"UTAU parser not found: {parser_path}")
    mod = sys.modules.get('_utau_oto_parser')
    if mod is None:
        spec = importlib.util.spec_from_file_location('_utau_oto_parser', parser_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"UTAU parser could not be loaded: {parser_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules['_utau_oto_parser'] = mod
        spec.loader.exec_module(mod)
    return mod


def _pick_multipitch_target(bank, pitch_hint: str) -> Tuple[str, Optional[float]]:
    """Determines target pitch layer (name/folder and Hz) for genuine multipitch banks."""
    note_to_hz = _load_oto_parser_module().note_to_hz
    if pitch_hint:
        return pitch_hint.strip(), note_to_hz(pitch_hint.strip())

    if not bank.capabilities.get('has_multipitch'):
        return '', None

    pitch_hz_map: Dict[str, List[float]] = {}
    for ents in bank.entries_by_alias.values():
        for e in ents:
            if not _is_entry_clean(e):
                continue
            if e.pitch_hz is not None:
                _, suf = _strip_pitch_suffix(e.raw_alias)
                lbl = suf or e.source_folder or f"{int(round(e.pitch_hz))}Hz"
                pitch_hz_map.setdefault(lbl, []).append(float(e.pitch_hz))
    # Require >= 30 clean pitch-tagged aliases per layer so breath notes like 'b1/b2/b3' don't trigger fake multipitch
    valid = [(lbl, float(np.median(hzs))) for lbl, hzs in pitch_hz_map.items() if len(hzs) >= 30]
    if len(valid) < 2:
        return '', None
    ordered = sorted(valid, key=lambda kv: kv[1])
    mid_lbl, mid_hz = ordered[len(ordered) // 2]
    return mid_lbl, mid_hz


def inspect_utau_bank(utau_dir: str) -> dict:
    """Fast metadata inspection for GUI (name, type, alias count, available multipitch layers)."""
    if not os.path.isdir(utau_dir):
        raise ValueError(f"UTAU source folder not found: {utau_dir}")
    UtauVoicebank = _load_oto_parser_module().UtauVoicebank
    bank = UtauVoicebank(utau_dir)
    if not bank.entries_by_alias:
        raise ValueError(f"No usable oto.ini aliases found in {utau_dir}")

    pitch_hz_map: Dict[str, List[float]] = {}
    for ents in bank.entries_by_alias.values():
        for e in ents:
            if not _is_entry_clean(e):
                continue
            if e.pitch_hz is not None:
                _, suf = _strip_pitch_suffix(e.raw_alias)
                lbl = suf or e.source_folder or f"{int(round(e.pitch_hz))}Hz"
                pitch_hz_map.setdefault(lbl, []).append(float(e.pitch_hz))
    valid_layers = sorted(
        [(lbl, float(np.median(hzs))) for lbl, hzs in pitch_hz_map.items() if len(hzs) >= 30],
        key=lambda kv: kv[1],
    )
    layers = [lbl for lbl, _ in valid_layers] if len(valid_layers) >= 2 else []
    default_layer = layers[len(layers) // 2] if layers else ''
    caps = bank.capabilities
    kind_parts = []
    if caps.get('has_vcv'):
        kind_parts.append('VCV')
    if caps.get('has_cvvc'):
        kind_parts.append('CVVC')
    if caps.get('has_cv'):
        kind_parts.append('CV')
    return {
        'name': bank.character_info.get('name') or os.path.basename(os.path.normpath(utau_dir)),
        'total_aliases': int(caps.get('total_aliases', len(bank.entries))),
        'kind': '+'.join(kind_parts) or 'UTAU',
        'layers': layers,
        'default_layer': default_layer,
    }


def _select_best_entry(ent_list, target_lbl: str, target_hz: Optional[float]):
    """Picks the single best clean OtoEntry for a base alias, consistent with multipitch/VCV layer."""
    best = None
    best_score = -10**9
    t_low = target_lbl.lower()

    for e in ent_list:
        if not _is_entry_clean(e):
            continue
        score = 0
        _, suf = _strip_pitch_suffix(e.raw_alias)
        f_low = (e.source_folder or '').lower()
        if target_lbl:
            if suf.lower() == t_low or f_low == t_low:
                score += 100
            elif target_hz is not None and e.pitch_hz is not None:
                dist = abs(np.log2(max(1.0, e.pitch_hz) / max(1.0, target_hz)))
                score += int(round(60 - dist * 100))
            elif suf == '' and e.pitch_hz is None:
                score += 10
        else:
            if suf == '' and e.pitch_hz is None:
                score += 20
        # Prefer unified VCV recording folder over legacy CV folder when both coexist (e.g. Kasane Teto)
        if '連続音' in f_low or 'vcv' in f_low:
            score += 15
        if not e.is_special:
            score += 5
        if re.search(r'(?<=[ぁ-んァ-ヶゔ])[2-9]$', e.base_alias or ''):
            score -= 2  # prefer primary within the same layer
        if score > best_score:
            best_score = score
            best = e
    return best


def _utau_export_path(utau_dir: str, out_dir: str, overwrite: bool = False) -> str:
    if not os.path.isdir(utau_dir):
        raise ValueError(f"UTAU source folder not found: {utau_dir}")
    source = os.path.normcase(os.path.realpath(utau_dir))
    dest = os.path.abspath(out_dir)
    resolved = os.path.normcase(os.path.realpath(dest))
    try:
        inside_source = os.path.commonpath((source, resolved)) == source
    except ValueError:  # Source and destination can be on different Windows drives.
        inside_source = False
    if inside_source:
        raise ValueError("Choose an output folder outside the UTAU source bank")
    if os.path.lexists(dest) and not overwrite:
        raise ValueError(f"Output already exists; choose a new folder: {dest}")
    return dest


def _direct_vc_slice(seg: np.ndarray, pre_s: int, sr: int, c_id: int) -> np.ndarray:
    if pre_s == 0:
        # Some CVVC reclists mark the complete transition without a preutterance.
        return seg[:int(sr * 0.125)]
    end_margin = 0.005 if c_id in STOP_AFFRICATE_IDS else 0.038
    return seg[max(0, pre_s - int(sr * 0.075)):pre_s + int(sr * end_margin)]


def _has_usable_audio(piece: np.ndarray, minimum: int) -> bool:
    return (len(piece) >= minimum and np.isfinite(piece).all()
            and float(np.max(np.abs(piece))) >= 2.0 / 32768)


def compile_from_utau(utau_dir: str, out_dir: str, pitch_hint: str = '', fill_mirrors: bool = True, *,
                      progress=None, overwrite: bool = False, bank_format: str = 'snf3') -> dict:
    fmt = _normalize_bank_format(bank_format)
    target_sr = HQ_SAMPLE_RATE if fmt == 'hq' else SAMPLE_RATE
    sr_scale = target_sr / float(SAMPLE_RATE)
    out_dir = _utau_export_path(utau_dir, out_dir, overwrite=overwrite)
    if progress:
        progress('read')
    UtauVoicebank = _load_oto_parser_module().UtauVoicebank

    bank = UtauVoicebank(utau_dir)
    if not bank.entries_by_alias:
        raise ValueError(f"No usable oto.ini aliases found in {utau_dir}")
    bank_name = bank.character_info.get('name') or os.path.basename(os.path.normpath(utau_dir))
    caps = bank.capabilities
    target_lbl, target_hz = _pick_multipitch_target(bank, pitch_hint)
    print(
        f"Loaded UTAU bank: {bank_name} ({caps.get('total_aliases', len(bank.entries))} aliases, "
        f"vcv={caps.get('has_vcv')}, multipitch={caps.get('has_multipitch')}, layer={target_lbl or 'single'}, format={fmt})"
    )

    if progress:
        progress('slice')
    wav_cache: Dict[str, Tuple[np.ndarray, int]] = {}
    diphones: Dict[Tuple[int, int], np.ndarray] = {}
    diphone_scores: Dict[Tuple[int, int], int] = {}
    direct_vc_pairs = set()
    unsupported_examples = []
    used_aliases = unsupported_aliases = unusable_aliases = rejected_takes = fallback_aliases = 0
    # Store clean consonant onset clips for synthesizing sparse/CV-only missing transitions
    cons_onsets: Dict[int, Tuple[int, np.ndarray]] = {}
    vowel_cores: Dict[int, Tuple[int, np.ndarray]] = {}

    min_put = int(round(110 * sr_scale))
    min_onset = int(round(140 * sr_scale))
    min_vcore = int(round(220 * sr_scale))
    min_rel_seg = int(round(350 * sr_scale))
    min_other_seg = int(round(220 * sr_scale))
    min_rel_span = int(round(300 * sr_scale))
    min_v_test = int(round(132 * sr_scale))

    def _put(pair: Tuple[int, int], audio: np.ndarray, priority: int):
        if priority > diphone_scores.get(pair, -1) and _has_usable_audio(audio, min_put):
            diphones[pair] = _fade_edges(audio, target_sr, ms=3.5)
            diphone_scores[pair] = priority

    def _save_onset(c_id: int, audio: np.ndarray, priority: int):
        if not _has_usable_audio(audio, min_onset):
            return
        prev = cons_onsets.get(c_id)
        if prev is None or priority > prev[0]:
            cons_onsets[c_id] = (priority, audio.copy())

    def _save_vowel(v_id: int, audio: np.ndarray, priority: int):
        if not _has_usable_audio(audio, min_vcore):
            return
        prev = vowel_cores.get(v_id)
        if prev is None or priority > prev[0]:
            vowel_cores[v_id] = (priority, audio.copy())

    # Treat numbered kana takes as alternatives, not independent aliases.
    grouped = {}
    for alias, entries in bank.entries_by_alias.items():
        key = re.sub(r'(?<=[ぁ-んァ-ヶゔ])[2-9]$', '', alias)
        grouped.setdefault(key, []).extend(entries)
    for base_alias, ent_list in grouped.items():
        parsed = _parse_utau_alias(base_alias)
        if parsed is None:
            unsupported_aliases += 1
            if len(unsupported_examples) < 10:
                unsupported_examples.append(base_alias)
            continue
        kind, prev_id, c_id, v_id, q_bonus = parsed
        is_vcv = kind == 'vcv'

        # Keep pitch ranking, but check the actual window, not just WAV length.
        candidates = ent_list
        attempts = 0
        while True:
            ent = _select_best_entry(candidates, target_lbl, target_hz)
            if ent is None:
                break
            attempts += 1
            seg, pre_ms, _, sr = _slice_oto_audio(ent, wav_cache, is_vcv=prev_id is not None, target_sr=target_sr)
            if pre_ms <= len(seg) * 1000 / sr and len(seg) >= (min_rel_seg if kind == 'release' else min_other_seg):
                pre_s = int(round(pre_ms * (sr / 1000)))
                if kind == 'release':
                    s0 = max(0, pre_s - int(sr * 0.105))
                    s1 = max(s0 + min_rel_span, pre_s + int(sr * 0.015))
                    test_piece = seg[s0:s1]
                elif kind == 'vc':
                    test_piece = _direct_vc_slice(seg, pre_s, sr, c_id)
                elif v_id is not None:
                    test_piece = seg[pre_s:pre_s + int(sr * 0.068)]
                else:
                    test_piece = seg[max(0, pre_s - int(sr * 0.068)):pre_s + int(sr * 0.055)]
                if _has_usable_audio(test_piece, min_v_test if v_id is not None else min_put):
                    break
            rejected_takes += 1
            candidates = [e for e in candidates if e is not ent]
        if ent is None:
            unusable_aliases += 1
            continue
        used_aliases += 1
        fallback_aliases += attempts > 1

        if kind == 'release':
            _put((prev_id, 40), test_piece, 10)
            continue
        if kind == 'vc':
            _put((prev_id, c_id), test_piece, 15)
            direct_vc_pairs.add((prev_id, c_id))
            continue
        # Midpoint-accurate CV onset window (no overlap with VC or _->C!)
        if c_id in FRICATIVE_IDS:
            c_pre_ms = 50.0  # Second half of frication (first half is in _->C / V->C)
        elif c_id in NASAL_IDS:
            c_pre_ms = 36.0  # Second half of nasal murmur
        elif c_id in TAP_GLIDE_IDS:
            c_pre_ms = 42.0  # Full single tap/glide (since _->C is omitted)
        else:
            c_pre_ms = 46.0  # Full stop/affricate burst (since _->C is omitted)

        v_end = min(len(seg), pre_s + int(sr * 0.068))

        # Syllabic nasal ('ん', 'a ん', 'n')
        if c_id is not None and v_id is None:
            if not is_vcv:
                n_s = max(0, pre_s - int(sr * 0.010))
                n_e = min(len(seg), n_s + int(sr * 0.065))
                _put((40, c_id), seg[n_s:n_e], 3 + q_bonus)
                _put((c_id, 40), seg[n_s:n_e], 6 + q_bonus)
                _save_onset(c_id, seg[n_s:n_e], 3)
            else:
                if prev_id in VOWEL_ALL:
                    vc_s = max(0, pre_s - int(sr * 0.068))
                    vc_e = min(len(seg), pre_s + int(sr * 0.042))
                    _put((prev_id, c_id), seg[vc_s:vc_e], 5 + q_bonus)
            continue

        if not is_vcv:
            prio_base = 6 if kind == 'initial' else 4
            if c_id is None and v_id is not None:
                # Pure vowel (_ -> V and V -> _)
                v0 = max(0, pre_s - int(sr * 0.012)) if pre_s > int(sr * 0.03) else 0
                v_core = seg[v0:min(len(seg), v0 + int(sr * 0.105))]
                _put((40, v_id), v_core, prio_base + q_bonus)
                _save_vowel(v_id, seg[min(len(seg) - 220, v0 + int(sr * 0.015)):min(len(seg), v0 + int(sr * 0.125))], prio_base)
                tail_s = min(max(0, len(seg) - 220), max(0, pre_s + int(sr * 0.015)))
                v_tail = seg[tail_s:min(len(seg), tail_s + int(sr * 0.095))]
                _put((v_id, 40), v_tail, prio_base + q_bonus)
            elif c_id is not None and v_id is not None:
                # Initial/bare CV -> (C -> V)
                cv_start = max(0, pre_s - int(sr * c_pre_ms * 0.001)) if pre_s > int(sr * (c_pre_ms + 8.0) * 0.001) else 0
                cv_slice = seg[cv_start:v_end]
                _put((c_id, v_id), cv_slice, prio_base + q_bonus * 2)

                if pre_s + int(sr * 0.095) <= len(seg):
                    _put((v_id, 40), seg[pre_s:min(len(seg), pre_s + int(sr * 0.095))], 1)
                    _save_vowel(v_id, seg[pre_s:min(len(seg), pre_s + int(sr * 0.105))], 2)

                # Pure consonant attack (_->C, omitted for stops/affricates/taps to prevent doubling!)
                pure_atk = _extract_pure_consonant(seg, pre_s, sr, c_id, for_release=False)
                if pure_atk is not None:
                    if c_id not in OMIT_INITIAL_ATTACK_IDS:
                        _put((40, c_id), pure_atk, prio_base + q_bonus * 2)
                    _save_onset(c_id, pure_atk, prio_base + q_bonus * 2)

                pure_rel = _extract_pure_consonant(seg, pre_s, sr, c_id, for_release=True)
                if pure_rel is not None:
                    _put((c_id, 40), pure_rel, 2 + q_bonus)
        else:
            if v_id is not None:
                # VCV-only banks may have no standalone vowels. Keep the clean post-onset tail.
                _save_vowel(v_id, seg[pre_s:pre_s + int(sr * 0.105)], 0)
            if c_id is None and v_id is not None:
                if prev_id in VOWEL_ALL:
                    vv_s = max(0, pre_s - int(sr * 0.065))
                    vv_e = min(len(seg), pre_s + int(sr * 0.065))
                    _put((prev_id, v_id), seg[vv_s:vv_e], 6 + q_bonus)
            elif c_id is not None and v_id is not None and prev_id in VOWEL_ALL:
                # True VCV with midpoint-accurate VC (zero overlap with CV burst/frication)
                vc_slice = _extract_adaptive_vc(seg, pre_s, sr, c_id=c_id)
                if vc_slice is not None:
                    _put((prev_id, c_id), vc_slice, 6 + q_bonus * 2)

                cv_start = max(0, pre_s - int(sr * c_pre_ms * 0.001))
                _put((c_id, v_id), seg[cv_start:v_end], 4 + q_bonus * 2)

                pure_rel = _extract_pure_consonant(seg, pre_s, sr, c_id, for_release=True)
                if pure_rel is not None:
                    _put((c_id, 40), pure_rel, 5 + q_bonus * 2)
                pure_atk = _extract_pure_consonant(seg, pre_s, sr, c_id, for_release=False)
                if pure_atk is not None:
                    _save_onset(c_id, pure_atk, 4 + q_bonus * 2)

    unreadable_wavs = sum(sr == 0 for _, sr in wav_cache.values())
    if unreadable_wavs:
        print(f"Warning: skipped {unreadable_wavs} missing or unreadable UTAU WAV file(s)", file=sys.stderr)
    if not diphones:
        raise ValueError(f"No usable UTAU diphones found in {utau_dir}; check oto.ini aliases and WAV files")

    source_diphones = len(diphones)
    if progress:
        progress('fill')
    derived_vowel_edges = 0
    for v_id, (priority, core) in vowel_cores.items():
        if priority != 0:
            continue  # Standalone/CV vowels already supply their own edges.
        for pair in ((40, v_id), (v_id, 40)):
            if pair not in diphones:
                _put(pair, core, 0)
                derived_vowel_edges += 1

    # ------------------------------------------------------------------
    # Gap-filling synthesis for CV-only banks (e.g. Ruko♂ CV) & sparse CVs
    # ------------------------------------------------------------------
    synth_cv = synth_vc = synth_vv = 0

    # 1. Fill missing stressed CV (C -> V) by splicing pure C_onset + V_core
    for c_id, (_, onset) in list(cons_onsets.items()):
        for v_id in STRESSED_VOWEL_LIST:
            if (c_id, v_id) not in diphones and v_id in vowel_cores:
                _, vcore = vowel_cores[v_id]
                v_part = vcore[:min(len(vcore), int(target_sr * 0.070))]
                diphones[(c_id, v_id)] = _fade_edges(_crossfade_join(onset, v_part, int(target_sr * 0.010)), target_sr, ms=3.5)
                synth_cv += 1

    # 2. Fill missing stressed VC (V -> C) for CV-only banks WITHOUT doubling bursts!
    for v_id in STRESSED_VOWEL_LIST:
        if v_id not in vowel_cores:
            continue
        _, vcore = vowel_cores[v_id]
        v_part = vcore[:min(len(vcore), int(target_sr * 0.058))]
        for c_id in sorted(CONSONANTS.values()):
            if (v_id, c_id) in diphones:
                continue
            if c_id in STOP_AFFRICATE_IDS:
                # For stops/affricates, VC is vowel decaying smoothly into silent closure (ZERO burst!)
                v_dec = v_part.copy()
                fd = min(int(target_sr * 0.020), len(v_dec) // 2)
                v_dec[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
                closure = np.zeros(int(target_sr * 0.026), dtype=np.float32)
                diphones[(v_id, c_id)] = _fade_edges(np.concatenate([v_dec, closure]), target_sr, ms=3.0)
                synth_vc += 1
            elif c_id in TAP_GLIDE_IDS:
                # For taps/glides, gentle vowel transition only (keep single tap inside CV!)
                v_dec = v_part.copy()
                fd = min(int(target_sr * 0.022), len(v_dec) // 2)
                v_dec[-fd:] *= np.linspace(1.0, 0.15, fd, dtype=np.float32)
                diphones[(v_id, c_id)] = _fade_edges(v_dec, target_sr, ms=3.0)
                synth_vc += 1
            elif c_id in cons_onsets:
                # For fricatives/nasals, crossfade vowel into pure consonant half (no vowel bleed!)
                _, onset = cons_onsets[c_id]
                c_part = onset[:min(len(onset), int(target_sr * 0.044))]
                diphones[(v_id, c_id)] = _fade_edges(_crossfade_join(v_part, c_part, int(target_sr * 0.014)), target_sr, ms=3.5)
                synth_vc += 1

    # 3. Guarantee C->_ (and _->C for fricatives/nasals) from cons_onsets when initial CV pre was short
    for c_id, (_, onset) in list(cons_onsets.items()):
        if c_id not in OMIT_INITIAL_ATTACK_IDS and (40, c_id) not in diphones:
            diphones[(40, c_id)] = _fade_edges(onset, target_sr, ms=3.0)
        if (c_id, 40) not in diphones:
            rel = onset.copy()
            fd = min(int(target_sr * 0.018), len(rel) // 2)
            if fd > 2:
                rel[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
            diphones[(c_id, 40)] = _fade_edges(rel, target_sr, ms=3.0)

    # 3. Fill missing stressed VV (V1 -> V2) for CV-only banks via smooth Hann blend
    for v1 in STRESSED_VOWEL_LIST:
        if v1 not in vowel_cores:
            continue
        _, vc1 = vowel_cores[v1]
        p1_seg = vc1[:min(len(vc1), int(target_sr * 0.068))]
        for v2 in STRESSED_VOWEL_LIST:
            if v1 == v2 or v2 not in vowel_cores or (v1, v2) in diphones:
                continue
            _, vc2 = vowel_cores[v2]
            p2_seg = vc2[:min(len(vc2), int(target_sr * 0.068))]
            diphones[(v1, v2)] = _fade_edges(_crossfade_join(p1_seg, p2_seg, int(target_sr * 0.030)), target_sr, ms=3.5)
            synth_vv += 1

    # 4. Fill missing Russian/Ukrainian consonants & vowels when native aliases are absent
    borrowed = 0
    if fill_mirrors:
        # Japanese banks lack separate [l] vs [r]: mirror р/р' (30/10) -> л/л' (25/8) only if absent
        for src_c, dst_c in ((30, 25), (10, 8)):
            for (p1, p2), arr in list(diphones.items()):
                np1 = dst_c if p1 == src_c else p1
                np2 = dst_c if p2 == src_c else p2
                if (np1, np2) != (p1, p2) and (np1, np2) not in diphones:
                    diphones[(np1, np2)] = arr.copy()
                    borrowed += 1

        # Soft <-> Hard mirrors for any remaining empty palatalized/hard slots
        for (p1, p2), arr in list(diphones.items()):
            if p1 in SOFT_HARD_MIRROR and (SOFT_HARD_MIRROR[p1], p2) not in diphones:
                diphones[(SOFT_HARD_MIRROR[p1], p2)] = arr.copy()
                borrowed += 1
            if p2 in SOFT_HARD_MIRROR and (p1, SOFT_HARD_MIRROR[p2]) not in diphones:
                diphones[(p1, SOFT_HARD_MIRROR[p2])] = arr.copy()
                borrowed += 1

        # Mirror 'и' (3) -> 'ы' (2) when bank lacks native Russian 'ы'
        for (p1, p2), arr in list(diphones.items()):
            np1 = 2 if p1 == 3 else p1
            np2 = 2 if p2 == 3 else p2
            if (np1, np2) != (p1, p2) and (np1, np2) not in diphones:
                diphones[(np1, np2)] = arr.copy()
                borrowed += 1

    mirrored = _mirror_unstressed_vowels(diphones) if fill_mirrors else 0
    if progress:
        progress('write')
    meta = {
        'source': 'utau_bank',
        'utau_name': bank_name,
        'utau_dir': utau_dir,
        'has_vcv': bool(caps.get('has_vcv')),
        'has_multipitch': bool(caps.get('has_multipitch')),
        'selected_pitch_layer': target_lbl,
        'source_diphones': source_diphones,
        'direct_vc_pairs': len(direct_vc_pairs),
        'derived_vowel_edges': derived_vowel_edges,
        'used_aliases': used_aliases,
        'unsupported_aliases': unsupported_aliases,
        'unsupported_examples': unsupported_examples,
        'unusable_aliases': unusable_aliases,
        'unreadable_wavs': unreadable_wavs,
        'rejected_takes': rejected_takes,
        'fallback_aliases': fallback_aliases,
        'synthesized_cv': synth_cv,
        'synthesized_vc': synth_vc,
        'synthesized_vv': synth_vv,
        'borrowed_pairs': borrowed,
        'mirrored_unstressed': mirrored,
    }
    # Stage all four files on the destination volume and publish only a complete bank.
    import shutil
    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rozm-import-', dir=parent) as tmp:
        staged = os.path.join(tmp, 'bank')
        meta = _write_rozm_bank(staged, diphones, meta, announce=False, bank_format=fmt, target_sr=target_sr)
        _utau_export_path(utau_dir, out_dir, overwrite=overwrite)
        if overwrite and os.path.lexists(out_dir):
            backup = os.path.join(tmp, 'old_bank')
            os.rename(out_dir, backup)
            try:
                os.rename(staged, out_dir)
            except OSError:
                os.rename(backup, out_dir)
                raise
        else:
            os.rename(staged, out_dir)
    _announce_bank(out_dir, meta)
    return meta


# --------------------------------------------------------------------------
# 4. VOCALOID (.ddi + unencrypted .ddb) -> Rozmovlyalka Compiler
# --------------------------------------------------------------------------
# VOCALOID X-SAMPA phoneme -> list of (rozmovlyalka_id, priority)
# Higher priority wins for the same (p1, p2) pair.
_VOCALOID_XSAMP_MAP: Dict[str, List[Tuple[int, int]]] = {
    # Silence
    'Sil': [(40, 10)],
    # Japanese & English vowels
    'a': [(0, 10)], 'A:': [(0, 9)], '{': [(0, 8)], 'V': [(0, 8)], '@': [(0, 7)],
    'e': [(1, 10)], 'E': [(1, 9)],
    'i': [(3, 10)], 'i:': [(3, 9)], 'I': [(3, 8)],
    'o': [(4, 10)], 'O:': [(4, 9)], 'Q': [(4, 8)],
    'M': [(5, 10)], 'u:': [(5, 9)], 'U': [(5, 8)],
    # Hard consonants + palatalized Japanese allophones supplying native C+i
    'b': [(15, 10)], "b'": [(15, 6)],
    'v': [(16, 11)], 'w': [(16, 7)],
    'g': [(17, 10)], "g'": [(17, 6)],
    'd': [(18, 10)], "d'": [(6, 10)],
    'Z': [(20, 10)], 'dZ': [(20, 7)],
    'z': [(21, 10)], 'dz': [(21, 7)], 'D': [(21, 6)],
    'j': [(23, 10)],
    'k': [(24, 10)], "k'": [(24, 6)],
    'l': [(25, 10)], 'l0': [(25, 9)], "l'": [(8, 10)],
    'm': [(26, 10)], "m'": [(26, 6)],
    'n': [(27, 10)], 'N\\': [(27, 6)], 'N': [(27, 5)],
    'J': [(9, 10)], "N'": [(9, 6)],
    'p': [(29, 10)], "p'": [(29, 6)],
    '4': [(30, 10)], 'r': [(30, 10)], "4'": [(10, 10)],
    's': [(31, 10)], 'T': [(31, 6)],
    't': [(32, 10)], "t'": [(12, 10)],
    'f': [(34, 11)], 'p\\': [(34, 10)], "p\\'": [(34, 6)],
    'h': [(35, 10)], 'C': [(35, 6)], 'h\\': [(35, 5)],
    'ts': [(36, 10)],
    'tS': [(37, 10)],
    'S': [(38, 10)],
}


def _map_vocaloid_pair(p1: str, p2: str) -> List[Tuple[int, int, int]]:
    """
    Maps a VOCALOID ART diphone (p1, p2) to one or more (rozm_p1, rozm_p2, priority) targets.
    Includes Japanese palatalized i-pairs (s->i = с'и, ts->i = ц'и, dz/z->i = з'и).
    """
    m1 = _VOCALOID_XSAMP_MAP.get(p1)
    m2 = _VOCALOID_XSAMP_MAP.get(p2)
    if not m1 or not m2:
        return []
    out: List[Tuple[int, int, int]] = []
    for r1, q1 in m1:
        for r2, q2 in m2:
            out.append((r1, r2, q1 + q2))
    # Japanese palatalized dental/alveolar before 'i' directly feeds Rozmovlyalka soft slots
    if p2 == 'i':
        if p1 == 's':
            out.append((11, 3, 19))   # с' + и
        elif p1 == 'ts':
            out.append((13, 3, 19))   # ц' + и
        elif p1 in ('z', 'dz'):
            out.append((7, 3, 19 if p1 == 'z' else 17))  # з' + и
    return out


def _trim_edge_silence_idx(x: np.ndarray, sr: int, thresh: float = 0.02, from_end: bool = False,
                           pad_ms: float = 8.0, max_trim_ms: float = 160.0) -> int:
    """Returns trimmed start index (from_end=False) or end index (from_end=True)."""
    n = len(x)
    if n == 0:
        return 0
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return n if from_end else 0
    eff = max(0.0025, peak * thresh)
    pad = int(sr * pad_ms * 0.001)
    lim = min(n, int(sr * max_trim_ms * 0.001))
    if not from_end:
        idx = np.where(np.abs(x[:lim]) >= eff)[0]
        return max(0, int(idx[0]) - pad) if len(idx) else 0
    sub = x[max(0, n - lim):]
    idx = np.where(np.abs(sub) >= eff)[0]
    if not len(idx):
        return n
    return min(n, max(0, n - lim) + int(idx[-1]) + 1 + pad)


def _find_cv_vowel_onset(piece: np.ndarray, sr: int, c_id: int) -> int:
    """
    Locates the consonant -> vowel onset (samples from start of piece) inside a VOCALOID
    C->V diphone so we keep a crisp consonant + consistent vowel tail and extract pure C cleanly.
    """
    n = len(piece)
    win = max(64, int(sr * 0.012))
    hop = max(22, int(sr * 0.004))
    if n < win + hop * 3:
        return min(n // 2, int(sr * 0.045))

    n_frames = 1 + (n - win) // hop
    rms = np.empty(n_frames, dtype=np.float32)
    zcr = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        fr = piece[i * hop:i * hop + win]
        rms[i] = float(np.sqrt(np.mean(fr * fr)))
        zcr[i] = float(np.mean(fr[:-1] * fr[1:] < 0.0))

    # Measure steady vowel peak in the right 65% of the piece
    tail_start = max(1, int(n_frames * 0.35))
    v_peak = float(np.max(rms[tail_start:]))
    if v_peak < 0.005:
        return min(n // 2, int(sr * 0.045))

    onset_frame = None
    if c_id in FRICATIVE_IDS:
        # Frication has high ZCR (>0.22); vowel drops cleanly to ZCR < 0.19 with strong RMS
        for i in range(n_frames):
            if rms[i] >= v_peak * 0.32 and zcr[i] < 0.20:
                onset_frame = i
                break
        min_ms, max_ms, fallback_ms = 18.0, 120.0, 62.0
    elif c_id in STOP_AFFRICATE_IDS:
        # Detect the very start of voiced vowel periodicity so zero vowel leaks into pure_rel!
        for i in range(n_frames):
            if rms[i] >= v_peak * 0.28 and zcr[i] < 0.16:
                onset_frame = i
                break
        min_ms, max_ms, fallback_ms = 8.0, 95.0, 38.0
    else:
        # Nasals / taps / glides: look for energy rise or ZCR stabilization into vowel
        for i in range(n_frames):
            if rms[i] >= v_peak * 0.50 and zcr[i] >= 0.022:
                onset_frame = i
                break
        if onset_frame is None:
            for i in range(n_frames):
                if rms[i] >= v_peak * 0.45:
                    onset_frame = i
                    break
        min_ms, max_ms, fallback_ms = 14.0, 80.0, 42.0

    if onset_frame is None:
        onset_s = int(sr * fallback_ms * 0.001)
    else:
        onset_s = onset_frame * hop
    return int(np.clip(onset_s, int(sr * min_ms * 0.001), min(n - 1, int(sr * max_ms * 0.001))))


def _find_vv_transition(win: np.ndarray, sr: int) -> int:
    """Finds the spectral formant transition midpoint inside a long V1->V2 clip."""
    n = len(win)
    frame = max(128, int(sr * 0.020))
    hop = max(44, int(sr * 0.008))
    if n < frame * 4:
        return n // 2
    specs = []
    hw = np.hanning(frame).astype(np.float32)
    for pos in range(0, n - frame + 1, hop):
        mag = np.abs(np.fft.rfft(win[pos:pos + frame] * hw))
        s = float(np.sum(mag)) + 1e-8
        specs.append(mag / s)
    specs_arr = np.asarray(specs, dtype=np.float32)
    m = len(specs_arr)
    if m < 6:
        return n // 2
    # Compare running left vs right spectral templates (excluding outer 15%)
    lo = max(2, int(m * 0.15))
    hi = min(m - 2, int(m * 0.85))
    best_i = m // 2
    best_score = -1.0
    for i in range(lo, hi):
        l_mean = np.mean(specs_arr[max(0, i - 5):i], axis=0)
        r_mean = np.mean(specs_arr[i:min(m, i + 5)], axis=0)
        dist = float(np.sum(np.abs(l_mean - r_mean)))
        if dist > best_score:
            best_score = dist
            best_i = i
    return min(n - 1, best_i * hop + frame // 2)


def _extract_vocaloid_diphone(seg: np.ndarray, win_s: int, win_e: int, sr: int,
                              r1: int, r2: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Slices a single VOCALOID ART recording (at sr = 11025 or 44100 Hz) into a Rozmovlyalka diphone
    calibrated to snf3 timing. Also returns optional (pure_c_attack, pure_c_release) when C->V.
    """
    n = len(seg)
    min_seg = int(sr * 0.011)
    if n < min_seg:
        return None, None, None
    win_s = max(0, min(win_s, n - 1))
    win_e = max(win_s + 1, min(win_e, n))

    # 1. Sil -> V (word-initial vowel attack)
    if r1 == 40 and r2 in VOWEL_ALL:
        sub = seg[win_s:]
        lead = _trim_edge_silence_idx(sub, sr, thresh=0.025, from_end=False, pad_ms=8.0, max_trim_ms=140.0)
        s0 = win_s + lead
        target = int(sr * 0.115)
        piece = seg[s0:min(n, s0 + target)]
        return piece, None, None

    # 2. V -> Sil (word-final vowel release)
    if r1 in VOWEL_ALL and r2 == 40:
        sub = seg[:win_e]
        end_idx = _trim_edge_silence_idx(sub, sr, thresh=0.015, from_end=True, pad_ms=12.0, max_trim_ms=140.0)
        target = int(sr * 0.115)
        s0 = max(0, end_idx - target)
        piece = seg[s0:end_idx]
        return piece, None, None

    # 3. Sil -> C (word-initial fricative/nasal attack only; stops/taps omitted to avoid doubling!)
    if r1 == 40 and r2 not in VOWEL_ALL and r2 < 40:
        if r2 in OMIT_INITIAL_ATTACK_IDS:
            return None, None, None
        sub = seg[win_s:win_e]
        if len(sub) < int(sr * 0.030) or float(np.max(np.abs(sub))) < 0.014:
            return None, None, None
        lead = _trim_edge_silence_idx(sub, sr, thresh=0.03, from_end=False, pad_ms=5.0, max_trim_ms=80.0)
        piece = sub[lead:min(len(sub), lead + int(sr * 0.062))]
        if len(piece) < int(sr * 0.027):
            return None, None, None
        return piece, None, None

    # 4. C -> Sil (native nasal release from ART)
    if r1 not in VOWEL_ALL and r1 < 40 and r2 == 40:
        sub = seg[:win_e]
        end_idx = _trim_edge_silence_idx(sub, sr, thresh=0.02, from_end=True, pad_ms=10.0, max_trim_ms=120.0)
        s0 = max(0, end_idx - int(sr * 0.088))
        piece = seg[s0:end_idx]
        return piece, None, None

    # 5. V1 -> V2 (vowel glide)
    if r1 in VOWEL_ALL and r2 in VOWEL_ALL:
        win = seg[win_s:win_e]
        max_vv = int(sr * 0.165)
        min_vv = int(sr * 0.105)
        if len(win) > max_vv:
            mid = _find_vv_transition(win, sr)
            half = int(sr * 0.072)
            s0 = max(0, mid - half)
            s1 = min(len(win), s0 + int(sr * 0.145))
            s0 = max(0, s1 - int(sr * 0.145))
            return win[s0:s1], None, None
        if len(win) < min_vv:
            pad = (min_vv - len(win)) // 2
            s0 = max(0, win_s - pad)
            s1 = min(n, win_e + pad)
            return seg[s0:s1], None, None
        return win, None, None

    # 6. V -> C (vowel transitioning into consonant; transition sits at END of [win_s:win_e])
    if r1 in VOWEL_ALL and r2 not in VOWEL_ALL and r2 < 40:
        if r2 in STOP_AFFRICATE_IDS:
            target = int(sr * 0.100)
            end_i = win_e
            # Keep at most ~22 ms of trailing silent closure
            sub_end = _trim_edge_silence_idx(seg[:end_i], sr, thresh=0.02, from_end=True, pad_ms=22.0, max_trim_ms=140.0)
            end_i = min(end_i, max(win_s + int(sr * 0.040), sub_end))
            s0 = max(0, end_i - target)
            piece = seg[s0:end_i].copy()
            # Gentle decay into closure so zero stray burst ever leaks
            fd = min(int(sr * 0.014), len(piece) // 3)
            if fd > 2:
                piece[-fd:] *= np.linspace(1.0, 0.04, fd, dtype=np.float32)
            return piece, None, None

        target = int(sr * (0.115 if r2 in FRICATIVE_IDS else 0.108))
        end_i = win_e
        if r2 in FRICATIVE_IDS and (win_e - win_s) < int(sr * 0.080) and end_i < n:
            # Short fan-made fricative VC window (e.g. Teto 'a S' 58 ms): step slightly into frication
            end_i = min(n, win_e + int(sr * 0.022))
        s0 = max(0, end_i - target)
        return seg[s0:end_i], None, None

    # 7. C -> V (consonant onset at START of [win_s:win_e], vowel follows!)
    if r1 not in VOWEL_ALL and r1 < 40 and r2 in VOWEL_ALL:
        sub_win = seg[win_s:win_e]
        lead = _trim_edge_silence_idx(sub_win, sr, thresh=0.018, from_end=False, pad_ms=6.0, max_trim_ms=100.0)
        s0 = win_s + lead
        probe_end = min(n, max(win_e, s0 + int(sr * 0.220)))
        probe = seg[s0:probe_end]
        if len(probe) < 160:
            return None, None, None

        v_onset = _find_cv_vowel_onset(probe, sr, r1)
        vowel_tail = int(sr * 0.092)
        cv_end = min(n, s0 + v_onset + vowel_tail)
        cv_piece = seg[s0:cv_end]

        # Extract pure consonant STRICTLY BEFORE vowel onset (never push past v_onset!)
        pure_atk = None
        pure_rel = None
        if r1 in FRICATIVE_IDS:
            min_f = int(sr * 0.020) if r1 == 16 else int(sr * 0.014)
            c_end_atk = min(len(probe), max(min_f, v_onset - int(sr * 0.008)))
            c_end_rel = min(len(probe), max(min_f, v_onset - int(sr * 0.004)))
            pure_atk = probe[max(0, c_end_atk - int(sr * 0.058)):c_end_atk].copy()
            pure_rel = probe[max(0, c_end_rel - int(sr * 0.068)):c_end_rel].copy()
        elif r1 in NASAL_IDS:
            c_end = min(len(probe), max(int(sr * 0.018), v_onset - int(sr * 0.006)))
            pure_atk = probe[max(0, c_end - int(sr * 0.052)):c_end].copy()
            pure_rel = probe[max(0, c_end - int(sr * 0.060)):c_end].copy()
        elif r1 in TAP_GLIDE_IDS:
            c_end = min(len(probe), max(int(sr * 0.018), v_onset - int(sr * 0.004)))
            pure_rel = probe[max(0, c_end - int(sr * 0.050)):c_end].copy()
        else:
            # Stop/affricate burst release STRICTLY before vowel periodicity (no ghost 'а'!)
            c_end = min(len(probe), max(int(sr * 0.011), v_onset - int(sr * 0.002)))
            burst = probe[max(0, c_end - int(sr * 0.048)):c_end].copy()
            if len(burst) >= int(sr * 0.008):
                # Short crisp burst: prepend clean stop closure so duration is natural without vowel bleed
                if len(burst) < int(sr * 0.032):
                    pad_closure = np.zeros(int(sr * 0.016), dtype=np.float32)
                    pure_rel = np.concatenate([pad_closure, burst]).astype(np.float32)
                else:
                    pure_rel = burst

        if pure_rel is not None and len(pure_rel) >= int(sr * 0.0118):
            fade_ms = 0.010 if r1 in STOP_AFFRICATE_IDS else 0.018
            fd = min(int(sr * fade_ms), len(pure_rel) // 2)
            if fd > 2:
                pure_rel[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
        else:
            pure_rel = None
        if pure_atk is not None and len(pure_atk) < int(sr * 0.0118):
            pure_atk = None
        return cv_piece, pure_atk, pure_rel

    return None, None, None


def _vocaloid_export_path(source_path: str, out_dir: str, overwrite: bool = False) -> str:
    src_p = os.path.realpath(source_path)
    src_dir = src_p if os.path.isdir(src_p) else os.path.dirname(src_p)
    source = os.path.normcase(src_dir)
    dest = os.path.abspath(out_dir)
    resolved = os.path.normcase(os.path.realpath(dest))
    try:
        inside_source = os.path.commonpath((source, resolved)) == source
    except ValueError:
        inside_source = False
    if inside_source:
        raise ValueError("Choose an output folder outside the VOCALOID source bank")
    if os.path.lexists(dest) and not overwrite:
        raise ValueError(f"Output already exists; choose a new folder: {dest}")
    return dest


def _load_vocaloid_parser():
    tools_dir = os.path.dirname(os.path.abspath(__file__))
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import vocaloid_parser as vp
    return vp


def inspect_vocaloid_bank(source_path: str) -> dict:
    """Fast VOCALOID metadata inspection for GUI & CLI."""
    return _load_vocaloid_parser().inspect_vocaloid_bank(source_path)


def compile_from_vocaloid(source_path: str, out_dir: str, pitch_hint: str = '',
                          fill_mirrors: bool = True, *, progress=None, overwrite: bool = False,
                          bank_format: str = 'snf3') -> dict:
    """Compiles an unencrypted VOCALOID (.ddi + .ddb) voicebank into Rozmovlyalka format."""
    fmt = _normalize_bank_format(bank_format)
    target_sr = HQ_SAMPLE_RATE if fmt == 'hq' else SAMPLE_RATE
    sr_scale = target_sr / float(SAMPLE_RATE)
    vp = _load_vocaloid_parser()

    if progress:
        progress('read')
    bank = vp.load_vocaloid_bank(source_path, verify_ddb=True)
    out_dir = _vocaloid_export_path(bank.ddb_path, out_dir, overwrite=overwrite)

    # Resolve target pitch layer
    target_lbl = ''
    target_hz: Optional[float] = None
    hint = (pitch_hint or '').strip()
    if bank.layers:
        if hint:
            for layer in bank.layers:
                if layer.label.lower() == hint.lower():
                    target_lbl, target_hz = layer.label, layer.median_hz
                    break
            if target_hz is None:
                # Try parsing musical note via utau_tts note_to_hz or raw Hz
                try:
                    target_hz = float(hint.lower().replace('hz', ''))
                    target_lbl = hint
                except ValueError:
                    try:
                        target_hz = _load_oto_parser_module().note_to_hz(hint)
                        target_lbl = hint
                    except Exception:
                        pass
        if target_hz is None:
            for layer in bank.layers:
                if layer.label == bank.default_layer:
                    target_lbl, target_hz = layer.label, layer.median_hz
                    break
            if target_hz is None:
                target_lbl, target_hz = bank.layers[0].label, bank.layers[0].median_hz

    print(
        f"Loaded VOCALOID bank: {bank.name} ({len(bank.diphones)} ART diphones, "
        f"{len(bank.triphones)} triphones, layer={target_lbl or 'single'}, format={fmt})"
    )

    if progress:
        progress('slice')

    diphones: Dict[Tuple[int, int], np.ndarray] = {}
    diphone_scores: Dict[Tuple[int, int], int] = {}
    cons_onsets: Dict[int, Tuple[int, np.ndarray]] = {}
    cons_releases: Dict[int, Tuple[int, np.ndarray]] = {}
    vowel_cores: Dict[int, Tuple[int, np.ndarray]] = {}
    direct_vc_pairs = set()
    used_pairs = skipped_pairs = unreadable_chunks = fallback_pairs = failed_pairs = 0

    min_put = int(round(110 * sr_scale))
    min_pure = int(round(130 * sr_scale))
    min_vcore = int(round(220 * sr_scale))

    def _put(pair: Tuple[int, int], audio: Optional[np.ndarray], priority: int):
        if audio is None:
            return
        if priority > diphone_scores.get(pair, -1) and _has_usable_audio(audio, min_put):
            diphones[pair] = _fade_edges(audio, target_sr, ms=3.5)
            diphone_scores[pair] = priority

    with open(bank.ddb_path, 'rb') as ddb_f:
        for (xp1, xp2), takes in bank.diphones.items():
            mapped = _map_vocaloid_pair(xp1, xp2)
            if not mapped or not takes:
                skipped_pairs += 1
                continue
            remaining = list(takes)
            while remaining:
                take = vp.select_take_for_layer(remaining, target_hz)
                remaining = [t for t in remaining if t is not take]
                try:
                    pcm, sr, eff_cutoff = vp.read_take_audio(ddb_f, take)
                except (ValueError, OSError, OverflowError):
                    unreadable_chunks += 1
                    continue
                if len(pcm) < 200:
                    unreadable_chunks += 1
                    continue
                seg = _resample_to_sr(pcm, sr, target_sr)
                ratio = target_sr / float(sr)
                cut_samp = eff_cutoff // 2
                epr_samp = take.epr_frames * vp.EPR_HOP_SAMPLES
                win_s = max(0, int(round(cut_samp * ratio)))
                win_e = min(len(seg), int(round((cut_samp + epr_samp) * ratio))) if epr_samp > 0 else len(seg)
                if not _has_usable_audio(seg[win_s:win_e], min_put):
                    unreadable_chunks += 1
                    continue
                extracted = [(r1, r2, prio, *_extract_vocaloid_diphone(seg, win_s, win_e, target_sr, r1, r2))
                             for r1, r2, prio in mapped]
                if any(row[3] is not None and _has_usable_audio(row[3], min_put) for row in extracted):
                    break
                unreadable_chunks += 1
            else:
                failed_pairs += 1
                continue
            fallback_pairs += int(len(remaining) < len(takes) - 1)
            used_pairs += 1
            for r1, r2, prio, piece, pure_atk, pure_rel in extracted:
                if piece is not None and _has_usable_audio(piece, min_put):
                    _put((r1, r2), piece, prio)
                    if r1 in VOWEL_ALL and r2 not in VOWEL_ALL and r2 < 40:
                        direct_vc_pairs.add((r1, r2))
                    if r1 == 40 and r2 in VOWEL_ALL:
                        # Save steady vowel core from Sil -> V
                        vc = seg[min(len(seg) - min_vcore, win_s + int(target_sr * 0.030)):
                                 min(len(seg), win_s + int(target_sr * 0.145))]
                        if _has_usable_audio(vc, min_vcore):
                            prev_v = vowel_cores.get(r2)
                            if prev_v is None or prio > prev_v[0]:
                                vowel_cores[r2] = (prio, vc.copy())

                # Save pure consonant attack/release from C -> V (prefer devoiced 'M' over open 'a'!)
                if pure_atk is not None and _has_usable_audio(pure_atk, min_pure):
                    bonus = 4 if r2 == 5 else (2 if r2 == 3 else 0)
                    prev_a = cons_onsets.get(r1)
                    if prev_a is None or (prio + bonus) > prev_a[0]:
                        cons_onsets[r1] = (prio + bonus, pure_atk)
                if pure_rel is not None and _has_usable_audio(pure_rel, min_pure):
                    bonus = 4 if r2 == 5 else (2 if r2 == 3 else 0)
                    prev_r = cons_releases.get(r1)
                    if prev_r is None or (prio + bonus) > prev_r[0]:
                        cons_releases[r1] = (prio + bonus, pure_rel)

    if not diphones:
        raise ValueError(f"No usable VOCALOID diphones extracted from {bank.name}")

    source_diphones = len(diphones)
    if progress:
        progress('fill')

    # Fill pure consonant edges (_->C for fricatives/nasals, C->_ for stops/fricatives/taps)
    for c_id, (_, atk) in cons_onsets.items():
        if c_id not in OMIT_INITIAL_ATTACK_IDS and (40, c_id) not in diphones:
            _put((40, c_id), atk, 4)
    for c_id, (_, rel) in cons_releases.items():
        if (c_id, 40) not in diphones:
            _put((c_id, 40), rel, 5)

    # First mirror Russian/Ukrainian missing phonemes (р/р'->л/л', soft<->hard) so they inherit
    # real recorded VOCALOID ART transitions rather than synthetic splices!
    borrowed = 0
    if fill_mirrors:
        for src_c, dst_c in ((30, 25), (10, 8)):
            for (p1, p2), arr in list(diphones.items()):
                np1 = dst_c if p1 == src_c else p1
                np2 = dst_c if p2 == src_c else p2
                if (np1, np2) != (p1, p2) and (np1, np2) not in diphones:
                    diphones[(np1, np2)] = arr.copy()
                    borrowed += 1

        for (p1, p2), arr in list(diphones.items()):
            if p1 in SOFT_HARD_MIRROR and (SOFT_HARD_MIRROR[p1], p2) not in diphones:
                diphones[(SOFT_HARD_MIRROR[p1], p2)] = arr.copy()
                borrowed += 1
            if p2 in SOFT_HARD_MIRROR and (p1, SOFT_HARD_MIRROR[p2]) not in diphones:
                diphones[(p1, SOFT_HARD_MIRROR[p2])] = arr.copy()
                borrowed += 1

    # Gap-fill any remaining missing stressed CV/VC (e.g., w->M for 'ву', j->i for 'йи', V->w/M)
    synth_cv = synth_vc = synth_vv = 0
    for c_id in sorted(CONSONANTS.values()):
        src_c = cons_onsets.get(c_id)
        if src_c is None and c_id in TAP_GLIDE_IDS:
            src_c = cons_releases.get(c_id)
        if src_c is None:
            continue
        _, onset = src_c
        for v_id in STRESSED_VOWEL_LIST:
            if (c_id, v_id) not in diphones and v_id in vowel_cores:
                _, vcore = vowel_cores[v_id]
                v_part = vcore[:min(len(vcore), int(target_sr * 0.082))]
                diphones[(c_id, v_id)] = _fade_edges(_crossfade_join(onset, v_part, int(target_sr * 0.010)), target_sr, ms=3.5)
                synth_cv += 1

    for v_id in STRESSED_VOWEL_LIST:
        if v_id not in vowel_cores:
            continue
        _, vcore = vowel_cores[v_id]
        v_part = vcore[:min(len(vcore), int(target_sr * 0.058))]
        for c_id in sorted(CONSONANTS.values()):
            if (v_id, c_id) in diphones:
                continue
            if c_id not in cons_onsets and c_id not in cons_releases:
                continue
            if c_id in STOP_AFFRICATE_IDS:
                v_dec = v_part.copy()
                fd = min(int(target_sr * 0.020), len(v_dec) // 2)
                v_dec[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
                closure = np.zeros(int(target_sr * 0.024), dtype=np.float32)
                diphones[(v_id, c_id)] = _fade_edges(np.concatenate([v_dec, closure]), target_sr, ms=3.0)
                synth_vc += 1
            elif c_id in TAP_GLIDE_IDS:
                v_dec = v_part.copy()
                fd = min(int(target_sr * 0.022), len(v_dec) // 2)
                v_dec[-fd:] *= np.linspace(1.0, 0.15, fd, dtype=np.float32)
                diphones[(v_id, c_id)] = _fade_edges(v_dec, target_sr, ms=3.0)
                synth_vc += 1
            elif c_id in cons_onsets:
                _, onset = cons_onsets[c_id]
                c_part = onset[:min(len(onset), int(target_sr * 0.044))]
                diphones[(v_id, c_id)] = _fade_edges(_crossfade_join(v_part, c_part, int(target_sr * 0.014)), target_sr, ms=3.5)
                synth_vc += 1

    # Mirror 'и' (3) -> 'ы' (2) and unstressed vowels after all stressed slots are complete
    if fill_mirrors:
        for (p1, p2), arr in list(diphones.items()):
            np1 = 2 if p1 == 3 else p1
            np2 = 2 if p2 == 3 else p2
            if (np1, np2) != (p1, p2) and (np1, np2) not in diphones:
                diphones[(np1, np2)] = arr.copy()
                borrowed += 1

    mirrored = _mirror_unstressed_vowels(diphones) if fill_mirrors else 0
    if progress:
        progress('write')

    meta = {
        'source': 'vocaloid_bank',
        'utau_name': bank.name,
        'vocaloid_name': bank.name,
        'vocaloid_ddb': bank.ddb_path,
        'vocaloid_ddi': bank.ddi_path,
        'has_multipitch': len(bank.layers) >= 2,
        'selected_pitch_layer': target_lbl,
        'source_diphones': source_diphones,
        'direct_vc_pairs': len(direct_vc_pairs),
        'used_aliases': used_pairs,
        'unsupported_aliases': skipped_pairs,
        'unusable_aliases': failed_pairs,
        'rejected_takes': unreadable_chunks,
        'fallback_aliases': fallback_pairs,
        'synthesized_cv': synth_cv,
        'synthesized_vc': synth_vc,
        'synthesized_vv': synth_vv,
        'borrowed_pairs': borrowed,
        'mirrored_unstressed': mirrored,
    }

    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rozm-import-', dir=parent) as tmp:
        staged = os.path.join(tmp, 'bank')
        meta = _write_rozm_bank(staged, diphones, meta, announce=False, bank_format=fmt, target_sr=target_sr)
        _vocaloid_export_path(bank.ddb_path, out_dir, overwrite=overwrite)
        if overwrite and os.path.lexists(out_dir):
            backup = os.path.join(tmp, 'old_bank')
            os.rename(out_dir, backup)
            try:
                os.rename(staged, out_dir)
            except OSError:
                os.rename(backup, out_dir)
                raise
        else:
            os.rename(staged, out_dir)
    _announce_bank(out_dir, meta)
    return meta


def main():
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Build custom Rozmovlyalka voicebanks (ip2f/lp2f/Sd2f)")
    parser.add_argument('--generate-reclist', help="Write a UTF-8 VCV recording list to this path")
    parser.add_argument('--full', action='store_true', help="Generate full reclist (stressed + unstressed + VV)")
    parser.add_argument('--from-wavs', help="Directory containing recorded <id>.wav files")
    parser.add_argument('--reclist', help="Reclist file corresponding to --from-wavs")
    parser.add_argument('--from-utau', help="Directory containing an extracted UTAU voicebank")
    parser.add_argument('--from-vocaloid', help="Path to an unencrypted VOCALOID .ddb/.ddi file or folder")
    parser.add_argument('--from-speech', help="Path to a Russian speech audio file or folder of files for forced-aligned bank building")
    parser.add_argument('--whisper-model', default='small', help="faster-whisper model size for --from-speech (tiny/base/small/medium)")
    parser.add_argument('--aligner', default='ctc', choices=['ctc', 'mfa'], help="Forced aligner for --from-speech: ctc (default) or mfa")
    parser.add_argument('--textgrid', default='', help="Optional Praat/MFA .TextGrid file or folder (bypasses Whisper+CTC)")
    parser.add_argument('--transcript', default='', help="Transcript file or directory of matching .srt/.vtt/.txt files (bypasses Whisper STT)")
    parser.add_argument('--min-word-conf', type=float, default=0.65, help="Minimum mean CTC confidence per word (default 0.65)")
    parser.add_argument('--level-f0', action='store_true', help="Optional: gently level vowel diphone F0 toward speaker median via TD-PSOLA")
    parser.add_argument('--no-dsp-snap', action='store_true', help="Disable 3 ms acoustic DSP boundary snapping on top of CTC")
    parser.add_argument('--pitch-hint', default='', help="Optional pitch layer (e.g. A3, C4, D4, F4) for multipitch banks")
    parser.add_argument('--format', default='snf3', choices=['snf3', 'snf2', 'snf1', 'hq', 'studio'],
                        help="Output bank format: snf3 (default), snf2, snf1 (Rozm.exe speed headers), hq (exclusive 44.1kHz 16-bit)")
    parser.add_argument('--output', '-o', help="Output Rozmovlyalka voicebank directory")
    parser.add_argument('--no-mirrors', action='store_true', help="Do not fill missing unstressed/soft pairs automatically")
    parser.add_argument('--overwrite', action='store_true', help="Allow replacing an existing output folder")
    args = parser.parse_args()

    if args.generate_reclist:
        generate_reclist(args.generate_reclist, full=args.full)
        return

    if args.from_wavs:
        if not args.reclist or not args.output:
            parser.error("--from-wavs requires --reclist and --output")
        compile_from_wavs(args.from_wavs, args.output, args.reclist, fill_mirrors=not args.no_mirrors, bank_format=args.format)
        return

    if args.from_utau:
        if not args.output:
            parser.error("--from-utau requires --output")
        try:
            compile_from_utau(args.from_utau, args.output, pitch_hint=args.pitch_hint,
                              fill_mirrors=not args.no_mirrors, overwrite=args.overwrite, bank_format=args.format)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return

    if args.from_vocaloid:
        if not args.output:
            parser.error("--from-vocaloid requires --output")
        try:
            compile_from_vocaloid(args.from_vocaloid, args.output, pitch_hint=args.pitch_hint,
                                  fill_mirrors=not args.no_mirrors, overwrite=args.overwrite, bank_format=args.format)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return

    if args.from_speech:
        if not args.output:
            parser.error("--from-speech requires --output")
        try:
            tools_dir = os.path.dirname(os.path.abspath(__file__))
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import speech_to_bank as stb
            stb.compile_from_speech(
                args.from_speech,
                args.output,
                bank_format=args.format,
                whisper_model=args.whisper_model,
                aligner=args.aligner,
                textgrid_path=args.textgrid,
                transcript_path=args.transcript,
                min_word_conf=args.min_word_conf,
                level_f0=args.level_f0,
                dsp_snap=not args.no_dsp_snap,
                fill_mirrors=not args.no_mirrors,
                overwrite=args.overwrite,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        return

    parser.print_help()


if __name__ == '__main__':
    main()
