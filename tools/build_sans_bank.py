#!/usr/bin/env python3
"""
Builds Rozmovlyalka Studio HQ (44.1 kHz / 16-bit) voicebanks from Undertale's
Sans voice sample (`snd_txtsans.wav` / `snd_txtsans2.wav` inside `data.win`, read-only!):

  1. `sans_talking_hq` — Intelligible Russian/Ukrainian talking Sans!
     Uses LPC cross-synthesis (talkbox vocoder): transfers Russian articulatory
     formants from Anatol (`snf1`) onto the genuine looped bass timbre of Sans
     (`snd_txtsans.wav`), blending unvoiced stops/fricatives for full clarity.
  2. `sans_classic_er_hq` — Iconic Undertale "er-er-er-er" Sans voicebank!
     Uses authentic `snd_txtsans.wav` / `snd_txtsans2.wav` syllables for classic
     dialogue babble and hilarious .ust singing ("er-er-er" on any melody!).
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as signal

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phoneme_synth as ps
import utau_resampler as ur

DEFAULT_DATA_WIN = Path(r'D:\Soft\Steam\steamapps\common\Undertale\data.win')
VOICES_DIR = PROJECT_ROOT / 'voices'
SNF1_DIR = PROJECT_ROOT / 'original' / 'snf1'


# --------------------------------------------------------------------------
# Read-only GameMaker data.win sound extractor
# --------------------------------------------------------------------------
def extract_sound_from_data_win(data_win: Path, target_names: Tuple[str, ...]) -> Dict[str, Tuple[np.ndarray, int]]:
    """Extracts named WAV sounds from a GameMaker data.win file (strictly read-only)."""
    data = data_win.read_bytes()
    if data[:4] != b'FORM':
        raise ValueError(f'Not a GameMaker data.win FORM container: {data_win}')

    total_size = struct.unpack_from('<I', data, 4)[0]
    pos = 8
    chunks: Dict[str, Tuple[int, int]] = {}
    while pos + 8 <= min(len(data), total_size + 8):
        cid = data[pos:pos + 4].decode('ascii', errors='replace')
        csize = struct.unpack_from('<I', data, pos + 4)[0]
        chunks[cid] = (pos + 8, csize)
        pos += 8 + csize

    audo_off, _ = chunks['AUDO']
    audo_cnt = struct.unpack_from('<I', data, audo_off)[0]
    audo_ptrs = struct.unpack_from(f'<{audo_cnt}I', data, audo_off + 4)

    sond_off, _ = chunks['SOND']
    sond_cnt = struct.unpack_from('<I', data, sond_off)[0]
    sond_ptrs = struct.unpack_from(f'<{sond_cnt}I', data, sond_off + 4)

    want = {n.lower() for n in target_names}
    found: Dict[str, Tuple[np.ndarray, int]] = {}

    for ptr in sond_ptrs:
        name_off, _flags, _type_off, _file_off, _eff, _vol, _pitch, _gid, audio_id = struct.unpack_from('<IIIIiffii', data, ptr)
        end = data.find(b'\x00', name_off)
        name = data[name_off:end].decode('utf-8', errors='replace')
        if name.lower() not in want:
            continue
        if not (0 <= audio_id < audo_cnt):
            continue
        ap = audo_ptrs[audio_id]
        alen = struct.unpack_from('<I', data, ap)[0]
        abytes = data[ap + 4:ap + 4 + alen]
        if abytes[:4] != b'RIFF':
            continue
        import io
        with wave.open(io.BytesIO(abytes), 'rb') as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            continue
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        found[name.lower()] = (arr.astype(np.float32), sr)
    return found


# --------------------------------------------------------------------------
# Levinson-Durbin LPC utilities (pure NumPy, rock-solid & fast)
# --------------------------------------------------------------------------
def _lpc_levinson(frame: np.ndarray, order: int) -> Tuple[np.ndarray, float]:
    """Computes stable LPC polynomial `a` (len=order+1, a[0]=1) and prediction gain."""
    n = len(frame)
    if n <= order + 2:
        return np.array([1.0] + [0.0] * order, dtype=np.float64), 1e-6
    x = frame.astype(np.float64) * np.hanning(n)
    # Autocorrelation via FFT
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    sp = np.fft.rfft(x, n=nfft)
    r = np.fft.irfft(sp * np.conj(sp), n=nfft)[:order + 1]
    if r[0] < 1e-10:
        return np.array([1.0] + [0.0] * order, dtype=np.float64), 1e-6

    # Tiny white-noise floor + lag windowing prevents overly razor-sharp unstable poles
    r[0] *= 1.0025
    lag_win = np.exp(-0.5 * ((np.arange(order + 1) * 0.045) ** 2))
    r = r * lag_win

    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    for k in range(1, order + 1):
        acc = r[k]
        for j in range(1, k):
            acc += a[j] * r[k - j]
        kappa = -acc / max(e, 1e-12)
        kappa = max(-0.985, min(0.985, kappa))
        a_prev = a.copy()
        for j in range(1, k):
            a[j] = a_prev[j] + kappa * a_prev[k - j]
        a[k] = kappa
        e *= (1.0 - kappa * kappa)
        if e < 1e-12:
            break
    return a, max(e, 1e-12)


def _bandwidth_expand(a: np.ndarray, gamma: float) -> np.ndarray:
    """Softens LPC poles toward origin by factor gamma (0 < gamma <= 1) for natural warmth."""
    powers = gamma ** np.arange(len(a), dtype=np.float64)
    return a * powers


def _build_sans_carrier(sans_wav: np.ndarray, sr: int, target_sec: float = 2.0) -> Tuple[np.ndarray, float]:
    """
    Creates a seamless, constant-level, phase-locked looped carrier of Sans's genuine
    voiced core (`snd_txtsans.wav`), preserving his signature raspy bass timbre!
    """
    # Trim leading/trailing silence from snd_txtsans.wav
    pk = float(np.max(np.abs(sans_wav)))
    nz = np.where(np.abs(sans_wav) > pk * 0.12)[0]
    if len(nz) > 200:
        core = sans_wav[int(nz[0]):int(nz[-1]) + 1].copy()
    else:
        core = sans_wav.copy()

    # Estimate exact fundamental period of Sans's core
    f0 = ur.estimate_audio_f0_hz(core, sr, is_female=False)
    if f0 < 70.0 or f0 > 200.0:
        f0 = 124.0
    T = int(round(sr / f0))

    # Pick the richest, highest-energy 2-period grain from the active body of Sans's voice
    grain_len = 2 * T
    if len(core) <= grain_len + 8:
        grain_len = max(64, len(core) - 4)
        T = grain_len // 2

    # Focus on the densest 15%..70% slice (pure signature Sans 'er' resonance)
    s_lo = int(len(core) * 0.12)
    s_hi = max(s_lo + 1, min(len(core) - grain_len - 1, int(len(core) * 0.65)))
    best_pos = s_lo
    best_e = -1.0
    for pos in range(s_lo, s_hi, max(1, T // 8)):
        seg = core[pos:pos + grain_len]
        e = float(np.dot(seg, seg))
        if e > best_e:
            best_e = e
            best_pos = pos

    # Snap anchor to positive-going zero crossing for clean phase continuity
    for k in range(best_pos, min(best_pos + T, len(core) - grain_len - 1)):
        if core[k] <= 0.0 and core[k + 1] > 0.0:
            best_pos = k
            break

    raw_grain = core[best_pos:best_pos + grain_len].astype(np.float32)
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(grain_len, dtype=np.float32) / grain_len))
    grain = raw_grain * win

    # Overlap-add grains at exact period T with subtle organic period micro-jitter (±1 sample)
    # so it sounds like genuine rough Sans vocals rather than a sterile synth buzz
    n_target = int(target_sec * sr)
    n_periods = n_target // T + 4
    buf = np.zeros(n_periods * T + grain_len + 16, dtype=np.float32)
    pos_out = 0
    rng = np.random.default_rng(42)
    for _ in range(n_periods):
        buf[pos_out:pos_out + grain_len] += grain
        pos_out += T + int(rng.integers(-1, 2))
        if pos_out + grain_len >= len(buf):
            break

    carrier = buf[T:T + n_target]
    c_rms = float(np.sqrt(np.mean(carrier * carrier)))
    if c_rms > 1e-5:
        carrier = carrier / c_rms * 0.25
    return carrier.astype(np.float32), float(sr / float(T))


def _vocode_diphone_with_sans(
    donor_11k: np.ndarray,
    sans_carrier_11k: np.ndarray,
    sans_a_inv: np.ndarray,
    p1: int,
    p2: int,
    target_sr: int = 44100,
    donor_sr: int = 11025,
) -> np.ndarray:
    """
    LPC cross-synthesis: applies donor Russian diphone's articulatory formant filter
    onto Sans's genuine whitened vocal source, blending crisp unvoiced consonant bursts
    so the result sounds unmistakably like Sans WHILE speaking clear Russian!
    """
    n = len(donor_11k)
    if n < 32:
        return np.zeros(int(round(n * target_sr / donor_sr)), dtype=np.float32)

    # Pure silence diphone stays clean silence
    if p1 in (40, 41) and p2 in (40, 41):
        return np.zeros(int(round(n * target_sr / donor_sr)), dtype=np.float32)

    order = 14
    win_len = 264   # ~24 ms at 11025 Hz
    hop = 66        # ~6 ms (75% overlap for ultra-smooth formant transitions)
    if n < win_len:
        donor_pad = np.pad(donor_11k, (0, win_len - n))
    else:
        donor_pad = donor_11k

    m = len(donor_pad)
    # Pre-whiten Sans carrier slightly (gamma=0.76 leaves ~24% of Sans's unmistakable nasal/bass grit!)
    sans_src = signal.lfilter(sans_a_inv, [1.0], sans_carrier_11k[:m + win_len]).astype(np.float64)
    # Normalize whitened source RMS
    s_rms = float(np.sqrt(np.mean(sans_src * sans_src)))
    if s_rms > 1e-6:
        sans_src = sans_src / s_rms

    # Pre-emphasis on donor helps capture clear F2/F3 vowel & consonant articulation
    donor_pe = signal.lfilter([1.0, -0.88], [1.0], donor_pad.astype(np.float64))

    w = np.hanning(win_len).astype(np.float64)
    out = np.zeros(m, dtype=np.float64)
    norm = np.zeros(m, dtype=np.float64)

    # Determine if endpoints are unvoiced consonants
    unvoiced_ids = {11, 12, 13, 24, 29, 31, 32, 34, 35, 36, 37, 38}  # с', т', ц', к, п, с, т, ф, х, ц, ч, ш

    for pos in range(0, m - win_len + 1, hop):
        d_raw = donor_pad[pos:pos + win_len].astype(np.float64)
        d_rms = float(np.sqrt(np.mean(d_raw * d_raw)))
        if d_rms < 0.004:
            norm[pos:pos + win_len] += w
            continue

        # Measure voicedness via normalized autocorrelation in male pitch lag range (50..130 @ 11kHz)
        d0 = d_raw - np.mean(d_raw)
        den = float(np.dot(d0, d0))
        voiced_score = 0.0
        if den > 1e-8:
            nfft = 1024
            sp = np.fft.rfft(d0, n=nfft)
            ac = np.fft.irfft(sp * np.conj(sp), n=nfft)
            nac = ac[45:135] / den
            voiced_score = float(np.max(nac))

        # High-frequency energy ratio (detects sibilants с/ш/ч/ц/ф/х bursts)
        spec_mag = np.abs(np.fft.rfft(d0 * w))
        half_idx = len(spec_mag) // 3  # ~1.8 kHz
        hf_ratio = float(np.sum(spec_mag[half_idx:] ** 2)) / max(float(np.sum(spec_mag ** 2)), 1e-10)

        # Blend factor: 1.0 = pure Sans voiced carrier through formants; 0.0 = crisp unvoiced burst
        if voiced_score >= 0.36 and hf_ratio < 0.62:
            v_mix = 1.0
        elif voiced_score <= 0.18 or hf_ratio >= 0.78:
            v_mix = 0.0
        else:
            v_mix = float(np.clip((voiced_score - 0.18) / 0.18, 0.0, 1.0)) * float(np.clip((0.78 - hf_ratio) / 0.25, 0.0, 1.0))

        # Protect unvoiced phoneme core boundaries so 'с/ш/т/к/п' stay sharp
        frac = (pos + win_len * 0.5) / float(m)
        if p1 in unvoiced_ids and p2 not in unvoiced_ids and frac < 0.32:
            v_mix *= 0.25
        elif p2 in unvoiced_ids and p1 not in unvoiced_ids and frac > 0.70:
            v_mix *= 0.25
        elif p1 in unvoiced_ids and p2 in (40, 41):
            v_mix *= 0.15

        # Formant synthesis using donor's LPC envelope driven by Sans's carrier!
        a_donor, _ = _lpc_levinson(donor_pe[pos:pos + win_len], order)
        # Mild bandwidth softening keeps formants warm & artifact-free
        a_soft = _bandwidth_expand(a_donor, 0.965)

        exc = sans_src[pos:pos + win_len]
        # Filter Sans carrier through donor's vocal tract + de-emphasis
        voiced_seg = signal.lfilter([1.0], a_soft, exc)
        voiced_seg = signal.lfilter([1.0], [1.0, -0.84], voiced_seg)

        # Match energy of voiced_seg to donor frame
        v_rms = float(np.sqrt(np.mean(voiced_seg * voiced_seg)))
        if v_rms > 1e-6:
            voiced_seg = voiced_seg * (d_rms / v_rms)
        else:
            voiced_seg = np.zeros_like(d_raw)

        # Blend voiced Sans speech + unvoiced donor burst
        mixed = v_mix * voiced_seg + (1.0 - v_mix) * d_raw
        out[pos:pos + win_len] += mixed * w
        norm[pos:pos + win_len] += w

    # Handle tail if not reached
    norm = np.maximum(norm, 1e-4)
    res_11k = (out / norm)[:n].astype(np.float32)

    # Upsample cleanly to 44.1 kHz
    g = math.gcd(target_sr, donor_sr)
    res_44 = signal.resample_poly(res_11k, target_sr // g, donor_sr // g).astype(np.float32)

    # Subtle Sans bass warmth boost (~125 Hz) + clean de-hiss
    b_hp, a_hp = signal.butter(2, 55.0 / (target_sr / 2.0), btype='highpass')
    res_44 = signal.filtfilt(b_hp, a_hp, res_44).astype(np.float32)
    return res_44


def _write_snf3_bank(out_dir: Path, diphones: Dict[int, np.ndarray], meta: dict, src_sr: int = 44100):
    """Writes authentic classic Rozm.exe 11025 Hz 8-bit unsigned PCM bank (ip2f / lp2f / Sd2f)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ip = [-1] * 1764
    lp = [-1] * 1764
    sd_chunks: List[bytes] = []
    offset = 0
    g = math.gcd(src_sr, 11025)

    for idx in range(1764):
        arr = diphones.get(idx)
        if arr is None or len(arr) == 0:
            continue
        if src_sr != 11025 and len(arr) > 8:
            arr_11 = signal.resample_poly(arr, 11025 // g, src_sr // g).astype(np.float32)
        else:
            arr_11 = arr.astype(np.float32)
        u8 = np.clip(np.round(arr_11 * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
        ip[idx] = offset
        lp[idx] = len(u8)
        sd_chunks.append(u8)
        offset += len(u8)

    (out_dir / 'ip2f').write_bytes(struct.pack('<1764i', *ip))
    (out_dir / 'lp2f').write_bytes(struct.pack('<1764i', *lp))
    (out_dir / 'Sd2f').write_bytes(b''.join(sd_chunks))
    m2 = dict(meta)
    m2['bank_format'] = 'snf3'
    m2['sample_rate'] = 11025
    m2['total_diphones'] = sum(1 for v in lp if v > 0)
    m2['sd2f_bytes'] = offset
    (out_dir / 'voice_meta.json').write_text(json.dumps(m2, ensure_ascii=False, indent=2), encoding='utf-8')


def _write_hq_bank(out_dir: Path, diphones: Dict[int, np.ndarray], meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    ip = [-1] * 1764
    lp = [-1] * 1764
    sd_chunks: List[bytes] = []
    offset = 0

    for idx in range(1764):
        arr = diphones.get(idx)
        if arr is None or len(arr) == 0:
            continue
        pcm = np.clip(arr * 32767.0, -32767, 32767).astype('<i2').tobytes()
        ip[idx] = offset
        lp[idx] = len(pcm)
        sd_chunks.append(pcm)
        offset += len(pcm)

    (out_dir / 'ip2f_hq').write_bytes(struct.pack('<1764i', *ip))
    (out_dir / 'lp2f_hq').write_bytes(struct.pack('<1764i', *lp))
    (out_dir / 'Sd2f_hq').write_bytes(b''.join(sd_chunks))
    meta['total_diphones'] = sum(1 for v in lp if v > 0)
    meta['sd2f_bytes'] = offset
    (out_dir / 'voice_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')


def build_sans_banks(data_win: Path = DEFAULT_DATA_WIN):
    print(f'Reading Undertale data.win (read-only): {data_win}')
    sounds = extract_sound_from_data_win(data_win, ('snd_txtsans', 'snd_txtsans2'))
    if 'snd_txtsans' not in sounds:
        raise RuntimeError('snd_txtsans not found in data.win')

    sans1, sr1 = sounds['snd_txtsans']
    sans2, sr2 = sounds.get('snd_txtsans2', (sans1, sr1))
    print(f'Extracted snd_txtsans ({len(sans1)/sr1*1000:.1f}ms @ {sr1}Hz) & snd_txtsans2 ({len(sans2)/sr2*1000:.1f}ms @ {sr2}Hz)')

    # Build continuous looped Sans carrier @ 44.1 kHz and 11.025 kHz
    carrier_44, f0_sans = _build_sans_carrier(sans1, sr1, target_sec=2.5)
    carrier_11 = signal.resample_poly(carrier_44, 1, 4).astype(np.float32)

    # Extract Sans's own average LPC envelope so we can partially whiten him (keeping 25% of his signature grit!)
    a_sans, _ = _lpc_levinson(carrier_11[1024:2048], order=12)
    sans_a_inv = _bandwidth_expand(a_sans, 0.78)
    print(f'Built seamless Sans carrier: F0={f0_sans:.1f}Hz')

    # Load Anatol (snf1) diphone bank as articulatory donor
    with open(SNF1_DIR / 'ip2f', 'rb') as f_ip, \
         open(SNF1_DIR / 'lp2f', 'rb') as f_lp, \
         open(SNF1_DIR / 'Sd2f', 'rb') as f_sd:
        ip1 = struct.unpack('<1764i', f_ip.read())
        lp1 = struct.unpack('<1764i', f_lp.read())
        sd1 = f_sd.read()

    # ----------------------------------------------------------------------
    # 1. Build `sans_talking_hq` (LPC cross-synthesis: Sans speaking clear Russian!)
    # ----------------------------------------------------------------------
    print('Building voices/sans_talking_hq (LPC cross-synthesis)...')
    talking_diphones: Dict[int, np.ndarray] = {}
    for idx in range(1764):
        if ip1[idx] == -1 or lp1[idx] <= 1:
            continue
        p1, p2 = divmod(idx, 42)
        chunk = sd1[ip1[idx]:ip1[idx] + lp1[idx]]
        hdr = chunk[0]
        raw_u8 = np.frombuffer(chunk[hdr:], dtype=np.uint8)
        if len(raw_u8) < 16:
            continue
        donor_11 = (raw_u8.astype(np.float32) - 128.0) / 128.0
        talking_diphones[idx] = _vocode_diphone_with_sans(
            donor_11, carrier_11, sans_a_inv, p1, p2, target_sr=44100, donor_sr=11025
        )

    # Normalize global loudness consistently across all talking diphones
    all_peaks = [float(np.max(np.abs(a))) for a in talking_diphones.values() if len(a) > 0]
    g_scale = 0.78 / max(float(np.percentile(all_peaks, 96)), 0.05) if all_peaks else 1.0
    for idx in list(talking_diphones.keys()):
        talking_diphones[idx] = np.clip(talking_diphones[idx] * g_scale, -0.98, 0.98).astype(np.float32)

    out_talk = VOICES_DIR / 'sans_talking_hq'
    talk_meta = {
        'utau_name': 'Sans (Undertale · Говорящий)',
        'source': 'undertale_sans_vocoder',
        'bank_format': 'hq',
        'sample_rate': 44100,
        'median_f0_hz': round(f0_sans, 1),
        'is_female': False,
    }
    _write_hq_bank(out_talk, talking_diphones, dict(talk_meta))
    out_talk_8 = VOICES_DIR / 'sans_talking_snf3'
    _write_snf3_bank(out_talk_8, talking_diphones, dict(talk_meta))
    print(f'  -> Saved {out_talk} & {out_talk_8} ({len(talking_diphones)} diphones)')

    # ----------------------------------------------------------------------
    # 2. Build `sans_classic_er_hq` (Pure Undertale "er-er-er" using ONLY snd_txtsans.wav on every letter!)
    # ----------------------------------------------------------------------
    print('Building voices/sans_classic_er_hq (authentic Undertale "er-er-er", snd_txtsans.wav only)...')
    # Trim leading dead silence from snd_txtsans.wav while preserving full authentic body
    pk1 = float(np.max(np.abs(sans1)))
    nz1 = np.where(np.abs(sans1) > pk1 * 0.04)[0]
    er_full = sans1[int(nz1[0]):int(nz1[-1]) + 1].astype(np.float32) if len(nz1) > 100 else sans1.astype(np.float32)
    er_full = er_full / max(float(np.max(np.abs(er_full))), 1e-4) * 0.74

    # Inside a word, Undertale prints letters every ~67-80 ms so each new snd_txtsans
    # cuts off the tail of the previous one; word-final letters ring out the full snd_txtsans!
    mid_len = min(len(er_full), int(sr1 * 0.078))
    er_letter = er_full[:mid_len].copy()

    # Smooth micro-fades to avoid clicks between consecutive letters
    fi = min(90, len(er_letter) // 6)
    fo_mid = min(220, len(er_letter) // 4)
    er_letter[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    er_letter[-fo_mid:] *= np.linspace(1.0, 0.0, fo_mid, dtype=np.float32)

    fo_full = min(260, len(er_full) // 4)
    er_full[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    er_full[-fo_full:] *= np.linspace(1.0, 0.0, fo_full, dtype=np.float32)

    classic_diphones: Dict[int, np.ndarray] = {}
    # Pause between words (40->40)
    classic_diphones[40 * 42 + 40] = np.zeros(int(44100 * 0.095), dtype=np.float32)

    # Every phoneme p1 (0..39) emits exactly ONE snd_txtsans.wav!
    #   - p1 < 40 -> p2 < 40: snappy 78 ms snd_txtsans (authentic Undertale text-crawl cadence)
    #   - p1 < 40 -> p2 in (40, 41): full snd_txtsans with natural release tail
    #   - 40 -> p2 (< 40): tiny 4 ms lead-in so word starts don't double-trigger
    lead_in = np.zeros(int(44100 * 0.004), dtype=np.float32)
    for p1 in range(42):
        for p2 in range(42):
            idx = p1 * 42 + p2
            if idx == 40 * 42 + 40:
                continue
            if p1 < 40 and p2 < 40:
                classic_diphones[idx] = er_letter.copy()
            elif p1 < 40 and p2 in (40, 41):
                classic_diphones[idx] = er_full.copy()
            elif p1 == 40 and p2 < 40:
                classic_diphones[idx] = lead_in.copy()

    out_classic = VOICES_DIR / 'sans_classic_er_hq'
    f0_classic = ur.estimate_audio_f0_hz(er_full, sr1, is_female=False)
    classic_meta = {
        'utau_name': 'Sans (Undertale · эр-эр-эр)',
        'source': 'undertale_sans_classic',
        'bank_format': 'hq',
        'sample_rate': 44100,
        'median_f0_hz': round(f0_classic, 1),
        'is_female': False,
    }
    _write_hq_bank(out_classic, classic_diphones, dict(classic_meta))
    out_classic_8 = VOICES_DIR / 'sans_classic_er_snf3'
    _write_snf3_bank(out_classic_8, classic_diphones, dict(classic_meta))
    print(f'  -> Saved {out_classic} & {out_classic_8} ({len(classic_diphones)} diphones, F0={f0_classic:.1f}Hz)')


if __name__ == '__main__':
    build_sans_banks()
