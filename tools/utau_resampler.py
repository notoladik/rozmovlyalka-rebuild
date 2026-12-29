#!/usr/bin/env python3
"""
External UTAU Resampler Integration for Rozmovlyalka Studio TTS.

Allows running classic/modern UTAU resampler executables (moresampler, doppeltler64,
straycat-rs, fresamp14, TIPS, SpaceWorld, SillySampler, etc.) as an optional high-quality
pitch/prosody/timbre renderer on top of Rozmovlyalka diphone synthesis.

Protocol:
  resampler.exe <in.wav> <out.wav> <note> <velocity> <flags> <offset>
                <length_req> <consonant> <cutoff> <volume> <mod> <tempo> <pitchbend>
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import scipy.signal as signal

B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
NOTE_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')

# Known non-resampler utility executables to exclude from auto-discovery
_SKIP_EXES = {'presamp.exe', 'createdump.exe', 'wavesurfer.exe', 'openutau.exe', 'python.exe', 'pythonw.exe'}

# Preferred ordering for fast, reliable resamplers at the top of the GUI dropdown
_PREFERRED_ORDER = (
    'moresampler.exe',
    'doppeltler64.exe',
    'straycat-rs.exe',
    'fresamp14.exe',
    'tips.exe',
    'spaceworld_win64.exe',
    'sillysampler.exe',
    'macres_win64.exe',
    'f2resamp64.exe',
    'tn_fnds.exe',
    'hifisampler.exe',
)

DEFAULT_RESAMPLER_ROOTS = (
    Path(r'D:\Soft\OpenUtau-win-x64\Resamplers'),
    Path(r'C:\Program Files\OpenUtau\Resamplers'),
    Path(r'D:\Soft\UTAU\resamplers'),
)


def discover_resamplers(extra_roots: Optional[List[Path]] = None) -> List[Tuple[str, Path]]:
    """Finds installed UTAU resampler .exe binaries nearby (sorted with best ones first)."""
    roots = list(DEFAULT_RESAMPLER_ROOTS) + list(extra_roots or [])
    found: List[Tuple[str, Path]] = []
    seen = set()

    for base in roots:
        try:
            if not base.is_dir():
                continue
            scan_dirs = [base] + [c for c in sorted(base.iterdir()) if c.is_dir()]
            for d in scan_dirs:
                for exe in sorted(d.glob('*.exe')):
                    low = exe.name.lower()
                    if low in _SKIP_EXES:
                        continue
                    key = os.path.normcase(str(exe.resolve()))
                    if key not in seen:
                        seen.add(key)
                        found.append((exe.stem, exe))
        except OSError:
            continue

    def _rank(item: Tuple[str, Path]) -> Tuple[int, str]:
        low = item[1].name.lower()
        try:
            return (_PREFERRED_ORDER.index(low), low)
        except ValueError:
            return (999, low)

    found.sort(key=_rank)
    return found


def resolve_resampler_path(name_or_path: Optional[str]) -> Optional[str]:
    """Resolves either an explicit .exe path or a bare resampler name (e.g. 'moresampler')."""
    if not name_or_path:
        return None
    raw = str(name_or_path).strip().strip('"')
    if not raw:
        return None
    if os.path.isfile(raw):
        return os.path.abspath(raw)
    needle = raw.lower()
    if needle.endswith('.exe'):
        needle = needle[:-4]
    for stem, exe in discover_resamplers():
        if stem.lower() == needle or exe.name.lower() == raw.lower():
            return str(exe)
    return None


def hz_to_utau_note(hz: float) -> Tuple[str, float]:
    """
    Converts fundamental frequency (Hz) to (nearest_note_name, fractional_offset_cents).
    Example: 261.63 Hz -> ('C4', 0.0), 110.0 Hz -> ('A2', 0.0).
    """
    if hz <= 20.0:
        return 'C4', 0.0
    midi_f = 69.0 + 12.0 * math.log2(hz / 440.0)
    midi_i = int(round(midi_f))
    midi_i = max(24, min(96, midi_i))  # Clamp safely to C1..C7
    frac_cents = (midi_f - midi_i) * 100.0
    note = NOTE_NAMES[midi_i % 12]
    octave = (midi_i // 12) - 1
    return f'{note}{octave}', frac_cents


def estimate_audio_f0_hz(audio: np.ndarray, sample_rate: int, is_female: bool) -> float:
    """Robust median F0 estimator across voiced frames of an audio clip."""
    f_min, f_max = (145.0, 400.0) if is_female else (75.0, 240.0)
    min_lag = max(10, int(sample_rate / f_max))
    max_lag = int(sample_rate / f_min)
    win = max(max_lag * 2 + 16, int(sample_rate * 0.036))
    hop = max(1, win // 2)
    if len(audio) < win:
        return 250.0 if is_female else 145.0

    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        return 250.0 if is_female else 145.0

    freqs: List[float] = []
    nfft = 1 << int(math.ceil(math.log2(2 * win)))
    for pos in range(0, len(audio) - win + 1, hop):
        fr = audio[pos:pos + win]
        rms = float(np.sqrt(np.mean(fr * fr)))
        if rms < peak * 0.14:
            continue
        x = fr - float(np.mean(fr))
        denom = float(np.dot(x, x))
        if denom < 1e-6:
            continue
        sp = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(sp * np.conj(sp), n=nfft)[:max_lag + 1]
        nac = ac[min_lag:max_lag + 1] / denom
        gmax = float(np.max(nac))
        if gmax < 0.42:
            continue
        # Favor first strong peak >= 88% of global max to prevent octave-down error
        lag = min_lag + int(np.argmax(nac))
        for i in range(1, len(nac) - 1):
            if nac[i] >= gmax * 0.88 and nac[i] >= nac[i - 1] and nac[i] >= nac[i + 1]:
                lag = min_lag + i
                break
        freqs.append(sample_rate / float(lag))

    if not freqs:
        return 250.0 if is_female else 145.0
    return float(np.median(freqs))


def encode_utau_pitchbend(st_curve: np.ndarray, sample_rate: int,
                          base_offset_cents: float = 0.0, tempo: float = 120.0) -> str:
    """
    Encodes a sample-rate semitone contour `st_curve` into standard UTAU 12-bit signed
    base64 RLE pitchbend string (5 ticks @ 480 PPQ = 60 / (tempo * 96) seconds per step).
    """
    if len(st_curve) == 0:
        return 'AA'
    dur_s = len(st_curve) / float(sample_rate)
    step_s = 60.0 / (tempo * 96.0)  # ~5.208 ms at 120 BPM
    n_pts = max(2, int(math.ceil(dur_s / step_s)) + 1)
    sample_idx = np.linspace(0, len(st_curve) - 1, n_pts)
    st_ds = np.interp(sample_idx, np.arange(len(st_curve)), st_curve)
    cents = np.clip(np.round(st_ds * 100.0 + base_offset_cents), -2048, 2047).astype(np.int32)

    pairs: List[str] = []
    for c in cents:
        u = int(c) & 0xFFF
        pairs.append(B64_CHARS[(u >> 6) & 63] + B64_CHARS[u & 63])

    # Standard UTAU RLE compression (#count# for >= 2 identical consecutive pairs)
    out: List[str] = []
    i = 0
    m = len(pairs)
    while i < m:
        p = pairs[i]
        j = i + 1
        while j < m and pairs[j] == p:
            j += 1
        run = j - i
        if run >= 2:
            out.append(f'{p}#{run}#')
        else:
            out.append(p)
        i = j
    return ''.join(out)


def _split_into_chunks(audio: np.ndarray, sample_rate: int,
                       min_silence_ms: float = 95.0, max_chunk_s: float = 4.5) -> List[Tuple[int, int]]:
    """
    Splits a phrase into natural speech chunks on low-energy silence pauses so the UTAU
    resampler runs cleanly on each clause in parallel without altering silent pauses.
    """
    n = len(audio)
    if n < int(sample_rate * 0.15):
        return [(0, n)]

    win = max(64, int(sample_rate * 0.015))
    hop = max(32, int(sample_rate * 0.010))
    n_fr = max(1, 1 + (n - win) // hop)
    rms = np.array([
        float(np.sqrt(np.mean(audio[i * hop:i * hop + win] ** 2)))
        for i in range(n_fr)
    ], dtype=np.float32)

    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    if peak_rms < 1e-4:
        return []
    thresh = max(0.0025, peak_rms * 0.04)
    active = rms >= thresh

    # Merge short dips (< min_silence_ms) inside a clause
    min_gap_fr = max(2, int(round(min_silence_ms / 10.0)))
    chunks: List[Tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    gap = 0
    last_active = 0
    for i, act in enumerate(active):
        if act:
            if not in_seg:
                seg_s = i
                in_seg = True
            last_active = i
            gap = 0
        elif in_seg:
            gap += 1
            if gap >= min_gap_fr:
                chunks.append((seg_s * hop, min(n, last_active * hop + win)))
                in_seg = False
                gap = 0
    if in_seg:
        chunks.append((seg_s * hop, min(n, last_active * hop + win)))

    if not chunks:
        return [(0, n)]

    # Expand each chunk slightly (+12 ms margin) without overlapping neighbors, and split if > max_chunk_s
    pad = int(sample_rate * 0.012)
    max_s = int(sample_rate * max_chunk_s)
    final: List[Tuple[int, int]] = []
    for idx, (s0, s1) in enumerate(chunks):
        lo = max(0 if idx == 0 else chunks[idx - 1][1], s0 - pad)
        hi = min(n if idx + 1 == len(chunks) else chunks[idx + 1][0], s1 + pad)
        if hi - lo <= int(sample_rate * 0.06):
            continue
        pos = lo
        while pos < hi:
            end = min(hi, pos + max_s)
            if hi - end < int(sample_rate * 0.35):
                end = hi
            final.append((pos, end))
            pos = end
    return final


def _render_single_chunk(chunk_audio: np.ndarray, st_chunk: np.ndarray, sample_rate: int,
                         resampler_exe: str, note: str, base_offset_cents: float,
                         flags: str, work_dir: str, idx: int, timeout_s: float = 30.0) -> Optional[np.ndarray]:
    """Invokes an external UTAU resampler .exe on one speech chunk and returns aligned float32 audio."""
    # UTAU resamplers expect 44.1 kHz 16-bit mono WAV
    work_sr = 44100
    if sample_rate != work_sr:
        g = math.gcd(work_sr, sample_rate)
        in_44 = signal.resample_poly(chunk_audio, work_sr // g, sample_rate // g).astype(np.float32)
        st_44 = np.interp(
            np.linspace(0, len(st_chunk) - 1, len(in_44)),
            np.arange(len(st_chunk)),
            st_chunk,
        ).astype(np.float32)
    else:
        in_44 = chunk_audio.astype(np.float32)
        st_44 = st_chunk.astype(np.float32)

    orig_len_44 = len(in_44)
    pad_s = int(work_sr * 0.030)  # 30 ms clean silence guard before & after
    in_padded = np.concatenate([
        np.zeros(pad_s, dtype=np.float32),
        in_44,
        np.zeros(pad_s, dtype=np.float32),
    ])
    st_padded = np.concatenate([
        np.full(pad_s, float(st_44[0]) if len(st_44) else 0.0, dtype=np.float32),
        st_44,
        np.full(pad_s, float(st_44[-1]) if len(st_44) else 0.0, dtype=np.float32),
    ])

    in_wav = os.path.join(work_dir, f'in_{idx:03d}.wav')
    out_wav = os.path.join(work_dir, f'out_{idx:03d}.wav')

    in_peak = float(np.max(np.abs(in_padded)))
    norm_gain = (0.85 / in_peak) if in_peak > 1e-4 else 1.0
    pcm16 = np.clip(in_padded * norm_gain * 32767.0, -32767, 32767).astype('<i2')
    with wave.open(in_wav, 'wb') as wf:
        wf.setparams((1, 2, work_sr, 0, 'NONE', 'not compressed'))
        wf.writeframes(pcm16.tobytes())

    dur_ms = len(in_padded) * 1000.0 / float(work_sr)
    # Round length_req up to standard UTAU 50 ms step; keep the entire speech body inside
    # the unstretched consonant zone while leaving ~22 ms of our trailing 30 ms silence pad
    # as stretch tail so strict resamplers (fresamp14, tn_fnds) never raise "Not enough samples".
    length_req = int(math.ceil(dur_ms / 50.0) * 50)
    consonant_ms = max(10, int(dur_ms - 22.0))
    pb = encode_utau_pitchbend(st_padded, work_sr, base_offset_cents=base_offset_cents, tempo=120.0)
    clean_flags = (flags or '').strip()

    cmd = [
        resampler_exe,
        in_wav,
        out_wav,
        note,
        '100',
        clean_flags,
        '0',
        str(length_req),
        str(consonant_ms),
        '0',
        '100',
        '0',
        '!120',
        pb,
    ]

    creationflags = 0x08000000 if os.name == 'nt' else 0  # CREATE_NO_WINDOW (no flashing console!)
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            cwd=os.path.dirname(os.path.abspath(resampler_exe)),
            creationflags=creationflags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 100:
        return None

    try:
        with wave.open(out_wav, 'rb') as wf:
            osr = wf.getframerate()
            och = wf.getnchannels()
            osw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
    except (OSError, wave.Error):
        return None

    if osw == 2:
        arr = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    elif osw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif osw == 4:
        arr = np.frombuffer(raw, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        return None
    if och > 1:
        arr = arr.reshape(-1, och).mean(axis=1)
    if osr != work_sr and len(arr) > 8:
        g = math.gcd(work_sr, osr)
        arr = signal.resample_poly(arr, work_sr // g, osr // g).astype(np.float32)

    # Strip our 30 ms pre-pad and match exact original chunk length
    if len(arr) >= pad_s + orig_len_44:
        trimmed = arr[pad_s:pad_s + orig_len_44]
    elif len(arr) > pad_s:
        trimmed = np.pad(arr[pad_s:], (0, orig_len_44 - (len(arr) - pad_s)))
    else:
        return None

    # Undo normalization gain and gently match input RMS so chunks stay balanced
    trimmed = trimmed / max(norm_gain, 1e-4)
    in_rms = float(np.sqrt(np.mean(in_44 * in_44)))
    out_rms = float(np.sqrt(np.mean(trimmed * trimmed)))
    if in_rms > 1e-4 and out_rms > 1e-4:
        gain = float(np.clip(in_rms / out_rms, 0.45, 2.2))
        trimmed = trimmed * gain

    if sample_rate != work_sr:
        g = math.gcd(sample_rate, work_sr)
        trimmed = signal.resample_poly(trimmed, sample_rate // g, work_sr // g).astype(np.float32)
        if len(trimmed) > len(chunk_audio):
            trimmed = trimmed[:len(chunk_audio)]
        elif len(trimmed) < len(chunk_audio):
            trimmed = np.pad(trimmed, (0, len(chunk_audio) - len(trimmed)))

    return trimmed.astype(np.float32)


def render_with_utau_resampler(
    audio: np.ndarray,
    sample_rate: int,
    st_curve: Optional[np.ndarray],
    resampler_exe: str,
    flags: str = '',
    is_female: bool = False,
    base_f0_hz: Optional[float] = None,
    pitch_shift_st: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """
    Renders speech clauses through an external UTAU resampler .exe in parallel, applying
    the continuous semitone prosody contour `st_curve` + UTAU `flags` (e.g. 'g-5 bre20').
    Returns (processed_audio, chunks_rendered_count).
    """
    if not resampler_exe or not os.path.isfile(resampler_exe):
        raise ValueError(f'UTAU resampler not found: {resampler_exe}')
    if len(audio) < 256:
        return audio.copy(), 0

    if st_curve is None or len(st_curve) != len(audio):
        eff_st = np.full(len(audio), float(pitch_shift_st), dtype=np.float32)
    else:
        eff_st = (st_curve.astype(np.float32) + float(pitch_shift_st)).astype(np.float32)

    est_f0 = float(base_f0_hz) if (base_f0_hz and base_f0_hz > 50.0) else estimate_audio_f0_hz(audio, sample_rate, is_female)
    note, frac_cents = hz_to_utau_note(est_f0)

    chunks = _split_into_chunks(audio, sample_rate)
    if not chunks:
        return audio.copy(), 0

    out = audio.astype(np.float32).copy()
    rendered_ok = 0

    with tempfile.TemporaryDirectory(prefix='rozm_utau_resamp_') as work_dir:
        max_workers = min(4, len(chunks))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                (s0, s1, pool.submit(
                    _render_single_chunk,
                    audio[s0:s1], eff_st[s0:s1], sample_rate,
                    resampler_exe, note, frac_cents, flags, work_dir, idx,
                ))
                for idx, (s0, s1) in enumerate(chunks)
            ]
            for s0, s1, fut in futs:
                res = fut.result()
                if res is None or len(res) != (s1 - s0):
                    continue
                rendered_ok += 1
                # Smooth 8 ms Hann edge blend into silence boundaries
                fade = min(int(sample_rate * 0.008), len(res) // 4)
                if fade > 2:
                    w_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    w_out = 1.0 - w_in
                    res[:fade] = out[s0:s0 + fade] * w_out + res[:fade] * w_in
                    res[-fade:] = res[-fade:] * w_out + out[s1 - fade:s1] * w_in
                out[s0:s1] = res

    return out, rendered_ok
