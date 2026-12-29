#!/usr/bin/env python3
"""
Prosody & Intonation Engine for Rozmovlyalka Studio TTS.

Provides:
  - Punctuation-aware pause durations and pre-boundary final lengthening
  - Clause-level Russian/Ukrainian F0 intonation contours (simplified IK-1..IK-3)
    driven by automatic stress marks and punctuation (., ,, ;, :, —, ?, !, ..., ?!)
  - Smooth amplitude emphasis & declination envelope
  - Island-based Epoch-Tracked TD-PSOLA pitch shifting at 44.1 kHz
    (leaves unvoiced consonants untouched so sibilants/stops stay crisp)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.signal as signal


VOWEL_IDS = {0, 1, 2, 3, 4, 5, 14, 19, 22, 28, 33, 39}
STRESSED_VOWEL_IDS = {0, 1, 2, 3, 4, 5}
# Sonorants carry smooth voicing across consonant-vowel transitions inside a syllable
SONORANT_IDS = {8, 9, 10, 23, 25, 26, 27}  # л', н', р', й, л, м, н
PAUSE_IDS = {40, 41}

# Target silence duration (ms) for internal boundaries between clauses/words
PAUSE_TARGET_MS: Dict[str, float] = {
    'space': 0.0,
    'comma': 180.0,        # , ;
    'dash': 280.0,         # : — –
    'period': 420.0,       # .
    'question': 440.0,     # ?
    'exclamation': 450.0,  # !
    'combo': 480.0,        # ?! / !?
    'ellipsis': 700.0,     # ... / …
    'smile': 360.0,        # ) / :)
    'smile_strong': 400.0, # )) / )))
    'sad': 520.0,          # ( / :(
    'sad_strong': 620.0,   # (( / (((
    'tilde': 440.0,        # ~
    'tilde_strong': 520.0, # ~~ / ~~~
}

# Pre-boundary final vowel lengthening (ms) in natural mode
FINAL_LENGTHEN_MS: Dict[str, float] = {
    'space': 0.0,
    'comma': 35.0,
    'dash': 35.0,
    'period': 45.0,
    'question': 30.0,
    'exclamation': 40.0,
    'combo': 40.0,
    'ellipsis': 95.0,
    'smile': 55.0,
    'smile_strong': 75.0,
    'sad': 115.0,
    'sad_strong': 160.0,
    'tilde': 160.0,
    'tilde_strong': 235.0,
}

# Clause kinds where pre-boundary lengthening should apply to the LAST vowel
# of the clause even when the final word ends in a consonant ('привет~', 'эхх(((', 'привет)))')
EMOTIONAL_LENGTHEN_KINDS = {
    'ellipsis', 'smile', 'smile_strong', 'sad', 'sad_strong', 'tilde', 'tilde_strong',
}

PROSODY_PRESETS: Dict[str, Dict[str, float]] = {
    'off': {
        'pitch_scale': 0.0,
        'gain_scale': 0.0,
        'pause_scale': 0.0,
        'lengthen_scale': 0.0,
    },
    'natural': {
        'pitch_scale': 1.0,
        'gain_scale': 1.0,
        'pause_scale': 1.0,
        'lengthen_scale': 1.0,
    },
    'expressive': {
        'pitch_scale': 1.42,
        'gain_scale': 1.35,
        'pause_scale': 1.12,
        'lengthen_scale': 1.25,
    },
}


@dataclass
class SegmentSpan:
    """Exact sample span of one diphone slice inside the concatenated waveform."""
    start: int
    end: int
    p1: int
    p2: int
    clause_id: int
    is_voiced_core: bool = False
    vowel_start: Optional[int] = None
    vowel_end: Optional[int] = None
    vowel_id: Optional[int] = None


@dataclass
class VowelEvent:
    """A single vowel occurrence inside a clause, derived from diphone spans."""
    start: int
    end: int
    phoneme_id: int
    stressed: bool
    clause_id: int
    is_nuclear: bool = False
    pos_in_clause: float = 0.0  # 0..1 relative to clause voiced span


@dataclass
class ClauseInfo:
    clause_id: int
    kind: str  # 'period', 'question', 'exclamation', 'comma', 'dash', 'ellipsis', 'combo'
    start: int
    end: int


def _estimate_island_period(x: np.ndarray, sample_rate: int, is_female: bool) -> Tuple[int, float]:
    """
    Robust median pitch period (in samples) for a voiced island using normalized
    autocorrelation over overlapping frames. Returns (T_samples, clarity).
    """
    f_min, f_max = (145.0, 390.0) if is_female else (80.0, 240.0)
    min_lag = max(8, int(sample_rate / f_max))
    max_lag = int(sample_rate / f_min)
    default_t = int(round(sample_rate / (250.0 if is_female else 156.0)))

    win = max(max_lag * 2 + 16, int(sample_rate * 0.032))
    hop = max(1, win // 3)
    if len(x) < max_lag + 16:
        return default_t, 0.0

    if len(x) < win:
        frames = [x]
    else:
        frames = [x[i:i + win] for i in range(0, len(x) - win + 1, hop)]

    periods: List[int] = []
    clarities: List[float] = []

    for fr in frames:
        energy = float(np.sqrt(np.mean(fr * fr)))
        if energy < 0.025:
            continue
        fr0 = fr - np.mean(fr)
        denom = float(np.dot(fr0, fr0))
        if denom < 1e-8:
            continue
        hi = min(max_lag, len(fr0) - 2)
        if min_lag >= hi:
            continue
        # FFT-based autocorrelation is much faster at 44.1 kHz
        nfft = 1 << int(np.ceil(np.log2(2 * len(fr0))))
        spec = np.fft.rfft(fr0, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:hi + 1]
        nac = ac[min_lag:hi + 1] / denom
        rel_idx = int(np.argmax(nac))
        peak = float(nac[rel_idx])
        if peak >= 0.32:
            lag = min_lag + rel_idx
            # Parabolic refinement for sub-sample accuracy
            if 0 < rel_idx < len(nac) - 1:
                a, b, c = float(nac[rel_idx - 1]), float(nac[rel_idx]), float(nac[rel_idx + 1])
                d = a - 2.0 * b + c
                if abs(d) > 1e-8:
                    lag += 0.5 * (a - c) / d
            periods.append(int(round(lag)))
            clarities.append(peak)

    if not periods:
        return default_t, 0.0

    med_t = int(round(float(np.median(periods))))
    med_t = max(min_lag, min(max_lag, med_t))
    return med_t, float(np.median(clarities))


def _detect_pitch_marks(x: np.ndarray, t0: int) -> List[int]:
    """
    Epoch/peak-locked pitch marks spaced near t0 (constrained to avoid octave jumps).
    Picks dominant polarity (+ or -) so marks consistently lock to glottal pulses.
    """
    n = len(x)
    if n < 2 * t0:
        return []

    # Mild lowpass around glottal fundamental + lower harmonics stabilizes pulse peaks
    # Use simple moving average / envelope weighting to pick polarity robustly
    pos_energy = float(np.mean(np.maximum(x, 0.0) ** 2))
    neg_energy = float(np.mean(np.maximum(-x, 0.0) ** 2))
    sig = x if pos_energy >= neg_energy else -x

    marks: List[int] = []
    # Anchor first mark near the start peak
    first_end = min(n - 1, int(t0 * 1.25))
    first = int(np.argmax(sig[:first_end])) if first_end > 2 else 0
    marks.append(first)

    lo_off = max(6, int(round(t0 * 0.78)))
    hi_off = max(lo_off + 2, int(round(t0 * 1.26)))
    cur = first

    while cur + lo_off < n - 2:
        ws = cur + lo_off
        we = min(n - 1, cur + hi_off)
        if we <= ws + 1:
            break
        # Mild Gaussian preference centered on cur + t0 prevents drift into noise
        idxs = np.arange(ws, we)
        center = cur + t0
        sigma = max(4.0, t0 * 0.28)
        weight = np.exp(-0.5 * ((idxs - center) / sigma) ** 2)
        seg = sig[ws:we] * (0.65 + 0.35 * weight)
        nxt = ws + int(np.argmax(seg))
        marks.append(nxt)
        cur = nxt

    return marks


def _td_psola_pitch_contour(x: np.ndarray, ratio_curve: np.ndarray,
                            sample_rate: int, is_female: bool,
                            blend_left: bool = True,
                            blend_right: bool = True,
                            min_ratio: float = 0.72,
                            max_ratio: float = 1.55) -> np.ndarray:
    """
    Pitch-shifts a voiced island using Epoch-Tracked TD-PSOLA while preserving duration.
    ratio_curve[i] = target_F0(i) / source_F0(i) (e.g. >1.0 raises pitch).
    """
    n = len(x)
    if n < 256:
        return x

    max_dev = float(np.max(np.abs(ratio_curve - 1.0)))
    if max_dev < 0.008:
        return x

    t0, clarity = _estimate_island_period(x, sample_rate, is_female)
    if clarity < 0.28:
        return x

    marks = _detect_pitch_marks(x, t0)
    if len(marks) < 3:
        return x

    marks_arr = np.array(marks, dtype=np.int32)
    out = np.zeros(n, dtype=np.float32)
    norm = np.zeros(n, dtype=np.float32)

    # Pre-build synthesis pitch marks advancing by local target period T_syn = T_src / ratio
    syn_pos = float(marks[0])
    # Preserve leading unshifted margin
    if marks[0] > 0:
        lead = marks[0]
        out[:lead] = x[:lead]
        norm[:lead] = 1.0

    # Clamp ratio gently so formants stay natural (singing overrides min/max_ratio)
    r_safe = np.clip(ratio_curve, min_ratio, max_ratio)

    while syn_pos < n - 1:
        ip = int(np.clip(round(syn_pos), 0, n - 1))
        ratio = float(r_safe[ip])

        # Find nearest analysis pitch mark
        idx = int(np.searchsorted(marks_arr, ip))
        if idx <= 0:
            m_idx = 0
        elif idx >= len(marks_arr):
            m_idx = len(marks_arr) - 1
        else:
            if abs(marks_arr[idx] - ip) < abs(marks_arr[idx - 1] - ip):
                m_idx = idx
            else:
                m_idx = idx - 1

        center = int(marks_arr[m_idx])
        # Local analysis period
        if 0 < m_idx < len(marks_arr) - 1:
            t_left = center - int(marks_arr[m_idx - 1])
            t_right = int(marks_arr[m_idx + 1]) - center
            t_local = 0.5 * (t_left + t_right)
        elif m_idx == 0:
            t_local = float(int(marks_arr[1]) - center)
        else:
            t_local = float(center - int(marks_arr[-2]))
        t_local = float(np.clip(t_local, 0.65 * t0, 1.45 * t0))

        half = max(8, int(round(t_local)))
        win_len = 2 * half + 1
        hann = np.hanning(win_len).astype(np.float32)

        # Extract grain centered on analysis mark
        a_start = center - half
        a_end = center + half + 1
        s_start = ip - half
        s_end = ip + half + 1

        # Compute valid overlapping slice inside [0, n)
        g_l = max(0, -a_start, -s_start)
        g_r = win_len - max(0, a_end - n, s_end - n)
        if g_r > g_l + 2:
            grain = x[a_start + g_l:a_start + g_r] * hann[g_l:g_r]
            w_seg = hann[g_l:g_r]
            out[s_start + g_l:s_start + g_r] += grain
            norm[s_start + g_l:s_start + g_r] += w_seg

        # Synthesis step advances by local target period (shorter period => higher pitch)
        t_syn = t_local / ratio
        t_syn = float(np.clip(t_syn, 0.55 * t0, 1.55 * t0))
        syn_pos += t_syn

    # Fill uncovered gaps safely and normalize overlap-add window energy
    mask = norm > 0.08
    result = x.copy()
    result[mask] = out[mask] / norm[mask]

    # Soft Hann crossfade at consonant boundaries to guarantee click-free reinsertion.
    # Skip edge blend against silence/pause so final vowels never snap back to native F0.
    fade_len = min(int(sample_rate * 0.010), n // 5)
    if fade_len > 4:
        alpha = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        if blend_left:
            result[:fade_len] = x[:fade_len] * (1.0 - alpha) + result[:fade_len] * alpha
        if blend_right:
            result[-fade_len:] = result[-fade_len:] * (1.0 - alpha) + x[-fade_len:] * alpha

    return result


def _extract_vowels_and_islands(
    spans: List[SegmentSpan],
    clauses: Dict[int, ClauseInfo],
    scale: float,
) -> Tuple[List[VowelEvent], List[Tuple[int, int, bool, bool]]]:
    """
    Converts diphone segment spans (already scaled to target sample_rate) into:
      1. Discrete VowelEvent list (merging adjacent half-vowels across C->V and V->C)
      2. Contiguous voiced island intervals (start, end, blend_left, blend_right)
         eligible for TD-PSOLA
    """
    vowels: List[VowelEvent] = []
    cur_v: Optional[VowelEvent] = None

    for sp in spans:
        if sp.end <= sp.start:
            continue
        p1, p2 = sp.p1, sp.p2
        s = int(round(sp.start * scale))
        e = int(round(sp.end * scale))
        dur = e - s
        if dur < 16:
            continue

        # Approximate vowel region inside each diphone slice
        if p1 in VOWEL_IDS and p2 in VOWEL_IDS:
            mid = s + dur // 2
            pieces = [(s, mid, p1), (mid, e, p2)]
        elif p1 in VOWEL_IDS:
            ve = e if p2 in PAUSE_IDS else (s + int(dur * 0.56))
            pieces = [(s, ve, p1)]
        elif p2 in VOWEL_IDS:
            vs = s if p1 in PAUSE_IDS else (s + int(dur * 0.46))
            pieces = [(vs, e, p2)]
        else:
            pieces = []

        for vs, ve, vid in pieces:
            if ve <= vs + 16:
                continue
            stressed = vid in STRESSED_VOWEL_IDS
            if cur_v is not None and cur_v.clause_id == sp.clause_id and cur_v.phoneme_id == vid and vs <= cur_v.end + int(0.025 * 44100 * (scale / 4.0)):
                cur_v.end = max(cur_v.end, ve)
                cur_v.stressed = cur_v.stressed or stressed
            else:
                if cur_v is not None:
                    vowels.append(cur_v)
                cur_v = VowelEvent(
                    start=vs,
                    end=ve,
                    phoneme_id=vid,
                    stressed=stressed,
                    clause_id=sp.clause_id,
                )

    if cur_v is not None:
        vowels.append(cur_v)

    # Identify nuclear (last stressed, or last vowel if none stressed) per clause
    by_clause: Dict[int, List[VowelEvent]] = {}
    for v in vowels:
        by_clause.setdefault(v.clause_id, []).append(v)

    for cid, cv in by_clause.items():
        if not cv:
            continue
        c_start = cv[0].start
        c_end = max(cv[-1].end, c_start + 1)
        for v in cv:
            mid = 0.5 * (v.start + v.end)
            v.pos_in_clause = float(np.clip((mid - c_start) / (c_end - c_start), 0.0, 1.0))

        stressed_list = [v for v in cv if v.stressed]
        if stressed_list:
            stressed_list[-1].is_nuclear = True
        else:
            cv[-1].is_nuclear = True

    # Build contiguous voiced islands (vowels + sonorants linking them)
    # Track whether left/right edge borders a consonant (needs blend) vs pause (no blend)
    raw_islands: List[Tuple[int, int, bool, bool]] = []
    for sp in spans:
        if sp.end <= sp.start:
            continue
        p1, p2 = sp.p1, sp.p2
        s = int(round(sp.start * scale))
        e = int(round(sp.end * scale))
        dur = e - s
        if dur < 16:
            continue

        p1_v = (p1 in VOWEL_IDS)
        p2_v = (p2 in VOWEL_IDS)
        p1_s = (p1 in SONORANT_IDS)
        p2_s = (p2 in SONORANT_IDS)

        seg_s = seg_e = None
        bl_l = bl_r = True
        if (p1_v or p1_s) and (p2_v or p2_s):
            seg_s, seg_e = s, e
            bl_l = bl_r = False
        elif p1_v or p1_s:
            if p2 in PAUSE_IDS:
                # Full release into silence: keep entire vowel tail shifted smoothly
                seg_s, seg_e = s, e
                bl_l, bl_r = False, False
            else:
                frac = 0.58 if p1_v else 0.45
                seg_s, seg_e = s, s + int(dur * frac)
                bl_l, bl_r = False, True
        elif p2_v or p2_s:
            if p1 in PAUSE_IDS:
                seg_s, seg_e = s, e
                bl_l, bl_r = False, False
            else:
                frac = 0.44 if p2_v else 0.55
                seg_s, seg_e = s + int(dur * frac), e
                bl_l, bl_r = True, False

        if seg_s is not None and seg_e is not None and seg_e > seg_s + 24:
            if raw_islands and seg_s <= raw_islands[-1][1] + int(0.015 * 44100 * (scale / 4.0)):
                prev_s, prev_e, prev_bl_l, _ = raw_islands[-1]
                raw_islands[-1] = (prev_s, max(prev_e, seg_e), prev_bl_l, bl_r)
            else:
                raw_islands.append((seg_s, seg_e, bl_l, bl_r))

    return vowels, raw_islands


def _build_contours(
    total_len: int,
    sample_rate: int,
    vowels: List[VowelEvent],
    clauses: Dict[int, ClauseInfo],
    scale: float,
    pitch_scale: float,
    gain_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs smooth sample-level pitch (semitones) and gain (dB) contours
    from clause punctuation types and vowel stress events.
    """
    st_pts_t: List[float] = [0.0]
    st_pts_v: List[float] = [0.0]

    db_pts_t: List[float] = [0.0]
    db_pts_v: List[float] = [0.0]

    by_clause: Dict[int, List[VowelEvent]] = {}
    for v in vowels:
        by_clause.setdefault(v.clause_id, []).append(v)

    for cid in sorted(by_clause.keys()):
        cv = by_clause[cid]
        if not cv:
            continue
        cinfo = clauses.get(cid)
        kind = cinfo.kind if cinfo else 'period'

        # Base clause declination line (start_st -> end_st)
        if kind == 'question':
            decl_start, decl_end = 0.4, -0.3
        elif kind == 'comma':
            decl_start, decl_end = 0.9, -0.3
        elif kind == 'dash':
            decl_start, decl_end = 0.8, 0.1
        elif kind == 'exclamation':
            decl_start, decl_end = 1.6, -1.2
        elif kind == 'combo':
            decl_start, decl_end = 1.2, 0.4
        elif kind == 'ellipsis':
            decl_start, decl_end = 0.4, -0.9
        elif kind == 'smile':
            decl_start, decl_end = 1.2, 0.7
        elif kind == 'smile_strong':
            decl_start, decl_end = 1.7, 1.2
        elif kind == 'sad':
            decl_start, decl_end = -0.3, -2.3
        elif kind == 'sad_strong':
            decl_start, decl_end = -0.8, -3.2
        elif kind == 'tilde':
            decl_start, decl_end = 0.9, 0.4
        elif kind == 'tilde_strong':
            decl_start, decl_end = 1.2, 0.6
        else:  # period
            decl_start, decl_end = 1.2, -1.6

        nuc_idx = next((idx for idx, v in enumerate(cv) if v.is_nuclear), len(cv) - 1)
        has_post_nuclear = (nuc_idx < len(cv) - 1)

        # Anchor slightly before clause start
        c_first = max(0, cv[0].start - int(0.02 * sample_rate))
        st_pts_t.append(float(c_first))
        st_pts_v.append(decl_start * pitch_scale)
        db_pts_t.append(float(c_first))
        if kind in ('exclamation', 'combo', 'smile_strong'):
            init_db = 0.7
        elif kind == 'smile':
            init_db = 0.4
        elif kind == 'sad':
            init_db = -0.4
        elif kind == 'sad_strong':
            init_db = -0.8
        else:
            init_db = 0.0
        db_pts_v.append(init_db * gain_scale)

        non_nuc_count = 0
        for idx, v in enumerate(cv):
            v_start = float(v.start)
            v_end = float(v.end)
            v_mid = 0.5 * (v_start + v_end)
            base_st = decl_start + (decl_end - decl_start) * v.pos_in_clause
            base_db = init_db

            if idx < nuc_idx:
                if v.stressed:
                    # Mild downstepping accent on pre-nuclear stressed vowels
                    peak = max(0.85, 1.75 - 0.18 * non_nuc_count)
                    non_nuc_count += 1
                    st_pts_t.extend([v_start, v_mid, v_end])
                    st_pts_v.extend([
                        (base_st - 0.15) * pitch_scale,
                        (base_st + peak) * pitch_scale,
                        (base_st + 0.15) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([
                        base_db * gain_scale,
                        (base_db + 1.15) * gain_scale,
                        base_db * gain_scale,
                    ])
                else:
                    st_pts_t.append(v_mid)
                    st_pts_v.append(base_st * pitch_scale)
                    db_pts_t.append(v_mid)
                    db_pts_v.append(base_db * gain_scale)

            elif idx == nuc_idx:
                # Nuclear pitch accent — defines clause modality
                if kind == 'question':
                    # IK-3: strong rising peak on the nuclear stressed vowel
                    if has_post_nuclear:
                        st_pts_t.extend([v_start, v_start + 0.65 * (v_end - v_start), v_end])
                        st_pts_v.extend([
                            (base_st + 0.1) * pitch_scale,
                            (base_st + 5.2) * pitch_scale,
                            (base_st + 4.4) * pitch_scale,
                        ])
                    else:
                        st_pts_t.extend([v_start, v_start + 0.45 * (v_end - v_start), v_end])
                        st_pts_v.extend([
                            (base_st - 0.2) * pitch_scale,
                            (base_st + 2.8) * pitch_scale,
                            (base_st + 5.4) * pitch_scale,
                        ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db + 1.4) * gain_scale, (base_db + 0.8) * gain_scale])

                elif kind == 'combo':  # ?! / !?
                    st_pts_t.extend([v_start, v_start + 0.60 * (v_end - v_start), v_end])
                    st_pts_v.extend([
                        (base_st + 0.3) * pitch_scale,
                        (base_st + 5.8) * pitch_scale,
                        (base_st + 6.0 if not has_post_nuclear else base_st + 4.8) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db + 1.9) * gain_scale, (base_db + 1.0) * gain_scale])

                elif kind == 'comma':
                    # Continuation tone: gentle rise & hold
                    st_pts_t.extend([v_start, v_start + 0.6 * (v_end - v_start), v_end])
                    st_pts_v.extend([
                        (base_st - 0.1) * pitch_scale,
                        (base_st + 2.1) * pitch_scale,
                        (base_st + 2.2 if not has_post_nuclear else base_st + 1.8) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db + 0.9) * gain_scale, (base_db + 0.2) * gain_scale])

                elif kind == 'dash':
                    # Anticipatory slight rise / sustained level
                    st_pts_t.extend([v_start, v_mid, v_end])
                    st_pts_v.extend([
                        (base_st + 0.1) * pitch_scale,
                        (base_st + 1.6) * pitch_scale,
                        (base_st + 1.2) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db + 1.0) * gain_scale, base_db * gain_scale])

                elif kind == 'exclamation':
                    # High energetic peak then firm drop
                    st_pts_t.extend([v_start, v_start + 0.35 * (v_end - v_start), v_end])
                    st_pts_v.extend([
                        (base_st + 1.2) * pitch_scale,
                        (base_st + 3.6) * pitch_scale,
                        (base_st + 0.2 if has_post_nuclear else base_st - 1.2) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db + 1.9) * gain_scale, (base_db + 0.4) * gain_scale])

                elif kind == 'ellipsis':
                    # Soft suspended slight drop
                    st_pts_t.extend([v_start, v_mid, v_end])
                    st_pts_v.extend([
                        (base_st + 0.3) * pitch_scale,
                        (base_st - 0.3) * pitch_scale,
                        (base_st - 0.9) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db - 0.4) * gain_scale, (base_db - 2.6) * gain_scale])

                elif kind in ('smile', 'smile_strong'):
                    # Warm upbeat smile contour: cheerful lift that stays bright at the end
                    boost = 1.35 if kind == 'smile_strong' else 1.0
                    if has_post_nuclear:
                        st_pts_t.extend([v_start, v_start + 0.45 * (v_end - v_start), v_end])
                        st_pts_v.extend([
                            (base_st + 0.3) * pitch_scale,
                            (base_st + 2.2 * boost) * pitch_scale,
                            (base_st + 1.5 * boost) * pitch_scale,
                        ])
                    else:
                        # Cheerful scoop upward into a bright smile finish
                        st_pts_t.extend([v_start, v_start + 0.38 * (v_end - v_start), v_start + 0.78 * (v_end - v_start), v_end])
                        st_pts_v.extend([
                            (base_st + 0.0) * pitch_scale,
                            (base_st + 1.1 * boost) * pitch_scale,
                            (base_st + 2.7 * boost) * pitch_scale,
                            (base_st + 2.4 * boost) * pitch_scale,
                        ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([
                        (base_db + 0.3) * gain_scale,
                        (base_db + 1.2 * boost) * gain_scale,
                        (base_db + 0.7 * boost) * gain_scale,
                    ])

                elif kind in ('sad', 'sad_strong'):
                    # Drooping sigh contour: slow melancholy glide downward + fading volume
                    drop = 1.35 if kind == 'sad_strong' else 1.0
                    st_pts_t.extend([v_start, v_start + 0.35 * (v_end - v_start), v_start + 0.75 * (v_end - v_start), v_end])
                    st_pts_v.extend([
                        (base_st + 0.2) * pitch_scale,
                        (base_st - 0.8 * drop) * pitch_scale,
                        (base_st - 2.1 * drop) * pitch_scale,
                        (base_st - 2.8 * drop) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([
                        (base_db - 0.2) * gain_scale,
                        (base_db - 1.3 * drop) * gain_scale,
                        (base_db - 2.8 * drop) * gain_scale,
                    ])

                elif kind in ('tilde', 'tilde_strong'):
                    # Playful sing-song '~' wave: rise -> dip -> flirty lift
                    amp = 1.32 if kind == 'tilde_strong' else 1.0
                    if has_post_nuclear:
                        # First melodic crest on nuclear vowel; post-nuclear tail completes the '~' wave
                        st_pts_t.extend([v_start, v_start + 0.45 * (v_end - v_start), v_end])
                        st_pts_v.extend([
                            (base_st + 0.3) * pitch_scale,
                            (base_st + 2.6 * amp) * pitch_scale,
                            (base_st + 0.9 * amp) * pitch_scale,
                        ])
                        db_pts_t.extend([v_start, v_mid, v_end])
                        db_pts_v.extend([
                            (base_db + 0.3) * gain_scale,
                            (base_db + 1.2) * gain_scale,
                            (base_db + 0.4) * gain_scale,
                        ])
                    else:
                        # Full musical '~' S-wave across the lengthened final vowel
                        vdur = v_end - v_start
                        st_pts_t.extend([
                            v_start,
                            v_start + 0.24 * vdur,
                            v_start + 0.56 * vdur,
                            v_start + 0.86 * vdur,
                            v_end,
                        ])
                        st_pts_v.extend([
                            (base_st + 0.3) * pitch_scale,
                            (base_st + 2.8 * amp) * pitch_scale,
                            (base_st - 0.8 * amp) * pitch_scale,
                            (base_st + 2.5 * amp) * pitch_scale,
                            (base_st + 2.0 * amp) * pitch_scale,
                        ])
                        db_pts_t.extend([v_start, v_start + 0.3 * vdur, v_start + 0.7 * vdur, v_end])
                        db_pts_v.extend([
                            (base_db + 0.3) * gain_scale,
                            (base_db + 1.1) * gain_scale,
                            (base_db + 0.4) * gain_scale,
                            (base_db - 0.8) * gain_scale,
                        ])

                else:  # period (IK-1 declarative fall)
                    st_pts_t.extend([v_start, v_start + 0.28 * (v_end - v_start), v_end])
                    st_pts_v.extend([
                        (base_st + 0.8) * pitch_scale,
                        (base_st + 0.5) * pitch_scale,
                        (base_st - 2.0) * pitch_scale,
                    ])
                    db_pts_t.extend([v_start, v_mid, v_end])
                    db_pts_v.extend([base_db * gain_scale, (base_db + 1.0) * gain_scale, (base_db - 0.9) * gain_scale])

            else:
                # Post-nuclear tail syllables
                tail_pos = (idx - nuc_idx) / max(1, (len(cv) - 1 - nuc_idx))
                is_last_v = (idx == len(cv) - 1)
                if kind == 'question':
                    target_st = 3.8 - 2.2 * tail_pos
                    target_db = base_db - 0.4 * tail_pos
                elif kind == 'combo':
                    target_st = 4.2 - 1.6 * tail_pos
                    target_db = base_db + 0.4 - 0.8 * tail_pos
                elif kind == 'comma':
                    target_st = 1.9 + 0.3 * tail_pos
                    target_db = base_db - 0.3 * tail_pos
                elif kind == 'dash':
                    target_st = 1.1
                    target_db = base_db - 0.4 * tail_pos
                elif kind == 'exclamation':
                    target_st = -0.6 - 1.4 * tail_pos
                    target_db = base_db - 1.0 * tail_pos
                elif kind == 'ellipsis':
                    target_st = -1.0 - 0.4 * tail_pos
                    target_db = -2.2 - 1.8 * tail_pos
                elif kind in ('smile', 'smile_strong'):
                    boost = 1.35 if kind == 'smile_strong' else 1.0
                    if is_last_v:
                        # Friendly smiling lift right on the final syllable
                        st_pts_t.extend([v_start, v_mid, v_end])
                        st_pts_v.extend([
                            (1.3 * boost) * pitch_scale,
                            (2.2 * boost) * pitch_scale,
                            (2.9 * boost) * pitch_scale,
                        ])
                        db_pts_t.extend([v_start, v_mid, v_end])
                        db_pts_v.extend([
                            (base_db + 0.4) * gain_scale,
                            (base_db + 0.8) * gain_scale,
                            (base_db + 0.4) * gain_scale,
                        ])
                        continue
                    target_st = 1.4 * boost + 0.7 * tail_pos
                    target_db = base_db + 0.5
                elif kind in ('sad', 'sad_strong'):
                    drop = 1.35 if kind == 'sad_strong' else 1.0
                    target_st = (-2.4 - 1.4 * tail_pos) * drop
                    target_db = (-2.0 - 1.8 * tail_pos) * drop
                elif kind in ('tilde', 'tilde_strong'):
                    amp = 1.32 if kind == 'tilde_strong' else 1.0
                    if is_last_v:
                        # Dip -> playful sing-song lift on the lengthened final vowel
                        vdur = v_end - v_start
                        st_pts_t.extend([v_start, v_start + 0.38 * vdur, v_start + 0.80 * vdur, v_end])
                        st_pts_v.extend([
                            (0.4 * amp) * pitch_scale,
                            (-0.9 * amp) * pitch_scale,
                            (2.7 * amp) * pitch_scale,
                            (2.1 * amp) * pitch_scale,
                        ])
                        db_pts_t.extend([v_start, v_mid, v_end])
                        db_pts_v.extend([
                            (base_db + 0.3) * gain_scale,
                            (base_db + 0.6) * gain_scale,
                            (base_db - 0.8) * gain_scale,
                        ])
                        continue
                    target_st = (0.8 - 1.2 * tail_pos) * amp
                    target_db = base_db + 0.1
                else:  # period
                    target_st = -2.2 - 1.1 * tail_pos
                    target_db = -1.2 - 1.4 * tail_pos

                st_pts_t.append(v_mid)
                st_pts_v.append(target_st * pitch_scale)
                db_pts_t.append(v_mid)
                db_pts_v.append(target_db * gain_scale)

        # Hold clause-end boundary gently before jumping to the next clause
        c_last = min(total_len - 1, cv[-1].end + int(0.02 * sample_rate))
        st_pts_t.append(float(c_last))
        st_pts_v.append(st_pts_v[-1])
        db_pts_t.append(float(c_last))
        db_pts_v.append(db_pts_v[-1])

    st_pts_t.append(float(max(1, total_len - 1)))
    st_pts_v.append(st_pts_v[-1])
    db_pts_t.append(float(max(1, total_len - 1)))
    db_pts_v.append(db_pts_v[-1])

    # Sort & deduplicate x coordinates strictly for np.interp
    def _interp_curve(ts: List[float], vs: List[float]) -> np.ndarray:
        pairs = sorted(zip(ts, vs), key=lambda p: p[0])
        tx: List[float] = []
        vy: List[float] = []
        for t, v in pairs:
            if not tx or t > tx[-1] + 1.0:
                tx.append(t)
                vy.append(v)
            else:
                vy[-1] = v
        idx = np.arange(total_len, dtype=np.float32)
        return np.interp(idx, np.array(tx, dtype=np.float32), np.array(vy, dtype=np.float32)).astype(np.float32)

    st_curve = _interp_curve(st_pts_t, st_pts_v)
    db_curve = _interp_curve(db_pts_t, db_pts_v)

    # Smooth curves slightly so pitch glides and gain transitions are completely organic
    if total_len > int(sample_rate * 0.08):
        nyq = sample_rate * 0.5
        b_st, a_st = signal.butter(2, min(0.45, 11.5 / nyq))
        st_curve = signal.filtfilt(b_st, a_st, st_curve).astype(np.float32)
        b_db, a_db = signal.butter(2, min(0.45, 8.5 / nyq))
        db_curve = signal.filtfilt(b_db, a_db, db_curve).astype(np.float32)

    # Guard pitch range for clean retro-voice formants
    st_curve = np.clip(st_curve, -6.0, 7.5)
    db_curve = np.clip(db_curve, -5.5, 3.2)
    return st_curve, db_curve


def apply_prosody(
    audio: np.ndarray,
    sample_rate: int,
    spans: List[SegmentSpan],
    clauses: Dict[int, ClauseInfo],
    is_female: bool = False,
    style: str = 'natural',
    span_sample_rate: int = 11025,
    resampler_exe: Optional[str] = None,
    resampler_flags: str = '',
    base_f0_hz: Optional[float] = None,
) -> np.ndarray:
    """
    Applies clause-level F0 intonation (TD-PSOLA on voiced islands, or optional external
    UTAU resampler .exe) and amplitude contour onto a waveform.
    """
    preset = PROSODY_PRESETS.get(style, PROSODY_PRESETS['natural'])
    pitch_scale = preset['pitch_scale']
    gain_scale = preset['gain_scale']
    has_ext = bool(resampler_exe)
    if pitch_scale <= 0.0 and gain_scale <= 0.0 and not has_ext:
        return audio
    if len(audio) < 256 or not spans:
        return audio

    scale = sample_rate / float(span_sample_rate)
    vowels, islands = _extract_vowels_and_islands(spans, clauses, scale)
    if not vowels and not has_ext:
        return audio

    if vowels:
        st_curve, db_curve = _build_contours(
            total_len=len(audio),
            sample_rate=sample_rate,
            vowels=vowels,
            clauses=clauses,
            scale=scale,
            pitch_scale=pitch_scale,
            gain_scale=gain_scale,
        )
    else:
        st_curve = np.zeros(len(audio), dtype=np.float32)
        db_curve = np.zeros(len(audio), dtype=np.float32)

    out = audio.astype(np.float32).copy()

    used_external = False
    if has_ext and (pitch_scale > 0.0 or (resampler_flags and resampler_flags.strip())):
        from utau_resampler import render_with_utau_resampler
        res_audio, n_ok = render_with_utau_resampler(
            out,
            sample_rate=sample_rate,
            st_curve=st_curve if pitch_scale > 0.0 else None,
            resampler_exe=resampler_exe,
            flags=resampler_flags or '',
            is_female=is_female,
            base_f0_hz=base_f0_hz,
        )
        if n_ok > 0:
            out = res_audio
            used_external = True

    if pitch_scale > 0.0 and not used_external:
        ratio_curve = np.power(2.0, st_curve / 12.0).astype(np.float32)
        for s, e, bl_l, bl_r in islands:
            s_c = max(0, min(len(out) - 1, s))
            e_c = max(s_c, min(len(out), e))
            if e_c - s_c < int(sample_rate * 0.025):
                continue
            seg = out[s_c:e_c]
            seg_shifted = _td_psola_pitch_contour(
                seg,
                ratio_curve[s_c:e_c],
                sample_rate=sample_rate,
                is_female=is_female,
                blend_left=bl_l,
                blend_right=bl_r,
            )
            out[s_c:e_c] = seg_shifted

    if gain_scale > 0.0:
        gain_lin = np.power(10.0, db_curve / 20.0).astype(np.float32)
        out = out * gain_lin

    return out
