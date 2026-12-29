#!/usr/bin/env python3
"""
Found-Data Speech -> Rozmovlyalka Voicebank Builder.

Builds a native Russian Rozmovlyalka voicebank (Studio HQ 44.1kHz 16-bit, snf3, snf2, or snf1)
directly from one or more Russian speech recordings (single file or folder of files).

Features:
  1. Acoustic DSP boundary snapping (3 ms RMS/ZCR/spectral-flux refinement on top of CTC).
  2. Optional TD-PSOLA F0 leveling (--level-f0) toward the speaker's median baseline pitch.
  3. Russian phonetic trap cleanup ('сегодня'->'севодня', 'что'->'што', '-ого'->'-ово', etc.)
     + multi-file folder support pooling takes across multiple recordings of the same speaker.
  4. Montreal Forced Aligner (MFA) support: --aligner mfa or direct Praat --textgrid import
     with full russian_mfa IPA -> Rozmovlyalka 42-phoneme mapping.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
CACHE_DIR = PROJECT_ROOT / 'test_results' / 'speech_cache'

DEFAULT_WHISPER_MODEL = 'small'
DEFAULT_CTC_MODEL = 'jonatasgrosman/wav2vec2-large-xlsr-53-russian'
AUDIO_EXTS = {'.mp3', '.wav', '.ogg', '.flac', '.m4a', '.mp4', '.mkv', '.webm', '.opus'}

_WORD_RE = re.compile(r'[а-яёА-ЯЁa-zA-Z0-9]+')
_CYR_WORD_RE = re.compile(r'[а-яёА-ЯЁ]+')
_IOTATED = {'я', 'е', 'ё', 'ю'}
_VOWEL_CHARS = set('аеёиоуыэюя')

# Russian orthographic exceptions where spelling diverges sharply from actual spoken consonant
_EXACT_RESPELL = {
    'сегодня': 'севодня',
    'что': 'што', 'чтобы': 'штобы', 'чтоб': 'штоб', 'ничто': 'ништо', 'коечто': 'коешто',
    'конечно': 'конешно', 'скучно': 'скушно', 'нарочно': 'нарошно',
    'яичница': 'яишница', 'скворечник': 'скворешник', 'пустячный': 'пустяшный',
    'пожалуйста': 'пожалуста', 'солнце': 'сонце', 'сердце': 'серце',
    'его': 'ево', 'того': 'тово', 'кого': 'ково', 'чего': 'чево',
    'этого': 'этово', 'одного': 'одново', 'всего': 'всево', 'ничего': 'ничево',
    'самого': 'самово', 'моёго': 'моево', 'моего': 'моево', 'твоего': 'твоево',
    'своего': 'своево', 'нашего': 'нашево', 'вашего': 'вашево',
}
_OGO_KEEP = {'много', 'немного', 'строго', 'нестрого', 'дорого', 'недорого', 'убого', 'лого', 'полого', 'отлого'}


def _phonetic_respell_ru(word: str) -> str:
    """Rewrites common Russian spelling-vs-pronunciation traps so CTC aligns true spoken sounds."""
    w = word.lower()
    if w in _EXACT_RESPELL:
        return _EXACT_RESPELL[w]
    if w.startswith('здравствуй'):
        w = 'здраствуй' + w[len('здравствуй'):]
    if 'чувств' in w:
        w = w.replace('чувств', 'чуств')
    if len(w) >= 5 and w not in _OGO_KEEP:
        if w.endswith('ого'):
            w = w[:-3] + 'ово'
        elif w.endswith('его'):
            w = w[:-3] + 'ево'
    if w.endswith('ться'):
        w = w[:-4] + 'ца'
    elif w.endswith('тся'):
        w = w[:-3] + 'ца'
    w = w.replace('сч', 'щ').replace('зч', 'щ').replace('жч', 'щ')
    return w


# --------------------------------------------------------------------------
# MFA (russian_mfa IPA) -> Rozmovlyalka Phoneme Mapping & TextGrid Parser
# --------------------------------------------------------------------------
_MFA_IPA_TO_ROZM: Dict[str, int] = {
    # Silence / pauses
    '': 40, 'sil': 40, 'sp': 40, 'spn': 40, '<eps>': 40,
    # Vowels (russian_mfa IPA; stress refined by word context or stressed default)
    'a': 0, 'ɐ': 14, 'æ': 0, 'ɑ': 0,
    'e': 1, 'ɛ': 1, 'ɪ': 22, 'ə': 14,
    'ɨ': 2, 'ɨ̞': 22,
    'i': 3,
    'o': 4, 'ɵ': 4, 'ɔ': 4,
    'u': 5, 'ʊ': 33, 'ʉ': 5,
    # Soft (palatalized) consonants
    'dʲ': 6, 'ɟ': 6,
    'zʲ': 7, 'ʑ': 20, 'ʑː': 20,
    'lʲ': 8, 'ʎ': 8,
    'nʲ': 9, 'ɲ': 9,
    'rʲ': 10, 'ɾʲ': 10,
    'sʲ': 11,
    'tʲ': 12, 'c': 12,
    'tsʲ': 13, 'tɕ': 37, 'tɕː': 37,
    # Hard consonants (+ labial/velar palatalized allophones mapped to hard Rozm IDs)
    'b': 15, 'bʲ': 15,
    'v': 16, 'vʲ': 16, 'ʋ': 16,
    'ɡ': 17, 'g': 17, 'ɡʲ': 17, 'gʲ': 17, 'ɣ': 17,
    'd': 18,
    'ʐ': 20, 'ʒ': 20,
    'z': 21,
    'j': 23,
    'k': 24, 'kʲ': 24,
    'l': 25, 'ɫ': 25,
    'm': 26, 'mʲ': 26,
    'n': 27,
    'p': 29, 'pʲ': 29,
    'r': 30, 'ɾ': 30,
    's': 31,
    't': 32,
    'f': 34, 'fʲ': 34,
    'x': 35, 'xʲ': 35, 'ç': 35,
    'ts': 36, 't̪s̪': 36,
    'tʃ': 37, 'tʂ': 37,
    'ʂ': 38, 'ʃ': 38, 'ɕ': 38, 'ɕː': 38,
}


def parse_textgrid_phones(tg_path: str) -> List[Tuple[int, float, float, float]]:
    """
    Parses a Praat / MFA .TextGrid file (long or short format) and returns
    a list of (rozmovlyalka_phoneme_id, t_start, t_end, confidence=1.0) from the phones tier.
    """
    text = Path(tg_path).read_text(encoding='utf-8', errors='replace')
    tiers: List[Tuple[str, List[Tuple[float, float, str]]]] = []

    # Standard Praat long-form TextGrid parser
    item_blocks = re.split(r'\bitem\s*\[\d+\]\s*:', text)
    for blk in item_blocks[1:]:
        m_name = re.search(r'name\s*=\s*"([^"]*)"', blk)
        tname = m_name.group(1).strip().lower() if m_name else ''
        intervals: List[Tuple[float, float, str]] = []
        for m in re.finditer(
            r'xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*"([^"]*)"',
            blk,
        ):
            intervals.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
        if intervals:
            tiers.append((tname, intervals))

    if not tiers:
        # Praat short text: tier class, name, xmin, xmax, count, interval triples.
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for idx, line in enumerate(lines):
            if line != '"IntervalTier"':
                continue
            try:
                name = lines[idx+1].strip('"').lower()
                ivs = []
                for j in range(int(lines[idx+4])):
                    k = idx + 5 + 3*j
                    ivs.append((float(lines[k]), float(lines[k+1]), lines[k+2].strip('"')))
                if ivs:
                    tiers.append((name, ivs))
            except (ValueError, IndexError) as exc:
                raise ValueError(f'Invalid short TextGrid: {tg_path}') from exc
    if not tiers:
        raise ValueError(f'No interval tiers found in TextGrid: {tg_path}')

    # Prefer tier named 'phones' / 'phone' / 'phonemes', else last tier (MFA puts phones second)
    chosen = None
    for tname, ivs in tiers:
        if 'phone' in tname:
            chosen = ivs
            break
    if chosen is None:
        chosen = tiers[-1][1]

    out: List[Tuple[int, float, float, float]] = []
    for t0, t1, lbl in chosen:
        if t1 <= t0 + 0.005:
            continue
        clean = lbl.replace('ˈ', '').replace('ˌ', '').replace('ː', '').strip()
        pid = _MFA_IPA_TO_ROZM.get(clean)
        if pid is None and clean.endswith('ʲ'):
            pid = _MFA_IPA_TO_ROZM.get(clean[:-1])
        if pid is None:
            pid = 40
        out.append((pid, t0, t1, 1.0))
    return out


def _find_ffmpeg() -> str:
    found = shutil.which('ffmpeg')
    if found:
        return found
    for cand in (r'D:\ffmpeg\ffmpeg.EXE', r'C:\ffmpeg\bin\ffmpeg.exe'):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError('ffmpeg not found in PATH or D:\\ffmpeg\\ffmpeg.EXE')


def decode_audio_ffmpeg(audio_path: str, target_sr: int) -> np.ndarray:
    """Decodes any ffmpeg-supported audio/video file to float32 mono [-1, 1] at target_sr."""
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg, '-v', 'error', '-i', str(audio_path),
        '-ac', '1', '-ar', str(target_sr), '-f', 'f32le', '-',
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode('utf-8', errors='replace').strip()
        raise RuntimeError(f'ffmpeg failed decoding {audio_path}: {err}')
    arr = np.frombuffer(proc.stdout, dtype='<f4').copy()
    if not np.isfinite(arr).all():
        raise ValueError(f'Non-finite audio samples: {audio_path}')
    if len(arr) == 0:
        raise ValueError(f'Decoded audio is empty: {audio_path}')
    return arr


def _collect_audio_files(source_path: str) -> List[Path]:
    p = Path(source_path)
    if not p.exists():
        raise ValueError(f'Speech source not found: {source_path}')
    if p.is_file():
        return [p]
    files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise ValueError(f'No supported audio files found in folder: {source_path}')
    return files


def _cache_key(audio_path: str, whisper_model: str, ctc_model: str) -> Path:
    st = os.stat(audio_path)
    sig = f'{os.path.basename(audio_path)}|{st.st_size}|{int(st.st_mtime)}|{whisper_model}|{ctc_model}|v2_anchors'
    h = hashlib.sha1(sig.encode('utf-8')).hexdigest()[:12]
    stem = re.sub(r'[^A-Za-z0-9_\-]+', '_', Path(audio_path).stem)[:40]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f'{stem}_{h}_align.json'


def _tokenize_segment_for_ctc(text: str) -> List[Tuple[str, bool]]:
    """
    Tokenizes a Whisper segment into [(cyrillic_word, is_foreign), ...] for Russian CTC alignment.
    - Pure Russian words: phonetic respelling (_phonetic_respell_ru), is_foreign=False.
    - English/Latin words & digits: transliterated to Cyrillic via phoneme_synth.normalize_text_for_speech
      with is_foreign=True so they act as exact acoustic time anchors during CTC alignment without
      being harvested into the Russian diphone bank!
    """
    import phoneme_synth as ps

    out: List[Tuple[str, bool]] = []
    for m in _WORD_RE.finditer(text or ''):
        tok = m.group(0)
        if _CYR_WORD_RE.fullmatch(tok):
            out.append((_phonetic_respell_ru(tok), False))
        else:
            norm = ps.normalize_text_for_speech(tok).replace('\\', '').replace("'", '')
            for cm in _CYR_WORD_RE.finditer(norm):
                out.append((_phonetic_respell_ru(cm.group(0)), True))
    return out


def _transcribe_whisper(audio_16k: np.ndarray, model_name: str = DEFAULT_WHISPER_MODEL) -> List[dict]:
    """Transcribes 16 kHz Russian audio into timestamped segments using faster-whisper INT8 CPU."""
    from faster_whisper import WhisperModel

    print(f'[speech_to_bank] Loading faster-whisper ({model_name}, int8 CPU)...')
    model = WhisperModel(model_name, device='cpu', compute_type='int8')
    segments_gen, info = model.transcribe(
        audio_16k,
        language='ru',
        beam_size=3,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=320, speech_pad_ms=160),
        condition_on_previous_text=True,
    )
    segs: List[dict] = []
    for seg in segments_gen:
        txt = (seg.text or '').strip()
        if txt and seg.end > seg.start + 0.08:
            segs.append({
                'start': round(float(seg.start), 4),
                'end': round(float(seg.end), 4),
                'text': txt,
            })
    print(f'[speech_to_bank] Transcribed {len(segs)} Russian segments (lang={info.language}, p={info.language_probability:.2f})')
    return segs


def _viterbi_ctc_align(log_probs: np.ndarray, token_ids: List[int], blank_id: int) -> Optional[List[Tuple[int, int, float]]]:
    """Exact monotonic Viterbi CTC forced alignment."""
    T, _V = log_probs.shape
    N = len(token_ids)
    if N == 0 or T < N:
        return None

    L = 2 * N + 1
    states = np.full(L, blank_id, dtype=np.int32)
    states[1::2] = token_ids

    NEG_INF = -1e30
    dp = np.full((T, L), NEG_INF, dtype=np.float64)
    back = np.zeros((T, L), dtype=np.int8)

    dp[0, 0] = log_probs[0, states[0]]
    if L > 1:
        dp[0, 1] = log_probs[0, states[1]]

    can_skip = np.zeros(L, dtype=bool)
    for s in range(2, L):
        if states[s] != blank_id and states[s] != states[s - 2]:
            can_skip[s] = True
    skip_idx = np.where(can_skip)[0]

    for t in range(1, T):
        emit = log_probs[t, states]
        prev = dp[t - 1]
        best = prev.copy()
        bp = np.zeros(L, dtype=np.int8)

        cand1 = prev[:-1]
        better1 = cand1 > best[1:]
        best[1:] = np.where(better1, cand1, best[1:])
        bp[1:] = np.where(better1, 1, bp[1:])

        if len(skip_idx) > 0:
            cand2 = prev[skip_idx - 2]
            better2 = cand2 > best[skip_idx]
            best[skip_idx] = np.where(better2, cand2, best[skip_idx])
            bp[skip_idx] = np.where(better2, 2, bp[skip_idx])

        dp[t] = best + emit
        back[t] = bp

    end_s = L - 1 if dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
    if dp[T - 1, end_s] <= NEG_INF * 0.5:
        return None

    path = np.empty(T, dtype=np.int32)
    s = end_s
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])

    spans: List[Tuple[int, int, float]] = []
    for i in range(N):
        frames = np.where(path == (2 * i + 1))[0]
        if len(frames) == 0:
            return None
        f0 = int(frames[0])
        f1 = int(frames[-1]) + 1
        prob = float(math.exp(float(np.mean(log_probs[f0:f1, token_ids[i]]))))
        spans.append((f0, f1, prob))
    return spans


def _align_segments_ctc(audio_16k: np.ndarray, segments: List[dict],
                        ctc_model_name: str = DEFAULT_CTC_MODEL) -> List[dict]:
    """Runs Russian Wav2Vec2 CTC forced alignment on every transcribed segment."""
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    print(f'[speech_to_bank] Loading Russian CTC aligner ({ctc_model_name})...')
    processor = Wav2Vec2Processor.from_pretrained(ctc_model_name)
    model = Wav2Vec2ForCTC.from_pretrained(ctc_model_name)
    model.eval()

    vocab = processor.tokenizer.get_vocab()
    blank_id = processor.tokenizer.pad_token_id
    word_delim = '|' if '|' in vocab else (' ' if ' ' in vocab else None)
    delim_id = vocab.get(word_delim) if word_delim else None
    has_yo = 'ё' in vocab

    total_len = len(audio_16k)
    aligned_words: List[dict] = []
    aligned_segs = 0

    with torch.no_grad():
        for seg_idx, seg in enumerate(segments):
            t0 = max(0.0, seg['start'] - 0.12)
            t1 = min(total_len / 16000.0, seg['end'] + 0.12)
            if t1 - t0 < 0.12 or t1 - t0 > 32.0:
                continue

            seg_tokens = _tokenize_segment_for_ctc(seg['text'])
            if not seg_tokens:
                continue

            token_ids: List[int] = []
            char_map: List[Tuple[int, int, str]] = []
            valid_words: List[Tuple[str, bool]] = []
            for w_phon, is_foreign in seg_tokens:
                w_toks = []
                for ch in w_phon:
                    c_lookup = ch if (ch != 'ё' or has_yo) else 'е'
                    tid = vocab.get(c_lookup)
                    if tid is not None:
                        w_toks.append((ch, tid))
                if not w_toks:
                    continue
                if valid_words and delim_id is not None:
                    token_ids.append(delim_id)
                    char_map.append((-1, -1, '|'))
                w_i = len(valid_words)
                valid_words.append((w_phon, is_foreign))
                for c_i, (ch, tid) in enumerate(w_toks):
                    token_ids.append(tid)
                    char_map.append((w_i, c_i, ch))

            if not token_ids:
                continue

            s0 = int(round(t0 * 16000.0))
            s1 = int(round(t1 * 16000.0))
            chunk = audio_16k[s0:s1]
            if len(chunk) < 800:
                continue

            inputs = processor(chunk, sampling_rate=16000, return_tensors='pt', padding=False)
            logits = model(inputs.input_values).logits[0]
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

            T_frames = log_probs.shape[0]
            frame_dur = (len(chunk) / 16000.0) / float(T_frames)
            spans = _viterbi_ctc_align(log_probs, token_ids, blank_id)
            if spans is None:
                continue

            aligned_segs += 1
            by_word: Dict[int, List[Tuple[str, float, float, float]]] = {}
            for (w_i, _c_i, ch), (f0, f1, conf) in zip(char_map, spans):
                if w_i < 0:
                    continue
                ct0 = t0 + f0 * frame_dur
                ct1 = t0 + f1 * frame_dur
                by_word.setdefault(w_i, []).append((ch, round(ct0, 4), round(ct1, 4), round(conf, 4)))

            for w_i, (w_text, is_foreign) in enumerate(valid_words):
                chars = by_word.get(w_i)
                if not chars:
                    continue
                aligned_words.append({
                    'word': w_text,
                    'is_foreign': bool(is_foreign),
                    'start': chars[0][1],
                    'end': chars[-1][2],
                    'chars': chars,
                })

            if (seg_idx + 1) % 25 == 0 or (seg_idx + 1) == len(segments):
                print(f'  Aligned {seg_idx + 1}/{len(segments)} segments ({len(aligned_words)} words)...')

    print(f'[speech_to_bank] CTC alignment complete: {aligned_segs}/{len(segments)} segments, {len(aligned_words)} words')
    return aligned_words


def _fmt_srt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - math.floor(sec)) * 1000.0))
    if ms >= 1000:
        ms = 999
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def _write_srt_from_segments(segments: List[dict], srt_path: Path) -> None:
    lines: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        txt = (seg.get('text') or '').strip()
        if not txt:
            continue
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_time(seg['start'])} --> {_fmt_srt_time(seg['end'])}")
        lines.append(txt)
        lines.append('')
    srt_path.write_text('\n'.join(lines), encoding='utf-8')


def _write_srt_from_words(words: List[dict], srt_path: Path) -> None:
    """Reconstructs readable phrase-level SRT subtitles from cached aligned words."""
    if not words:
        return
    segs: List[dict] = []
    cur_words: List[str] = []
    cur_s = words[0]['start']
    prev_e = words[0]['end']
    for w in words:
        if cur_words and ((w['start'] - prev_e) >= 0.45 or len(cur_words) >= 12):
            segs.append({'start': cur_s, 'end': prev_e, 'text': ' '.join(cur_words)})
            cur_words = []
            cur_s = w['start']
        cur_words.append(w['word'])
        prev_e = w['end']
    if cur_words:
        segs.append({'start': cur_s, 'end': prev_e, 'text': ' '.join(cur_words)})
    _write_srt_from_segments(segs, srt_path)


def _parse_srt_or_txt(path: str, total_dur: float) -> List[dict]:
    """Loads timestamped .srt/.vtt subtitles or plain .txt transcript into Whisper-style segments."""
    raw = Path(path).read_text(encoding='utf-8', errors='replace')
    ts_re = re.compile(
        r'(?:(\d+):)?(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{2}):(\d{2})[,.](\d{1,3})'
    )
    segs: List[dict] = []
    blocks = re.split(r'\r?\n\s*\r?\n', raw.strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        m = None
        text_lines = []
        for ln in lines:
            if m is None:
                m = ts_re.search(ln)
                if m:
                    continue
            else:
                text_lines.append(ln)
        if m and text_lines:
            h1, m1, s1, ms1, h2, m2, s2, ms2 = [int(x.ljust(3, '0') if i in (3, 7) else x) for i, x in enumerate(m.groups('0'))]
            t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
            t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
            t1 = min(t1, total_dur)
            if t1 > t0 + 0.05:
                segs.append({'start': t0, 'end': min(total_dur, t1), 'text': ' '.join(text_lines)})
    if segs:
        return segs
    if Path(path).suffix.lower() in ('.srt', '.vtt'):
        raise ValueError(f'No valid subtitles inside audio duration: {path}')
    # Plain .txt fallback: single full-duration segment (works for short clips <= 30s)
    clean = ' '.join(raw.split())
    if clean:
        return [{'start': 0.0, 'end': total_dur, 'text': clean}]
    return []


def _word_to_phoneme_spans(word_obj: dict, min_word_conf: float = 0.65) -> Tuple[List[Tuple[int, float, float, float]], str]:
    """
    Maps an aligned Russian word's CTC character timestamps to Rozmovlyalka phoneme IDs.
    Returns (phoneme_spans, reject_reason) where reject_reason is '' on success,
    'low_conf' if Whisper and Wav2Vec2 disagree on the word, or 'orth'/'len' otherwise.
    """
    import phoneme_synth as ps

    word = word_obj['word']
    chars = word_obj['chars']
    if not chars or len(word) < 1:
        return [], 'empty'
    if word_obj.get('is_foreign'):
        return [], 'foreign'
    word_conf = float(np.mean([c[3] for c in chars]))
    if word_conf < min_word_conf:
        return [], 'low_conf'
    # Guard against cached older alignments containing un-respelled orthographic traps
    if _phonetic_respell_ru(word) != word:
        return [], 'orth'

    stressed = ps.apply_auto_stress(word)
    ph_all = ps.russian_to_phonemes(stressed, normalize=False, auto_stress=False)
    ph_ids = [p for p in ph_all if p < 40]
    if not ph_ids:
        return [], 'empty'

    # Expand 1-frame (20 ms) CTC spikes into contiguous character spans (split blank gaps at midpoints)
    exp_chars: List[Tuple[str, float, float, float]] = []
    n_ch = len(chars)
    for idx, (ch, t0, t1, conf) in enumerate(chars):
        if idx == 0:
            s_t = max(0.0, t0 - 0.025)
        else:
            prev_t1 = chars[idx - 1][2]
            s_t = 0.5 * (prev_t1 + t0) if t0 >= prev_t1 else t0
        if idx == n_ch - 1:
            e_t = t1 + 0.040
        else:
            next_t0 = chars[idx + 1][1]
            e_t = 0.5 * (t1 + next_t0) if next_t0 >= t1 else t1
        if e_t <= s_t + 0.008:
            e_t = s_t + 0.020
        exp_chars.append((ch, s_t, e_t, conf))

    eff_spans: List[Tuple[float, float, float]] = []
    for idx, (ch, t0, t1, conf) in enumerate(exp_chars):
        if ch in ('ь', 'ъ'):
            if eff_spans:
                pt0, _pt1, pconf = eff_spans[-1]
                eff_spans[-1] = (pt0, max(_pt1, t1), pconf)
            continue
        if ch == 'щ':
            mid = 0.5 * (t0 + t1)
            eff_spans.append((t0, mid, conf))
            eff_spans.append((mid, t1, conf))
            continue
        prev_ch = exp_chars[idx - 1][0] if idx > 0 else ''
        if ch in _IOTATED and (idx == 0 or prev_ch in _VOWEL_CHARS or prev_ch in ('ь', 'ъ')):
            split = t0 + 0.35 * (t1 - t0)
            eff_spans.append((t0, split, conf))
            eff_spans.append((split, t1, conf))
            continue
        eff_spans.append((t0, t1, conf))

    if len(eff_spans) == len(ph_ids):
        return [(pid, s[0], s[1], s[2]) for pid, s in zip(ph_ids, eff_spans)], ''
    return [], 'len'


# --------------------------------------------------------------------------
# Acoustic DSP Boundary Snapping (3 ms precision on top of CTC rough zones)
# --------------------------------------------------------------------------
def _snap_boundary_dsp(audio: np.ndarray, sr: int, coarse_t: float, p1: int, p2: int,
                       search_ms: float = 34.0) -> float:
    """
    Refines a coarse CTC boundary timestamp (+/- search_ms) to the exact physical acoustic
    transition (~3 ms resolution) using short-time RMS, ZCR, and spectral flux.
    """
    import build_voicebank as bv

    n = len(audio)
    half_s = int(sr * search_ms * 0.001)
    c_samp = int(round(coarse_t * sr))
    w0 = max(0, c_samp - half_s)
    w1 = min(n, c_samp + half_s)
    seg = audio[w0:w1]

    win = max(64, int(sr * 0.010))   # 10 ms frame
    hop = max(22, int(sr * 0.003))   # 3 ms step!
    if len(seg) < win + hop * 5:
        return coarse_t

    n_fr = 1 + (len(seg) - win) // hop
    rms = np.empty(n_fr, dtype=np.float32)
    zcr = np.empty(n_fr, dtype=np.float32)
    for i in range(n_fr):
        fr = seg[i * hop:i * hop + win]
        rms[i] = float(np.sqrt(np.mean(fr * fr)))
        zcr[i] = float(np.mean(fr[:-1] * fr[1:] < 0.0))

    mid_fr = n_fr // 2

    # 1. C -> V: find exact start of vowel periodicity (strong RMS + low ZCR)
    if p1 not in bv.VOWEL_ALL and p1 < 40 and p2 in bv.VOWEL_ALL:
        v_peak = float(np.max(rms[max(0, mid_fr - 2):]))
        if v_peak < 0.008:
            return coarse_t
        if p1 in bv.FRICATIVE_IDS:
            for i in range(n_fr):
                if rms[i] >= v_peak * 0.30 and zcr[i] < 0.20:
                    return (w0 + i * hop) / float(sr)
        elif p1 in bv.STOP_AFFRICATE_IDS:
            for i in range(n_fr):
                if rms[i] >= v_peak * 0.30 and zcr[i] < 0.17:
                    return (w0 + i * hop) / float(sr)
        else:
            # Sonorant -> vowel: sharpest positive RMS rise near center
            dr = np.diff(rms)
            best_i = int(np.argmax(dr)) + 1
            return (w0 + best_i * hop) / float(sr)
        return coarse_t

    # 2. V -> C: find exact end of vowel into consonant closure / frication
    if p1 in bv.VOWEL_ALL and p2 not in bv.VOWEL_ALL and p2 < 40:
        v_peak = float(np.max(rms[:min(n_fr, mid_fr + 3)]))
        if v_peak < 0.008:
            return coarse_t
        if p2 in bv.STOP_AFFRICATE_IDS:
            # Last frame where vowel is still active before stop closure
            active = np.where((rms >= v_peak * 0.25) & (zcr < 0.20))[0]
            if len(active):
                return (w0 + int(active[-1]) * hop + win // 2) / float(sr)
        elif p2 in bv.FRICATIVE_IDS:
            # First frame after vowel peak where ZCR jumps into frication or RMS drops
            v_pos = int(np.argmax(rms[:min(n_fr, mid_fr + 3)]))
            for i in range(v_pos, n_fr):
                if zcr[i] >= 0.22 or rms[i] < v_peak * 0.32:
                    return (w0 + i * hop) / float(sr)
        else:
            dr = np.diff(rms)
            best_i = int(np.argmin(dr)) + 1
            return (w0 + best_i * hop) / float(sr)
        return coarse_t

    # 3. V1 -> V2: peak spectral flux (L1 normalized spectrum jump)
    if p1 in bv.VOWEL_ALL and p2 in bv.VOWEL_ALL:
        f_win = max(128, int(sr * 0.016))
        f_hop = max(44, int(sr * 0.004))
        if len(seg) >= f_win + f_hop * 6:
            hw = np.hanning(f_win).astype(np.float32)
            specs = []
            for pos in range(0, len(seg) - f_win + 1, f_hop):
                mag = np.abs(np.fft.rfft(seg[pos:pos + f_win] * hw))
                specs.append(mag / (float(np.sum(mag)) + 1e-8))
            sp = np.asarray(specs, dtype=np.float32)
            if len(sp) >= 6:
                best_i = len(sp) // 2
                best_d = -1.0
                for i in range(2, len(sp) - 2):
                    d = float(np.sum(np.abs(np.mean(sp[i - 2:i], axis=0) - np.mean(sp[i:i + 2], axis=0))))
                    if d > best_d:
                        best_d = d
                        best_i = i
                return (w0 + best_i * f_hop + f_win // 2) / float(sr)
    return coarse_t


def _estimate_clip_f0(audio: np.ndarray, sr: int) -> float:
    """Fast autocorrelation F0 estimator (75..420 Hz) for scoring candidate takes."""
    n = len(audio)
    min_lag = max(10, int(sr / 420.0))
    max_lag = int(sr / 75.0)
    if n < max_lag + 20:
        return 0.0
    x = audio - float(np.mean(audio))
    denom = float(np.dot(x, x))
    if denom < 1e-6:
        return 0.0
    hi = min(max_lag, n - 2)
    if min_lag >= hi:
        return 0.0
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:hi + 1]
    nac = ac[min_lag:hi + 1] / denom
    gmax = float(np.max(nac))
    if gmax < 0.32:
        return 0.0
    for i in range(1, len(nac) - 1):
        if nac[i] >= gmax * 0.85 and nac[i] >= nac[i - 1] and nac[i] >= nac[i + 1]:
            return sr / float(min_lag + i)
    return sr / float(min_lag + int(np.argmax(nac)))


def _join_hz(x, sr):
    # Normalized autocorrelation, first strong local maximum. Never edit PCM.
    y = x.astype(np.float64) - x.mean()
    if np.mean(y*y) < .005**2:
        return 0.
    a, b = max(2, int(sr/410)), min(len(y)//2, round(sr/75))
    if b <= a:
        return 0.
    e = np.r_[0., np.cumsum(y*y)]
    k = np.arange(a-1,b+2)
    c = np.correlate(y,y,'full')[len(y)-1+k]/np.sqrt(e[len(y)-k]*(e[-1]-e[k])+1e-16)
    peaks = np.flatnonzero((c[1:-1]>=c[:-2]) & (c[1:-1]>c[2:]) & (c[1:-1]>=max(.72,c[1:-1].max()-.08)))
    return float(sr/(a+peaks[0])) if len(peaks) else 0.


def _vowel_cost(x, sr, reference):
    """Score only voiced material; never penalize a fricative for being noisy."""
    if len(x) < int(sr * .024):
        return 0.0
    x = x - np.mean(x)
    if np.mean(x*x) < .004**2:
        return 2.5
    power = abs(np.fft.rfft(x * np.hanning(len(x))))**2
    hz = np.fft.rfftfreq(len(x), 1.0/sr)
    band = power[(hz >= 80) & (hz <= 4800)] + 1e-12
    flatness = float(np.exp(np.mean(np.log(band))) / np.mean(band))
    cost = min(1.25, 4.0 * flatness)
    width = min(len(x), int(.036 * sr))
    frames = [x[:width]]
    if len(x) >= width + int(.010 * sr):
        frames.append(x[-width:])
    tones = [_estimate_clip_f0(frame, sr) for frame in frames]
    valid = [f for f in tones if f > 0]
    if not valid:
        return cost + 1.6
    cost += .55 * (len(tones) - len(valid))
    if len(valid) == 2:
        cost += min(1.2, 2.4 * abs(math.log2(valid[0] / valid[1])))
    if reference:
        cost += min(2.4, 4.2 * abs(math.log2(float(np.median(valid)) / reference)))
    return cost


def _level_diphone_f0(piece: np.ndarray, sr: int, target_f0: float, is_female: bool) -> np.ndarray:
    """
    Gently nudges a vowel-bearing diphone's F0 70% toward target_f0 via TD-PSOLA
    when it deviates by > 1.2 semitones (within safe +/- 4.5 semitone range).
    """
    f0 = _estimate_clip_f0(piece, sr)
    if f0 < 75.0 or target_f0 < 75.0:
        return piece
    st_diff = 12.0 * math.log2(target_f0 / f0)
    if abs(st_diff) <= 1.2 or abs(st_diff) > 5.5:
        return piece
    nudge_st = float(np.clip(st_diff * 0.70, -4.5, 4.5))
    ratio = float(2.0 ** (nudge_st / 12.0))
    try:
        import prosody
        ratio_curve = np.full(len(piece), ratio, dtype=np.float32)
        shifted = prosody._td_psola_pitch_contour(
            piece.astype(np.float32), ratio_curve, sr, is_female=is_female,
            blend_left=False, blend_right=False,
        )
        if len(shifted) == len(piece) and np.isfinite(shifted).all():
            return shifted.astype(np.float32)
    except Exception:
        pass
    return piece


def _run_mfa_align(audio_files: List[Path], whisper_model: str) -> Dict[Path, Path]:
    """Runs Montreal Forced Aligner (russian_mfa) if installed, returning {audio_path: textgrid_path}."""
    mfa_bin = shutil.which('mfa')
    if not mfa_bin:
        raise RuntimeError(
            'Montreal Forced Aligner (mfa) is not installed in PATH.\n'
            'To install MFA with Russian phoneme alignment:\n'
            '  1. conda create -n mfa -c conda-forge montreal-forced-aligner\n'
            '  2. conda activate mfa\n'
            '  3. mfa model download acoustic russian_mfa && mfa model download dictionary russian_mfa\n'
            'Or pass existing Praat/MFA .TextGrid files directly via --textgrid <file_or_folder>.'
        )

    corpus_dir = CACHE_DIR / 'mfa_corpus'
    out_tg_dir = CACHE_DIR / 'mfa_textgrids'
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    out_tg_dir.mkdir(parents=True, exist_ok=True)

    mapping: Dict[Path, Path] = {}
    for idx, af in enumerate(audio_files):
        stem = f'utt_{idx:03d}_{re.sub(r"[^A-Za-z0-9_]+", "_", af.stem)[:24]}'
        wav_dst = corpus_dir / f'{stem}.wav'
        txt_dst = corpus_dir / f'{stem}.lab'
        # Export 16 kHz mono WAV for MFA + transcribe with faster-whisper
        audio_16k = decode_audio_ffmpeg(str(af), 16000)
        segs = _transcribe_whisper(audio_16k, model_name=whisper_model)
        full_text = ' '.join(s['text'] for s in segs).strip()
        import wave as _wave
        pcm16 = np.clip(audio_16k * 32767.0, -32767, 32767).astype('<i2')
        with _wave.open(str(wav_dst), 'wb') as wf:
            wf.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            wf.writeframes(pcm16.tobytes())
        txt_dst.write_text(full_text, encoding='utf-8')
        mapping[af] = out_tg_dir / f'{stem}.TextGrid'

    cmd = [mfa_bin, 'align', str(corpus_dir), 'russian_mfa', 'russian_mfa', str(out_tg_dir), '--clean']
    print(f'[speech_to_bank] Running MFA: {" ".join(cmd)}')
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f'MFA align failed with exit code {res.returncode}')
    return mapping


def _match_transcripts(files, path):
    if not path or not files:
        return {}
    src = Path(path)
    if src.is_file() and len(files) == 1:
        return {files[0]: src}
    if not src.is_dir():
        raise ValueError('For multiple recordings provide a transcript folder with matching filenames')
    result = {}
    for af in files:
        matches = [src / (af.stem + ext) for ext in ('.srt', '.vtt', '.txt')]
        matches = [p for p in matches if p.is_file()]
        if len(matches) != 1 or matches[0] in result.values():
            raise ValueError(f'Expected one unique matching transcript for {af.name} in {src}')
        result[af] = matches[0]
    return result


def _mirror_speech_vowels(bank, pairs, sr):
    # Trim the outer vowel edge, never resample the consonant or the pitch.
    added = 0
    for stressed, weak in pairs.items():
        for (a, b), wave in list(bank.items()):
            left, right = a == stressed, b == stressed
            dest = (weak if left else a, weak if right else b)
            if dest in bank:
                continue
            n = len(wave)
            cut = min(int(n*.12), int(sr*.009), max(0, n-int(sr*.055)))
            lo = cut//2 if left and right else cut if left else 0
            out = wave[lo:n-(cut-lo)].copy()
            if cut:
                ramp = np.linspace(0, 1, min(len(out)//2, max(2, int(sr*.003))), dtype=np.float32)
                if lo:
                    out[:len(ramp)] *= ramp
                if cut > lo:
                    out[-len(ramp):] *= ramp[::-1]
            bank[dest] = out
            added += 1
    return added


def _align_phone_chain(utt, audio, sr, vowels, fricatives, stops):
    """Constrained Viterbi refinement of CTC anchors. Times are in seconds."""
    result = {}
    def kind(pid):
        return 0 if pid in vowels else 1 if pid in fricatives else 2 if pid in stops else 3
    radius = round(.005*sr)
    win = np.hanning(2*radius)
    freq = np.fft.rfftfreq(len(win), 1/sr)
    high = freq >= 2800
    low = (freq >= 90) & (freq <= 1400)
    def evidence(t, k):
        j = round(t*sr)
        if j < radius or j+radius > len(audio): return 0.
        x = audio[j-radius:j+radius].astype(float)
        x -= x.mean()
        power = abs(np.fft.rfft(x*win))**2
        total = power.sum()+1e-10
        loud = min(1., np.sqrt(np.mean(x*x))/.025)
        bass, hiss = power[low].sum()/total, power[high].sum()/total
        return (loud*(.35+.65*bass), loud*hiss, 1.-loud, loud*.5*bass)[k]
    chain = []
    def finish():
        if not chain: return
        idx = int(np.argmax(chain[-1][2]))
        for i, times, scores, back in reversed(chain):
            result[i] = float(times[idx])
            idx = back[idx]
        chain.clear()
    for i, (left,right) in enumerate(zip(utt,utt[1:])):
        a, t0, t1, _ = left
        b, t2, t3, _ = right
        if 40 in (a,b) or abs(t2-t1)>.035 or min(t1-t0,t3-t2)<.008 or (a not in vowels and b not in vowels):
            finish(); continue
        center = (t1+t2)*.5
        lo = t0+min(.025,(t1-t0)*.5)
        hi = t3-min(.025,(t3-t2)*.5)
        if not lo < center < hi:
            finish(); continue
        snap = min(hi,max(lo,_snap_boundary_dsp(audio,sr,center,a,b)))
        times = np.unique(np.clip([center,snap,*[center+.003*j for j in range(-6,7)]],lo,hi))
        scores = -.42*((times-snap)/.018)**2-.22*((times-center)/.018)**2
        ka,kb = kind(a),kind(b)
        if ka != kb:
            for j,t in enumerate(times):
                scores[j] += evidence(t-.006,ka)+evidence(t+.006,kb)
        back = np.zeros(len(times),dtype=int)
        if chain:
            _, prev, costs, _ = chain[-1]
            dur = times[:,None]-prev[None,:]
            ref = t1-t0
            trans = costs[None,:]-.28*((dur-ref)/max(.014,ref*.4))**2
            trans[dur<min(.023,ref*.55)] = -np.inf
            if np.isfinite(trans).any():
                back = trans.argmax(axis=1)
                scores += trans.max(axis=1)
            else: finish()
        chain.append((i,times,scores,back))
    finish()
    return result


def compile_from_speech(source_path: str, out_dir: str, *,
                        bank_format: str = 'hq',
                        whisper_model: str = DEFAULT_WHISPER_MODEL,
                        ctc_model: str = DEFAULT_CTC_MODEL,
                        aligner: str = 'ctc',
                        textgrid_path: str = '',
                        transcript_path: str = '',
                        min_word_conf: float = 0.65,
                        level_f0: bool = False,
                        dsp_snap: bool = True,
                        fill_mirrors: bool = True,
                        overwrite: bool = False,
                        use_cache: bool = True,
                        progress=None) -> dict:
    """
    Builds a Rozmovlyalka voicebank (hq / snf3 / snf2 / snf1) directly from one or more
    Russian speech recordings (single file or folder of audio files).
    """
    import build_voicebank as bv

    fmt = bv._normalize_bank_format(bank_format)
    target_sr = bv.HQ_SAMPLE_RATE if fmt == 'hq' else bv.SAMPLE_RATE
    sr_scale = target_sr / float(bv.SAMPLE_RATE)

    audio_files = _collect_audio_files(source_path)
    out_dir = os.path.abspath(out_dir)
    if os.path.lexists(out_dir) and not overwrite:
        raise ValueError(f'Output already exists; choose a new folder or pass --overwrite: {out_dir}')

    if progress:
        progress('read')

    # Resolve optional MFA / Praat TextGrid files
    tg_map: Dict[Path, Path] = {}
    if textgrid_path:
        tgp = Path(textgrid_path)
        if tgp.is_file():
            if len(audio_files) != 1:
                raise ValueError('For multiple recordings provide a TextGrid folder')
            tg_map[audio_files[0]] = tgp
        elif tgp.is_dir():
            for af in audio_files:
                cand = tgp / f'{af.stem}.TextGrid'
                if cand.is_file():
                    tg_map[af] = cand
        else:
            raise ValueError(f'TextGrid path not found: {textgrid_path}')
    elif aligner.lower() == 'mfa':
        tg_map = _run_mfa_align(audio_files, whisper_model)

    transcripts = _match_transcripts([af for af in audio_files if af not in tg_map], transcript_path)
    # Load each audio file & build per-file phoneme utterances
    file_records: List[Tuple[Path, np.ndarray, List[List[Tuple[int, float, float, float]]]]] = []
    total_dur = 0.0
    total_words = 0
    total_exact_words = 0
    rejected_low_conf = 0
    saved_srts: List[str] = []

    for af in audio_files:
        print(f'[speech_to_bank] Decoding {af.name} -> {target_sr} Hz mono...')
        audio_slice = decode_audio_ffmpeg(str(af), target_sr)
        dur = len(audio_slice) / float(target_sr)
        total_dur += dur
        print(f'[speech_to_bank] Loaded {af.name}: {dur:.1f}s ({dur/60:.1f} min)')

        utterances: List[List[Tuple[int, float, float, float]]] = []
        if af in tg_map:
            # Direct MFA / Praat TextGrid phoneme intervals (exact physical boundaries!)
            print(f'[speech_to_bank] Loading TextGrid alignment: {tg_map[af].name}')
            raw_phs = parse_textgrid_phones(str(tg_map[af]))
            cur: List[Tuple[int, float, float, float]] = []
            for pid, t0, t1, conf in raw_phs:
                if pid == 40:
                    if cur:
                        cur.append((40, t0, t1, 1.0))
                        utterances.append(cur)
                        cur = []
                    cur = [(40, t0, t1, 1.0)]
                else:
                    cur.append((pid, t0, t1, conf))
            if cur and len(cur) > 1:
                utterances.append(cur)
            total_words += len(raw_phs)
            total_exact_words += len(raw_phs)
        else:
            # Whisper (or user .srt/.txt transcript) + Russian CTC forced alignment (with cache & .srt export)
            transcript = transcripts.get(af)
            cache_file = _cache_key(str(af), f'manual:{Path(transcript).name}' if transcript else whisper_model, ctc_model)
            srt_file = cache_file.with_suffix('.srt')
            if use_cache and cache_file.is_file() and not transcript:
                print(f'[speech_to_bank] Using cached alignment: {cache_file.name}')
                aligned_words = json.loads(cache_file.read_text(encoding='utf-8'))['words']
                if not srt_file.is_file():
                    _write_srt_from_words(aligned_words, srt_file)
                    print(f'[speech_to_bank] Exported readable SRT -> {srt_file}')
                saved_srts.append(str(srt_file))
            else:
                audio_16k = decode_audio_ffmpeg(str(af), 16000)
                if transcript:
                    print(f'[speech_to_bank] Loading manual transcript: {transcript}')
                    segments = _parse_srt_or_txt(transcript, dur)
                else:
                    segments = _transcribe_whisper(audio_16k, model_name=whisper_model)
                if not segments:
                    print(f'[speech_to_bank] Warning: no Russian speech segments in {af.name}, skipping.')
                    continue
                _write_srt_from_segments(segments, srt_file)
                saved_srts.append(str(srt_file))
                print(f'[speech_to_bank] Saved SRT transcript -> {srt_file}')
                aligned_words = _align_segments_ctc(audio_16k, segments, ctc_model_name=ctc_model)
                if not aligned_words:
                    continue
                cache_file.write_text(json.dumps({
                    'audio': af.name,
                    'duration_sec': round(dur, 2),
                    'whisper_model': whisper_model,
                    'ctc_model': ctc_model,
                    'words': aligned_words,
                }, ensure_ascii=False), encoding='utf-8')

            cur_utt: List[Tuple[int, float, float, float]] = []
            prev_end = -10.0
            for w_idx, w_obj in enumerate(aligned_words):
                next_start = aligned_words[w_idx + 1]['start'] if (w_idx + 1 < len(aligned_words)) else (w_obj['end'] + 1.0)
                gap_before = w_obj['start'] - prev_end
                if gap_before >= 0.16:
                    if cur_utt:
                        cur_utt.append((40, prev_end, prev_end + 0.05, 1.0))
                        utterances.append(cur_utt)
                    cur_utt = [(40, max(0.0, w_obj['start'] - 0.05), w_obj['start'], 1.0)]
                elif gap_before >= 0.06:
                    if cur_utt:
                        utterances.append(cur_utt)
                    cur_utt = []
                phs, rej = _word_to_phoneme_spans(w_obj, min_word_conf=min_word_conf)
                if phs:
                    pid_l, lt0, lt1, lconf = phs[-1]
                    safe_end = min(lt1, next_start - 0.015)
                    if safe_end > lt0 + 0.015:
                        phs[-1] = (pid_l, lt0, safe_end, lconf)
                    total_exact_words += 1
                    cur_utt.extend(phs)
                    prev_end = phs[-1][2]
                else:
                    if rej == 'low_conf':
                        rejected_low_conf += 1
                    if cur_utt:
                        utterances.append(cur_utt)
                    cur_utt = []
                    prev_end = w_obj['end']
            if cur_utt:
                cur_utt.append((40, prev_end, prev_end + 0.05, 1.0))
                utterances.append(cur_utt)
            total_words += len(aligned_words)

        file_records.append((af, audio_slice, utterances))

    if not file_records:
        raise ValueError('No aligned speech utterances produced from input audio.')

    if progress:
        progress('slice')

    # Estimate speaker's global baseline F0 across all files
    vowel_f0s: List[float] = []
    for _af, audio_slice, utterances in file_records:
        for utt in utterances:
            for pid, t0, t1, conf in utt:
                if pid in bv.STRESSED_VOWELS.values() and conf >= 0.55 and (t1 - t0) >= 0.050:
                    s0 = max(0, int(round(t0 * target_sr)))
                    s1 = min(len(audio_slice), int(round(t1 * target_sr)))
                    f0 = _estimate_clip_f0(audio_slice[s0:s1], target_sr)
                    if 75.0 <= f0 <= 410.0:
                        vowel_f0s.append(f0)
    speaker_f0 = float(np.median(vowel_f0s)) if vowel_f0s else 150.0
    is_female_est = speaker_f0 >= 205.0
    print(f'[speech_to_bank] Corpus: {len(file_records)} file(s), {total_dur/60:.1f} min, '
          f'{total_exact_words}/{total_words} exact words (filtered low-conf={rejected_low_conf}) | Baseline F0={speaker_f0:.1f} Hz')

    # Extract & score all candidate takes across all files with DSP boundary snapping!
    best_diphones: Dict[Tuple[int, int], Tuple[float, np.ndarray]] = {}
    cons_onsets: Dict[int, Tuple[float, np.ndarray]] = {}
    cons_releases: Dict[int, Tuple[float, np.ndarray]] = {}
    vowel_cores: Dict[int, Tuple[float, np.ndarray]] = {}
    min_put = int(round(110 * sr_scale))
    candidates_scored = 0
    vowel_checks = rejected_gaps = 0

    takes = {}
    clipped_snaps = 0
    moved_snaps = chain_edges = 0

    def _consider(pair: Tuple[int, int], piece: np.ndarray, score: float):
        if not bv._has_usable_audio(piece, min_put):
            return
        # Keep a bounded shortlist, not every waveform in a long recording.
        pool = takes.setdefault(pair, [])
        if len(pool) < 4 or score > pool[-1][0]:
            pool.append((score, piece, _af.name, s0, s1, tuple(joins), tuple(edges)))
            pool.sort(key=lambda rec: -rec[0])
            del pool[4:]
        prev = best_diphones.get(pair)
        if prev is None or score > prev[0]:
            best_diphones[pair] = (score, bv._fade_edges(piece.copy(), target_sr, ms=3.5))

    snap_files = {af for af, _, _ in file_records if dsp_snap and af not in tg_map}

    for _af, audio_slice, utterances in file_records:
        use_snap = _af in snap_files
        n_total = len(audio_slice)
        dur_f = n_total / float(target_sr)

        for utt in utterances:
            aligned = _align_phone_chain(utt, audio_slice, target_sr, bv.VOWEL_ALL, bv.FRICATIVE_IDS, bv.STOP_AFFRICATE_IDS) if use_snap else {}
            chain_edges += len(aligned)
            for i in range(len(utt) - 1):
                p1, a0, a1, c1 = utt[i]
                p2, b0, b1, c2 = utt[i + 1]
                if p1 == 40 and p2 == 40:
                    continue
                if p1 != 40 and p2 != 40 and p1 not in bv.VOWEL_ALL and p2 not in bv.VOWEL_ALL:
                    continue
                if p1 == 40 and p2 in bv.OMIT_INITIAL_ATTACK_IDS:
                    continue

                if p1 != 40 and p2 != 40 and abs(b0 - a1) > .035:
                    rejected_gaps += 1
                    continue
                conf = min(c1, c2)
                if conf < 0.25:
                    continue

                left_end, right_start = a1, b0
                if p1 != 40 and p2 != 40 and use_snap:
                    coarse = .5 * (a1 + b0)
                    raw = aligned[i] if i in aligned else _snap_boundary_dsp(audio_slice, target_sr, coarse, p1, p2)
                    # Preserve at least half of each short phone, up to 25 ms.
                    lower = a0 + min(.025, (a1-a0)*.5)
                    upper = b1 - min(.025, (b1-b0)*.5)
                    if lower >= upper:
                        rejected_gaps += 1
                        continue
                    bnd = max(lower, min(raw, upper))
                    clipped_snaps += int(raw != bnd)
                    moved_snaps += int(abs(bnd-coarse) * target_sr >= 1)
                    left_end = right_start = bnd
                else:
                    bnd = .5 * (a1 + b0)
                if p1 == 40 and p2 in bv.VOWEL_ALL:
                    dur2 = b1 - b0
                    if dur2 < 0.045 or dur2 > 0.35:
                        continue
                    t_s = max(0.0, b0 - 0.010)
                    t_e = min(b1, b0 + min(0.115, max(0.075, dur2 * 0.72)))
                    target_ms = 105.0
                elif p1 in bv.VOWEL_ALL and p2 == 40:
                    dur1 = a1 - a0
                    if dur1 < 0.045 or dur1 > 0.38:
                        continue
                    t_s = max(a0, a1 - min(0.115, max(0.075, dur1 * 0.72)))
                    t_e = min(dur_f, a1 + 0.014)
                    target_ms = 110.0
                elif p1 == 40 and p2 not in bv.VOWEL_ALL:
                    dur2 = b1 - b0
                    if dur2 < 0.030 or dur2 > 0.25:
                        continue
                    t_s = max(0.0, b0 - 0.008)
                    t_e = b0 + min(0.062, dur2 * 0.65)
                    target_ms = 55.0
                elif p1 not in bv.VOWEL_ALL and p2 == 40:
                    dur1 = a1 - a0
                    if dur1 < 0.025 or dur1 > 0.24:
                        continue
                    # If preceded by a vowel inside this utterance, snap strictly past vowel end!
                    c_start = a0
                    if use_snap and i > 0 and utt[i - 1][0] in bv.VOWEL_ALL:
                        c_start = aligned.get(i-1, a0)
                    t_s = max(c_start, a1 - min(0.072, max(0.032, a1 - c_start)))
                    t_e = min(dur_f, a1 + 0.008)
                    target_ms = 56.0
                elif p1 in bv.VOWEL_ALL and p2 in bv.VOWEL_ALL:
                    d1, d2 = a1 - a0, b1 - b0
                    if d1 < 0.035 or d2 < 0.035 or (b1 - a0) > 0.45:
                        continue
                    t_s = max(a0, bnd - min(0.068, max(0.042, d1 * 0.55)))
                    t_e = min(b1, bnd + min(0.068, max(0.042, d2 * 0.55)))
                    target_ms = 135.0
                elif p1 in bv.VOWEL_ALL and p2 not in bv.VOWEL_ALL:
                    d1, d2 = a1 - a0, b1 - b0
                    if d1 < 0.035 or d2 < 0.020 or d1 > 0.35 or d2 > 0.25:
                        continue
                    t_s = max(a0, bnd - min(0.068, max(0.045, d1 * 0.55)))
                    if p2 in bv.STOP_AFFRICATE_IDS:
                        t_e = min(b1, bnd + min(0.026, max(0.016, d2 * 0.40)))
                        target_ms = 92.0
                    elif p2 in bv.FRICATIVE_IDS:
                        t_e = min(b1, bnd + min(0.048, max(0.028, d2 * 0.52)))
                        target_ms = 112.0
                    else:
                        t_e = min(b1, bnd + min(0.042, max(0.025, d2 * 0.50)))
                        target_ms = 104.0
                else:
                    # C -> V
                    d1, d2 = a1 - a0, b1 - b0
                    if d1 < 0.020 or d2 < 0.035 or d1 > 0.24 or d2 > 0.35:
                        continue
                    if p1 in bv.STOP_AFFRICATE_IDS:
                        t_s = max(a0, bnd - min(0.048, max(0.026, d1 * 0.85)))
                        target_ms = 128.0
                    elif p1 in bv.FRICATIVE_IDS:
                        t_s = max(a0, bnd - min(0.054, max(0.032, d1 * 0.58)))
                        target_ms = 138.0
                    else:
                        t_s = max(a0, bnd - min(0.040, max(0.024, d1 * 0.55)))
                        target_ms = 118.0
                    t_e = min(b1, bnd + min(0.088, max(0.052, d2 * 0.60)))

                s0 = max(0, int(round(t_s * target_sr)))
                s1 = min(n_total, int(round(t_e * target_sr)))
                if s1 - s0 < min_put:
                    continue
                piece = audio_slice[s0:s1].copy()

                rms = float(np.sqrt(np.mean(piece * piece)))
                peak = float(np.max(np.abs(piece)))
                if peak < 0.008 or rms < 0.004:
                    continue

                if p1 in bv.VOWEL_ALL and p2 in bv.STOP_AFFRICATE_IDS:
                    fd = min(int(target_sr * 0.015), len(piece) // 3)
                    if fd > 2:
                        piece[-fd:] *= np.linspace(1.0, 0.04, fd, dtype=np.float32)

                dur_ms = (s1 - s0) * 1000.0 / float(target_sr)
                score = 4.0 * conf - 0.8 * abs(dur_ms - target_ms) / 100.0
                if peak > 0.98:
                    # Isolated lossy-codec overshoots are not sustained clipping.
                    hot = np.abs(audio_slice[s0:s1]) > 0.98
                    adjacent = np.count_nonzero(hot[1:] & hot[:-1])
                    score -= 2.0 * min(1.0, adjacent / max(3, len(piece) * 0.005))
                if rms < 0.02:
                    score -= 1.2

                costs = []
                edges = []
                joins = []
                for side, (phone, left, right) in enumerate(((p1, a0, left_end), (p2, right_start, b1))):
                    if phone in bv.VOWEL_ALL:
                        lo = max(s0, round(left * target_sr))
                        hi = min(s1, round(right * target_sr))
                        if hi > lo:
                            # Compare the join-facing 32 ms, not the consonant attack.
                            width = min(hi-lo, round(.032*target_sr))
                            if width >= round(.024*target_sr) and 40 not in (p1,p2):
                                x = audio_slice[lo:lo+width] if side == 0 else audio_slice[hi-width:hi]
                                power = abs(np.fft.rfft((x-x.mean()) * np.hanning(width)))**2
                                bins = np.searchsorted(np.fft.rfftfreq(width, 1/target_sr),
                                                       [80,350,700,1100,1600,2300,3200,4600])
                                bands = np.array([power[l:h].sum() for l,h in zip(bins,bins[1:])])
                                if bands.sum() > 1e-8:
                                    edges.append((phone, np.sqrt(bands/bands.sum())))
                                    joins.append((phone, side, _join_hz(x, target_sr)))
                            costs.append(_vowel_cost(audio_slice[lo:hi], target_sr,
                                                     speaker_f0 if vowel_f0s else None))
                if costs:
                    score -= sum(costs) / len(costs)
                    vowel_checks += 1

                candidates_scored += 1
                _consider((p1, p2), piece, score)

                if p1 == 40 and p2 in bv.VOWEL_ALL and len(piece) >= int(target_sr * 0.06):
                    prev_v = vowel_cores.get(p2)
                    if prev_v is None or score > prev_v[0]:
                        vowel_cores[p2] = (score, piece.copy())
                if p2 == 40 and p1 not in bv.VOWEL_ALL and p1 < 40:
                    prev_r = cons_releases.get(p1)
                    if prev_r is None or score > prev_r[0]:
                        cons_releases[p1] = (score, piece.copy())
                if p1 == 40 and p2 not in bv.VOWEL_ALL and p2 < 40:
                    prev_a = cons_onsets.get(p2)
                    if prev_a is None or score > prev_a[0]:
                        cons_onsets[p2] = (score, piece.copy())

    # One vote per pair, so common syllables cannot dominate a vowel profile.
    profiles = {}
    for pool in takes.values():
        for phone, vec in pool[0][-1]:
            profiles.setdefault(phone, []).append(vec)
    centers = {k: np.median(v, axis=0) for k,v in profiles.items() if len(v) >= 6}
    # Compare each join to the opposite ends of other diphones of this vowel.
    observations = {}
    for pool in takes.values():
        for ph, side, hz in pool[0][-2]:
            if hz:
                observations.setdefault((ph,side), []).append(hz)
    targets = {k:float(np.median(v)) for k,v in observations.items() if len(v)>=6}
    join_changes = 0
    selection = []
    reranked = 0
    for pair, pool in sorted(takes.items()):
        def penalty(rec):
            if not pool[0][-1] or len(rec[-1]) != len(pool[0][-1]):
                return .6
            if [x[0] for x in rec[-1]] != [x[0] for x in pool[0][-1]]:
                return .6
            distances = [float(np.linalg.norm(vec-centers[k])) for k,vec in rec[-1] if k in centers]
            return min(.6, sum(distances)/max(1,len(distances)))
        idx = max(range(len(pool)), key=lambda j: pool[j][0]-penalty(pool[j]))
        initial = idx
        def mismatch(rec):
            values = []
            for ph, side, hz in rec[-2]:
                ref = targets.get((ph,1-side))
                if not hz or not ref:
                    return None
                values.append(abs(float(12*np.log2(hz/ref))))
            return float(np.mean(values)) if values else None
        costs = [mismatch(rec) for rec in pool]
        if costs[idx] is not None and not level_f0:
            eligible = [j for j,c in enumerate(costs) if c is not None and
                        [q[:2] for q in pool[j][-2]] == [q[:2] for q in pool[idx][-2]]]
            idx = max(eligible, key=lambda j: pool[j][0]-penalty(pool[j])-.075*min(4.,costs[j]))
        join_changes += int(idx != initial)
        score, take, name, start, end, _, _ = pool[idx]
        if idx:
            reranked += 1
            best_diphones[pair] = (score, bv._fade_edges(take.copy(), target_sr, ms=3.5))
        selection.append(dict(pair=list(pair), file=name, start_sec=round(start/target_sr,6),
                              end_sec=round(end/target_sr,6), score=round(float(score),4),
                              shortlist=len(pool), selected_rank=idx+1, spectral_rank=initial+1,
                              join_before_st=costs[initial], join_after_st=costs[idx]))

    if not best_diphones:
        raise ValueError('No usable diphones could be extracted from aligned speech.')

    diphones: Dict[Tuple[int, int], np.ndarray] = {k: v for k, (_, v) in best_diphones.items()}
    source_diphones = len(diphones)
    direct_vc_pairs = sum(1 for (p1, p2) in diphones if p1 in bv.VOWEL_ALL and p2 not in bv.VOWEL_ALL and p2 < 40)

    # Optional F0 leveling (--level-f0) toward speaker's baseline pitch
    leveled_count = 0
    if level_f0:
        for (p1, p2), arr in list(diphones.items()):
            if p1 in bv.VOWEL_ALL or p2 in bv.VOWEL_ALL:
                new_arr = _level_diphone_f0(arr, target_sr, speaker_f0, is_female_est)
                if new_arr is not arr:
                    diphones[(p1, p2)] = bv._fade_edges(new_arr, target_sr, ms=3.5)
                    leveled_count += 1
        print(f'[speech_to_bank] F0-leveled {leveled_count} vowel diphones toward {speaker_f0:.1f} Hz')

    print(f'[speech_to_bank] Extracted {source_diphones} unique native Russian diphones '
          f'({direct_vc_pairs} direct VC) from {candidates_scored:,} candidates (dsp_snap={use_snap})!')

    if progress:
        progress('fill')

    # Fill rare missing slots via unstressed<->stressed & soft<->hard mirrors + CV/VC/VV fallback
    borrowed = mirrored = preferred_exact = 0
    if fill_mirrors:
        rev_stress = {u: s for s, u in bv.VOWEL_STRESS_PAIR.items()}
        for (p1, p2), arr in list(diphones.items()):
            sp1 = rev_stress.get(p1, p1)
            sp2 = rev_stress.get(p2, p2)
            if (sp1, sp2) != (p1, p2) and (sp1, sp2) not in diphones:
                diphones[(sp1, sp2)] = arr.copy()
                borrowed += 1

        # Exhaust same-consonant stress variants before changing palatalization.
        before_stress = set(diphones)
        mirrored = _mirror_speech_vowels(diphones, bv.VOWEL_STRESS_PAIR, target_sr)
        for a, b in set(diphones) - before_stress:
            if ((bv.SOFT_HARD_MIRROR.get(a), b) in before_stress or
                    (a, bv.SOFT_HARD_MIRROR.get(b)) in before_stress):
                preferred_exact += 1
        for (p1, p2), arr in list(diphones.items()):
            if p1 in bv.SOFT_HARD_MIRROR and (bv.SOFT_HARD_MIRROR[p1], p2) not in diphones:
                diphones[(bv.SOFT_HARD_MIRROR[p1], p2)] = arr.copy()
                borrowed += 1
            if p2 in bv.SOFT_HARD_MIRROR and (p1, bv.SOFT_HARD_MIRROR[p2]) not in diphones:
                diphones[(p1, bv.SOFT_HARD_MIRROR[p2])] = arr.copy()
                borrowed += 1

    synth_cv = synth_vc = synth_vv = 0
    for c_id in sorted(bv.CONSONANTS.values()):
        src_c = cons_onsets.get(c_id) or cons_releases.get(c_id)
        if src_c is None:
            continue
        _, onset = src_c
        for v_id in bv.STRESSED_VOWEL_LIST:
            if (c_id, v_id) not in diphones and v_id in vowel_cores:
                _, vcore = vowel_cores[v_id]
                v_part = vcore[:min(len(vcore), int(target_sr * 0.080))]
                diphones[(c_id, v_id)] = bv._fade_edges(
                    bv._crossfade_join(onset, v_part, int(target_sr * 0.010)), target_sr, ms=3.5
                )
                synth_cv += 1

    for v_id in bv.STRESSED_VOWEL_LIST:
        if v_id not in vowel_cores:
            continue
        _, vcore = vowel_cores[v_id]
        v_part = vcore[:min(len(vcore), int(target_sr * 0.058))]
        for c_id in sorted(bv.CONSONANTS.values()):
            if (v_id, c_id) in diphones:
                continue
            if c_id in bv.STOP_AFFRICATE_IDS:
                v_dec = v_part.copy()
                fd = min(int(target_sr * 0.020), len(v_dec) // 2)
                v_dec[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
                closure = np.zeros(int(target_sr * 0.024), dtype=np.float32)
                diphones[(v_id, c_id)] = bv._fade_edges(np.concatenate([v_dec, closure]), target_sr, ms=3.0)
                synth_vc += 1
            elif c_id in bv.TAP_GLIDE_IDS:
                v_dec = v_part.copy()
                fd = min(int(target_sr * 0.022), len(v_dec) // 2)
                v_dec[-fd:] *= np.linspace(1.0, 0.15, fd, dtype=np.float32)
                diphones[(v_id, c_id)] = bv._fade_edges(v_dec, target_sr, ms=3.0)
                synth_vc += 1
            elif c_id in cons_onsets:
                _, onset = cons_onsets[c_id]
                c_part = onset[:min(len(onset), int(target_sr * 0.044))]
                diphones[(v_id, c_id)] = bv._fade_edges(
                    bv._crossfade_join(v_part, c_part, int(target_sr * 0.014)), target_sr, ms=3.5
                )
                synth_vc += 1

    for v1 in bv.STRESSED_VOWEL_LIST:
        if v1 not in vowel_cores:
            continue
        _, vc1 = vowel_cores[v1]
        p1_seg = vc1[:min(len(vc1), int(target_sr * 0.068))]
        for v2 in bv.STRESSED_VOWEL_LIST:
            if v1 == v2 or v2 not in vowel_cores or (v1, v2) in diphones:
                continue
            _, vc2 = vowel_cores[v2]
            p2_seg = vc2[:min(len(vc2), int(target_sr * 0.068))]
            diphones[(v1, v2)] = bv._fade_edges(
                bv._crossfade_join(p1_seg, p2_seg, int(target_sr * 0.030)), target_sr, ms=3.5
            )
            synth_vv += 1

    if fill_mirrors:
        mirrored += _mirror_speech_vowels(diphones, bv.VOWEL_STRESS_PAIR, target_sr)

    if progress:
        progress('write')

    src_p = Path(source_path)
    bank_name = src_p.stem if src_p.is_file() else src_p.name
    meta = {
        'source': 'speech_audio',
        'utau_name': bank_name,
        'speech_source': str(source_path),
        'files_count': len(file_records),
        'duration_sec': round(total_dur, 1),
        'aligner': 'textgrid' if textgrid_path else aligner.lower(),
        'dsp_snap': bool(snap_files),
        'dsp_snap_files': len(snap_files),
        'level_f0': bool(level_f0),
        'f0_leveled_diphones': leveled_count,
        'aligned_words': total_words,
        'exact_words': total_exact_words,
        'rejected_low_conf_words': rejected_low_conf,
        'min_word_conf': min_word_conf,
        'srt_files': saved_srts,
        'candidates_scored': candidates_scored,
        'vowel_checks': vowel_checks,
        'chain_edges': chain_edges,
        'snap_limits': clipped_snaps, 'snap_moves': moved_snaps,
        'join_reselections': join_changes, 'join_targets': len(targets),
        'spectral_reselections': sum(x['spectral_rank']!=1 for x in selection), 'vowel_profiles': len(centers),
        'rejected_gaps': rejected_gaps,
        'speaker_baseline_f0_hz': round(speaker_f0, 1),
        'source_diphones': source_diphones,
        'direct_vc_pairs': direct_vc_pairs,
        'synthesized_cv': synth_cv,
        'synthesized_vc': synth_vc,
        'synthesized_vv': synth_vv,
        'borrowed_pairs': borrowed,
        'same_consonant_preferred': preferred_exact,
        'stress_mirror_method': 'edge_trim' if fill_mirrors else 'off',
        'mirrored_unstressed': mirrored,
    }

    parent = os.path.dirname(out_dir)
    parent = parent or '.'
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rozm-speech-', dir=parent) as tmp:
        staged = os.path.join(tmp, 'bank')
        meta = bv._write_rozm_bank(staged, diphones, meta, announce=False, bank_format=fmt, target_sr=target_sr)
        (Path(staged) / 'speech_takes.json').write_text(
            json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')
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
    bv._announce_bank(out_dir, meta)
    return meta
