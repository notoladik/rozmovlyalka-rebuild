#!/usr/bin/env python3
"""
UST Singing Synthesizer for Rozmovlyalka!

Parses standard UTAU .ust project files (UTF-8, Shift-JIS/CP932, CP1251),
converts Russian, Ukrainian, Japanese (Hiragana/Katakana/Romaji, CV/VCV/CVVC),
and English/Arpasing lyrics into Rozmovlyalka diphone chains, aligns every note
to exact musical timing (BPM + 480 PPQ ticks), builds continuous pitch contours
with Mode2 portamento & vibrato, and renders vocals via either built-in
calibrated TD-PSOLA or any external UTAU resampler (.exe + flags).
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as signal

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import phoneme_synth as ps
import prosody as pr
import utau_resampler as ur

try:
    from text_normalizer import transliterate_latin
except ImportError:
    def transliterate_latin(w: str) -> str:
        return w


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass
class UstNote:
    index: int
    length_ticks: int
    lyric: str
    note_num: int  # MIDI (60 = C4)
    tempo: float
    intensity: float = 100.0
    flags: str = ''
    pbs: Optional[Tuple[float, float]] = None  # (start_ms, start_pitch_10c)
    pbw: List[float] = field(default_factory=list)
    pby: List[float] = field(default_factory=list)
    vbr: Optional[Tuple[float, float, float, float, float, float, float]] = None

    @property
    def is_rest(self) -> bool:
        s = self.lyric.strip()
        return (not s) or s.upper() == 'R'

    @property
    def duration_s(self) -> float:
        return max(0.0, self.length_ticks * 60.0 / (max(20.0, self.tempo) * 480.0))


@dataclass
class UstProject:
    path: str
    name: str
    tempo: float
    flags: str
    encoding: str
    notes: List[UstNote]

    @property
    def sung_notes(self) -> List[UstNote]:
        return [n for n in self.notes if not n.is_rest]

    @property
    def total_duration_s(self) -> float:
        return sum(n.duration_s for n in self.notes)

    def pitch_range_midi(self) -> Tuple[int, int]:
        sung = self.sung_notes
        if not sung:
            return 60, 60
        mids = [n.note_num for n in sung]
        return min(mids), max(mids)


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_name(midi: int) -> str:
    names = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
    return f'{names[midi % 12]}{(midi // 12) - 1}'


# --------------------------------------------------------------------------
# .UST Parser (UTF-8 / Shift-JIS CP932 / Windows-1251 auto-detection)
# --------------------------------------------------------------------------
def _decode_ust_bytes(raw: bytes) -> Tuple[str, str]:
    # 1. Explicit BOM or UTF-8 Charset header
    if raw.startswith(b'\xef\xbb\xbf'):
        return raw.decode('utf-8-sig', errors='replace'), 'utf-8-sig'
    head_ascii = raw[:400].decode('ascii', errors='ignore').lower()
    if 'charset=utf-8' in head_ascii or 'charset=utf8' in head_ascii:
        return raw.decode('utf-8', errors='replace'), 'utf-8'

    # 2. Strict UTF-8 check
    try:
        return raw.decode('utf-8'), 'utf-8'
    except UnicodeDecodeError:
        pass

    # 3. Heuristic between Japanese Shift-JIS (cp932) and Russian cp1251
    txt_sjis = None
    try:
        txt_sjis = raw.decode('cp932')
    except UnicodeDecodeError:
        txt_sjis = None
    txt_1251 = raw.decode('cp1251', errors='replace')

    if txt_sjis is not None:
        kana_cnt = sum(1 for ch in txt_sjis if '\u3040' <= ch <= '\u30ff' or '\u4e00' <= ch <= '\u9fff')
        cyr_cnt = sum(1 for ch in txt_1251 if '\u0410' <= ch <= '\u044f' or ch in 'Ёё')
        # Count Cyrillic only inside Lyric= lines to avoid garbage bytes looking like Cyrillic
        lyric_cyr = 0
        for line in txt_1251.splitlines():
            if line.lower().startswith('lyric='):
                lyric_cyr += sum(1 for ch in line[6:] if '\u0410' <= ch <= '\u044f' or ch in 'Ёё')
        lyric_kana = 0
        for line in txt_sjis.splitlines():
            if line.lower().startswith('lyric='):
                lyric_kana += sum(1 for ch in line[6:] if '\u3040' <= ch <= '\u30ff')
        if lyric_kana > 0 and lyric_kana >= lyric_cyr:
            return txt_sjis, 'cp932'
        if kana_cnt > 0 and lyric_cyr == 0:
            return txt_sjis, 'cp932'
        if lyric_cyr > 0 or cyr_cnt > kana_cnt:
            return txt_1251, 'cp1251'
        return txt_sjis, 'cp932'

    return txt_1251, 'cp1251'


def _parse_float_safe(s: str, default: Optional[float] = None) -> Optional[float]:
    s = s.strip()
    if not s or s.lower() == 'null':
        return default
    try:
        return float(s.replace(',', '.'))
    except ValueError:
        return default


def _parse_float_list(s: str) -> List[float]:
    out: List[float] = []
    for part in s.split(','):
        v = _parse_float_safe(part, 0.0)
        out.append(0.0 if v is None else v)
    return out


def parse_ust(path: str) -> UstProject:
    """Parses a .ust file into a structured UstProject."""
    p = Path(path)
    raw = p.read_bytes()
    text, enc = _decode_ust_bytes(raw)

    proj_name = p.stem
    global_tempo = 120.0
    cur_tempo = 120.0
    global_flags = ''
    notes: List[UstNote] = []

    section = ''
    sec_data: Dict[str, str] = {}

    def _flush_section():
        nonlocal proj_name, global_tempo, cur_tempo, global_flags
        if not section:
            return
        if section == '#SETTING':
            if 'ProjectName' in sec_data and sec_data['ProjectName'].strip():
                proj_name = sec_data['ProjectName'].strip()
            t = _parse_float_safe(sec_data.get('Tempo', ''), None)
            if t and t > 10.0:
                global_tempo = t
                cur_tempo = t
            global_flags = sec_data.get('Flags', '').strip()
        elif section.startswith('#') and section[1:].isdigit():
            nt = _parse_float_safe(sec_data.get('Tempo', ''), None)
            if nt and nt > 10.0:
                cur_tempo = nt
            length = int(_parse_float_safe(sec_data.get('Length', '480'), 480) or 480)
            lyric = sec_data.get('Lyric', 'R')
            note_num = int(_parse_float_safe(sec_data.get('NoteNum', '60'), 60) or 60)
            intensity = float(_parse_float_safe(sec_data.get('Intensity', '100'), 100.0) or 100.0)
            flags = sec_data.get('Flags', '').strip()

            pbs = None
            raw_pbs = sec_data.get('PBS', '').strip()
            if raw_pbs and raw_pbs.lower() != 'null':
                parts = re.split(r'[;,]', raw_pbs)
                p0 = _parse_float_safe(parts[0], None) if len(parts) >= 1 else None
                p1 = _parse_float_safe(parts[1], 0.0) if len(parts) >= 2 else 0.0
                if p0 is not None:
                    pbs = (p0, 0.0 if p1 is None else p1)

            pbw = _parse_float_list(sec_data.get('PBW', '')) if sec_data.get('PBW', '').strip() else []
            pby = _parse_float_list(sec_data.get('PBY', '')) if sec_data.get('PBY', '').strip() else []

            vbr = None
            raw_vbr = sec_data.get('VBR', '').strip()
            if raw_vbr and raw_vbr.lower() != 'null':
                vp = _parse_float_list(raw_vbr)
                if len(vp) >= 3 and vp[0] > 0 and vp[1] > 0 and vp[2] > 0:
                    while len(vp) < 7:
                        vp.append(0.0)
                    vbr = (vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6])

            notes.append(UstNote(
                index=len(notes),
                length_ticks=max(1, length),
                lyric=lyric,
                note_num=max(24, min(96, note_num)),
                tempo=cur_tempo,
                intensity=max(0.0, min(200.0, intensity)),
                flags=flags,
                pbs=pbs,
                pbw=pbw,
                pby=pby,
                vbr=vbr,
            ))

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('[') and line.endswith(']'):
            _flush_section()
            section = line[1:-1].strip()
            sec_data = {}
        elif '=' in line:
            k, v = line.split('=', 1)
            sec_data[k.strip()] = v
    _flush_section()

    return UstProject(
        path=str(p),
        name=proj_name,
        tempo=global_tempo,
        flags=global_flags,
        encoding=enc,
        notes=notes,
    )


# --------------------------------------------------------------------------
# Lyrics -> Russian Phonemes (Japanese Kana, Romaji, Russian/Ukrainian, English)
# --------------------------------------------------------------------------
_KATAKANA_OFFSET = ord('ァ') - ord('ぁ')

KANA_TO_RU: Dict[str, str] = {
    # Digraphs (palatalized / yoon) first
    'きゃ': 'кя', 'きゅ': 'кю', 'きょ': 'кё', 'きぇ': 'ке',
    'ぎゃ': 'гя', 'ぎゅ': 'гю', 'ぎょ': 'гё', 'ぎぇ': 'ге',
    'しゃ': 'ша', 'しゅ': 'шу', 'しょ': 'шо', 'しぇ': 'ше',
    'じゃ': 'жа', 'じゅ': 'жу', 'じょ': 'жо', 'じぇ': 'же',
    'ちゃ': 'ча', 'ちゅ': 'чу', 'ちょ': 'чо', 'ちぇ': 'че',
    'にゃ': 'ня', 'にゅ': 'ню', 'にょ': 'нё', 'にぇ': 'не',
    'ひゃ': 'хя', 'ひゅ': 'хю', 'ひょ': 'хё', 'ひぇ': 'хе',
    'びゃ': 'бя', 'びゅ': 'бю', 'びょ': 'бё', 'びぇ': 'бе',
    'ぴゃ': 'пя', 'ぴゅ': 'пю', 'ぴょ': 'пё', 'ぴぇ': 'пе',
    'みゃ': 'мя', 'みゅ': 'мю', 'みょ': 'мё', 'みぇ': 'ме',
    'りゃ': 'ря', 'りゅ': 'рю', 'りょ': 'рё', 'りぇ': 'ре',
    'ふぁ': 'фа', 'ふぃ': 'фи', 'ふぇ': 'фе', 'ふぉ': 'фо',
    'てぃ': 'ти', 'でぃ': 'ди', 'とぅ': 'ту', 'どぅ': 'ду',
    'つぁ': 'ца', 'つぃ': 'ци', 'つぇ': 'це', 'つぉ': 'цо',
    'うぃ': 'ви', 'うぇ': 'ве', 'うぉ': 'во',
    'ゔぁ': 'ва', 'ゔぃ': 'ви', 'ゔぇ': 'ве', 'ゔぉ': 'во', 'ゔ': 'ву',
    'いぇ': 'е', 'すぃ': 'си', 'ずぃ': 'зи',
    # Base monographs
    'あ': 'а', 'い': 'и', 'う': 'у', 'え': 'э', 'お': 'о',
    'ぁ': 'а', 'ぃ': 'и', 'ぅ': 'у', 'ぇ': 'э', 'ぉ': 'о',
    'か': 'ка', 'き': 'ки', 'く': 'ку', 'け': 'ке', 'こ': 'ко',
    'が': 'га', 'ぎ': 'ги', 'ぐ': 'гу', 'げ': 'ге', 'ご': 'го',
    'さ': 'са', 'し': 'ши', 'す': 'су', 'せ': 'се', 'そ': 'со',
    'ざ': 'за', 'じ': 'жи', 'ず': 'зу', 'ぜ': 'зе', 'ぞ': 'зо',
    'た': 'та', 'ち': 'чи', 'つ': 'цу', 'て': 'те', 'と': 'то',
    'だ': 'да', 'ぢ': 'жи', 'づ': 'зу', 'で': 'де', 'ど': 'до',
    'な': 'на', 'に': 'ни', 'ぬ': 'ну', 'ね': 'не', 'но': 'но', 'の': 'но',
    'は': 'ха', 'ひ': 'хи', 'ふ': 'фу', 'へ': 'хе', 'ほ': 'хо',
    'ば': 'ба', 'び': 'би', 'ぶ': 'бу', 'べ': 'бе', 'ぼ': 'бо',
    'ぱ': 'па', 'ぴ': 'пи', 'ぷ': 'пу', 'ぺ': 'пе', 'ぽ': 'по',
    'ま': 'ма', 'み': 'ми', 'む': 'му', 'め': 'ме', 'も': 'мо',
    'や': 'я', 'ゆ': 'ю', 'よ': 'ё', 'ゃ': 'я', 'ゅ': 'ю', 'ょ': 'ё',
    'ら': 'ра', 'り': 'ри', 'る': 'ру', 'れ': 'ре', 'ろ': 'ро',
    'わ': 'ва', 'ゐ': 'ви', 'ゑ': 'ве', 'を': 'о',
    'ん': 'н', 'っ': '',
}

ROMAJI_TO_RU: Dict[str, str] = {
    'kya': 'кя', 'kyu': 'кю', 'kyo': 'кё', 'kye': 'ке',
    'gya': 'гя', 'gyu': 'гю', 'gyo': 'гё',
    'sha': 'ша', 'shu': 'шу', 'sho': 'шо', 'she': 'ше', 'shi': 'ши', 'si': 'си',
    'sya': 'ша', 'syu': 'шу', 'syo': 'шо',
    'ja': 'жа', 'ju': 'жу', 'jo': 'жо', 'je': 'же', 'ji': 'жи', 'zi': 'зи',
    'jya': 'жа', 'jyu': 'жу', 'jyo': 'жо',
    'cha': 'ча', 'chu': 'чу', 'cho': 'чо', 'che': 'че', 'chi': 'чи', 'ti': 'ти',
    'tya': 'ча', 'tyu': 'чу', 'tyo': 'чо',
    'tsa': 'ца', 'tsi': 'ци', 'tsu': 'цу', 'tse': 'це', 'tso': 'цо', 'tu': 'ту',
    'nya': 'ня', 'nyu': 'ню', 'nyo': 'нё', 'nye': 'не',
    'hya': 'хя', 'hyu': 'хю', 'hyo': 'хё',
    'bya': 'бя', 'byu': 'бю', 'byo': 'бё',
    'pya': 'пя', 'pyu': 'пю', 'pyo': 'пё',
    'mya': 'мя', 'myu': 'мю', 'myo': 'мё',
    'rya': 'ря', 'ryu': 'рю', 'ryo': 'рё',
    'fa': 'фа', 'fi': 'фи', 'fu': 'фу', 'fe': 'фе', 'fo': 'фо', 'hu': 'фу',
    'va': 'ва', 'vi': 'ви', 'vu': 'ву', 've': 'ве', 'vo': 'во',
    'wa': 'ва', 'wi': 'ви', 'wu': 'ву', 'we': 'ве', 'wo': 'во',
    'ya': 'я', 'yu': 'ю', 'yo': 'ё', 'ye': 'е',
    'ka': 'ка', 'ki': 'ки', 'ku': 'ку', 'ke': 'ке', 'ko': 'ко',
    'ga': 'га', 'gi': 'ги', 'gu': 'гу', 'ge': 'ге', 'go': 'го',
    'sa': 'са', 'su': 'су', 'se': 'се', 'so': 'со',
    'za': 'за', 'zu': 'зу', 'ze': 'зе', 'zo': 'зо',
    'ta': 'та', 'te': 'те', 'to': 'то',
    'da': 'да', 'di': 'ди', 'du': 'ду', 'de': 'де', 'do': 'до',
    'na': 'на', 'ni': 'ни', 'nu': 'ну', 'ne': 'не', 'no': 'но',
    'ha': 'ха', 'hi': 'хи', 'he': 'хе', 'ho': 'хо',
    'ba': 'ба', 'bi': 'би', 'bu': 'бу', 'be': 'бе', 'bo': 'бо',
    'pa': 'па', 'pi': 'пи', 'pu': 'пу', 'pe': 'пе', 'po': 'по',
    'ma': 'ма', 'mi': 'ми', 'mu': 'му', 'me': 'ме', 'mo': 'мо',
    'ra': 'ра', 'ri': 'ри', 'ru': 'ру', 're': 'ре', 'ro': 'ро',
    'la': 'ла', 'li': 'ли', 'lu': 'лу', 'le': 'ле', 'lo': 'ло',
    'a': 'а', 'i': 'и', 'u': 'у', 'e': 'э', 'o': 'о', 'n': 'н', 'm': 'м',
}

_PITCH_SUFFIX_RE = re.compile(r'[_-]?(?:[A-Ga-g][#b]?\d|[↑↓]+|\*+|!+)$')
_VCV_PREFIX_RE = re.compile(r'^(?:[-aieounAIEOUNаеиоуыэюя]+|\*)\s+')


def _katakana_to_hiragana(s: str) -> str:
    out = []
    for ch in s:
        if 'ァ' <= ch <= 'ヶ':
            out.append(chr(ord(ch) - _KATAKANA_OFFSET))
        else:
            out.append(ch)
    return ''.join(out)


def _extract_last_ru_vowel(ru: str, fallback: str = 'а') -> str:
    for ch in reversed(ru.lower()):
        if ch in ps.RUSSIAN_VOWELS:
            return ch
    return fallback


def lyric_to_russian(raw_lyric: str, prev_vowel_ru: str = 'а') -> Tuple[str, str]:
    """
    Converts a single UST note lyric (Russian, Japanese Kana/Romaji, VCV, English)
    into a Russian syllable string suitable for Rozmovlyalka G2P.
    Returns (russian_syllable, last_vowel_for_legato).
    """
    s = raw_lyric.strip()
    if not s or s.upper() == 'R':
        return '', prev_vowel_ru

    # Pure legato continuation note ('-', 'ー', '+') sustains previous note's vowel
    if s in ('-', 'ー', '―', '—', '+', '〜', '~'):
        return prev_vowel_ru, prev_vowel_ru

    # Strip VCV prefix (e.g. 'a か' -> 'か', '- は' -> 'は', 'o ru' -> 'ru')
    s = _VCV_PREFIX_RE.sub('', s).strip()
    # Strip trailing pitch / voice-color suffixes (e.g. 'か_C4', 'kaC4', 'あ↑')
    s = _PITCH_SUFFIX_RE.sub('', s).strip()
    # Strip leading/trailing decorative markers
    s = s.strip('*_?!~')
    if not s:
        return prev_vowel_ru, prev_vowel_ru

    # 1. Already Russian / Ukrainian Cyrillic
    if any('\u0400' <= ch <= '\u04ff' for ch in s):
        ru = re.sub(r'[^а-яА-ЯёЁіїєІЇЄьъ\']+', '', s).lower()
        if not ru:
            return prev_vowel_ru, prev_vowel_ru
        return ru, _extract_last_ru_vowel(ru, prev_vowel_ru)

    # 2. Japanese Hiragana / Katakana
    hira = _katakana_to_hiragana(s)
    if any('\u3040' <= ch <= '\u309f' or ch == 'ー' for ch in hira):
        parts: List[str] = []
        i = 0
        last_v = prev_vowel_ru
        while i < len(hira):
            if hira[i] == 'ー':
                parts.append(last_v)
                i += 1
                continue
            if i + 2 <= len(hira) and hira[i:i + 2] in KANA_TO_RU:
                chunk = KANA_TO_RU[hira[i:i + 2]]
                parts.append(chunk)
                last_v = _extract_last_ru_vowel(chunk, last_v)
                i += 2
                continue
            if hira[i] in KANA_TO_RU:
                chunk = KANA_TO_RU[hira[i]]
                parts.append(chunk)
                last_v = _extract_last_ru_vowel(chunk, last_v)
                i += 1
                continue
            i += 1
        ru = ''.join(parts)
        if not ru:
            return prev_vowel_ru, prev_vowel_ru
        return ru, _extract_last_ru_vowel(ru, prev_vowel_ru)

    # 3. Romaji / Latin / Arpasing
    low = re.sub(r'[^a-zA-Z]+', '', s).lower()
    if not low:
        return prev_vowel_ru, prev_vowel_ru
    if low in ROMAJI_TO_RU:
        ru = ROMAJI_TO_RU[low]
        return ru, _extract_last_ru_vowel(ru, prev_vowel_ru)

    # Greedy romaji segmentation for multi-mora tokens (e.g. 'kawa', 'suki', 'nyaa')
    parts = []
    i = 0
    matched_all = True
    while i < len(low):
        hit = None
        for ln in (3, 2, 1):
            sub = low[i:i + ln]
            if sub in ROMAJI_TO_RU:
                hit = (ln, ROMAJI_TO_RU[sub])
                break
        if hit:
            parts.append(hit[1])
            i += hit[0]
        else:
            matched_all = False
            break
    if matched_all and parts:
        ru = ''.join(parts)
        return ru, _extract_last_ru_vowel(ru, prev_vowel_ru)

    # English / Arpasing phonetic fallback
    ru = transliterate_latin(low)
    ru = re.sub(r'[^а-яА-ЯёЁіїєІЇЄ]+', '', ru).lower()
    if not ru:
        return prev_vowel_ru, prev_vowel_ru
    return ru, _extract_last_ru_vowel(ru, prev_vowel_ru)


# --------------------------------------------------------------------------
# Voicebank Loading & Single-Note Raw Diphone Synthesis (Duration-Matched!)
# --------------------------------------------------------------------------
def _syllable_to_stressed_tokens(ru_syl: str) -> List[int]:
    """Converts a Russian syllable into phoneme IDs with stressed full vowels for singing."""
    if not ru_syl:
        return []
    # Force stress onto the first vowel so singing uses full, resonant stressed diphones
    chars = list(ru_syl)
    stressed_marked = False
    out_chars = []
    for ch in chars:
        out_chars.append(ch)
        if not stressed_marked and ch in ps.RUSSIAN_VOWELS:
            out_chars.append('\\')
            stressed_marked = True
    toks = ps.russian_to_phonemes(''.join(out_chars), return_repeats=False, normalize=False, auto_stress=False)
    # Strip surrounding pause 40 tokens (we manage note-to-note continuity ourselves)
    core = [p for p in toks if p not in (40, 41)]
    # Upgrade any remaining unstressed vowels in the syllable to full stressed vowels for singing clarity
    return [ps.STRESS_MIRROR[p] if p in ps.UNSTRESSED_VOWEL_IDS else p for p in core]


def _render_note_raw(
    note_phones: List[int],
    prev_phone: int,
    next_phone: int,
    target_samples: int,
    ip: Tuple[int, ...],
    lp: Tuple[int, ...],
    sd: bytes,
    is_hq_bank: bool,
    is_snf1: bool,
    bank_sr: int,
    is_female: bool,
) -> np.ndarray:
    """
    Synthesizes one sung note's diphone sequence at bank_sr and stretches/trims its
    main vowel (or sustained consonant) to match `target_samples` exactly.
    """
    if not note_phones or target_samples <= 32:
        return np.zeros(max(0, target_samples), dtype=np.float32)

    sr_scale = bank_sr / 11025.0

    # Build boundary-aware phoneme sequence: [40] + note_phones + [40]
    # Using clean silence guards prevents awkward inter-note consonant artifacts while
    # phrase-level crossfading seamlessly joins consecutive notes.
    seq = [40] + list(note_phones) + [40]
    chain = ps.build_diphone_chain(seq, lp)

    slices: List[Tuple[int, int, np.ndarray]] = []
    for item in chain:
        p1, p2, idx = item[0], item[1], item[2]
        if idx == -1 or ip[idx] == -1 or lp[idx] <= 0:
            continue
        off = ip[idx]
        ln = lp[idx]
        chunk = sd[off:off + ln]
        if is_hq_bank:
            arr = np.frombuffer(chunk[:len(chunk) - (len(chunk) % 2)], dtype='<i2').astype(np.float32) / 32768.0
        else:
            hdr_len = chunk[0] if is_snf1 else 0
            raw_pcm = np.frombuffer(chunk[hdr_len:], dtype=np.uint8)
            arr = (raw_pcm.astype(np.float32) - 128.0) / 128.0
        if len(arr) > 4:
            slices.append((p1, p2, arr))

    if not slices:
        return np.zeros(target_samples, dtype=np.float32)

    # Drop leading/trailing pure silence slices (40->40) if any slipped in
    slices = [s for s in slices if not (s[0] == 40 and s[1] == 40)]
    if not slices:
        return np.zeros(target_samples, dtype=np.float32)

    # Identify best slice to sustain (prefer V -> 40/41, else C -> V, else V -> C, else sustain consonant)
    sustain_idx = -1
    for i, (p1, p2, _) in enumerate(slices):
        if p1 in ps.VOWEL_SET and p2 in (40, 41):
            sustain_idx = i
            break
    if sustain_idx == -1:
        for i, (p1, p2, _) in enumerate(slices):
            if p1 in ps.VOWEL_SET or p2 in ps.VOWEL_SET:
                sustain_idx = i
    if sustain_idx == -1:
        for i, (p1, p2, _) in enumerate(slices):
            if p1 in ps.CONSONANT_SET:
                sustain_idx = i
                break

    # Compute natural concatenated length
    xfade_samples = int(round(32 * sr_scale))
    raw_len = sum(len(s[2]) for s in slices) - xfade_samples * max(0, len(slices) - 1)
    # Trim excess silence tail on the final release slice when holding into a legato note
    if next_phone != 40 and len(slices) > 0:
        lp1, lp2, larr = slices[-1]
        if lp2 in (40, 41) and len(larr) > int(bank_sr * 0.045):
            # Keep active voiced body, trim dead trailing silence
            pk = float(np.max(np.abs(larr)))
            if pk > 1e-3:
                nz = np.where(np.abs(larr) > pk * 0.06)[0]
                if len(nz) > 0:
                    cut = min(len(larr), int(nz[-1]) + int(bank_sr * 0.012))
                    if cut > int(bank_sr * 0.03):
                        slices[-1] = (lp1, lp2, larr[:cut])
                        raw_len = sum(len(s[2]) for s in slices) - xfade_samples * max(0, len(slices) - 1)

    delta = target_samples - raw_len
    if delta > int(12 * sr_scale) and sustain_idx >= 0:
        sp1, sp2, sarr = slices[sustain_idx]
        if sp1 in ps.VOWEL_SET or sp2 in ps.VOWEL_SET:
            # Cap single-call growth safely while allowing arbitrarily long whole notes
            ext = ps.psola_extend_vowel_samples(
                sarr, sp1, sp2, delta, is_female=is_female, sample_rate=bank_sr
            )
            slices[sustain_idx] = (sp1, sp2, ext)
        elif sp1 in ps.CONSONANT_SET and sp1 not in ps.STOP_IDS:
            ext = ps.psola_extend_consonant_samples(
                sarr, sp1, sp2, delta, is_female=is_female, sample_rate=bank_sr
            )
            slices[sustain_idx] = (sp1, sp2, ext)

    # Concatenate note slices with phase-aligned equal-power Hann crossfade
    combined = list(slices[0][2])
    T_default = int(round((45 if is_female else 74) * sr_scale))
    for p1, p2, nxt in slices[1:]:
        if len(combined) > T_default and len(nxt) > T_default and p1 in ps.VOWEL_SET:
            ref = np.array(combined[-T_default:], dtype=np.float32)
            search = nxt[:min(len(nxt), 2 * T_default)]
            if len(search) >= len(ref):
                best_tau = int(np.argmax(np.correlate(search, ref, mode='valid')))
                if best_tau > 0:
                    nxt = nxt[best_tau:]
        xf = min(xfade_samples, len(combined), len(nxt))
        if xf > 2:
            t = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)
            w_out = np.cos(t)
            w_in = np.sin(t)
            base = len(combined) - xf
            for k in range(xf):
                combined[base + k] = combined[base + k] * w_out[k] + nxt[k] * w_in[k]
            combined.extend(nxt[xf:])
        else:
            combined.extend(nxt)

    out = np.array(combined, dtype=np.float32)

    # Fit exact target_samples (handle fast notes smoothly without losing attack)
    if len(out) > target_samples:
        fade = min(int(bank_sr * 0.015), target_samples // 3)
        out = out[:target_samples].copy()
        if fade > 2 and next_phone == 40:
            out[-fade:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32))
    elif len(out) < target_samples:
        out = np.pad(out, (0, target_samples - len(out)))

    # Smooth micro-envelope on note edges
    fi = min(int(bank_sr * 0.006), len(out) // 4)
    fo = min(int(bank_sr * 0.010), len(out) // 4)
    if fi > 2:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 2:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    return out


# --------------------------------------------------------------------------
# Pitch Contour Builder (MIDI + Mode2 Portamento + Vibrato)
# --------------------------------------------------------------------------
def _build_phrase_pitch_curve(
    phrase_notes: List[Tuple[UstNote, int, int, float]],
    phrase_len: int,
    sample_rate: int,
    ref_f0_hz: float,
    transpose_st: float,
    enable_vibrato: bool = True,
) -> np.ndarray:
    """
    Builds a sample-level semitone curve relative to `ref_f0_hz` for a phrase of
    contiguous sung notes: list of (note, start_sample, end_sample, local_f0_offset_st).
    """
    st_curve = np.zeros(phrase_len, dtype=np.float32)
    if not phrase_notes or phrase_len <= 0:
        return st_curve

    # 1. Stepwise target pitch per note
    note_targets: List[float] = []
    for n, s0, s1, loc_off in phrase_notes:
        hz = midi_to_hz(n.note_num + transpose_st)
        st = 12.0 * math.log2(max(40.0, hz) / max(40.0, ref_f0_hz)) + loc_off
        note_targets.append(st)
        st_curve[s0:s1] = st

    # 2. Natural vocal portamento between adjacent notes (or Mode2 PBS/PBW width)
    for idx in range(1, len(phrase_notes)):
        n_cur, s0, s1, _ = phrase_notes[idx]
        st_prev = note_targets[idx - 1]
        st_cur = note_targets[idx]
        if abs(st_cur - st_prev) < 0.05:
            continue

        # Portamento width in ms: honor UST PBW[0] if reasonable, else smooth 42 ms
        glide_ms = 42.0
        if n_cur.pbw and n_cur.pbw[0] > 2.0:
            glide_ms = float(np.clip(n_cur.pbw[0], 15.0, 140.0))
        half_w = min(int(sample_rate * glide_ms * 0.0005), (s1 - s0) // 3, (s0 - phrase_notes[idx - 1][1]) // 3)
        if half_w >= 8:
            g0 = max(0, s0 - half_w)
            g1 = min(phrase_len, s0 + half_w)
            t = np.linspace(0.0, 1.0, g1 - g0, dtype=np.float32)
            # Cosine S-curve portamento (matches UTAU default Mode2 S-curve!)
            s_w = 0.5 * (1.0 - np.cos(np.pi * t))
            st_curve[g0:g1] = st_prev * (1.0 - s_w) + st_cur * s_w

    # 3. Vibrato (explicit UST VBR or gentle automatic vibrato on long sustained notes >= 420 ms)
    if enable_vibrato:
        for n, s0, s1, _ in phrase_notes:
            ndur_s = (s1 - s0) / float(sample_rate)
            if ndur_s < 0.22:
                continue
            if n.vbr is not None:
                v_len_pct, v_period_ms, v_depth_cents, v_in_pct, v_out_pct, v_phase_pct, _ = n.vbr
                v_frac = float(np.clip(v_len_pct / 100.0, 0.05, 1.0))
                freq_hz = 1000.0 / max(60.0, float(v_period_ms))
                depth_st = float(np.clip(v_depth_cents / 100.0, 0.05, 1.5))
                fi_frac = float(np.clip(v_in_pct / 100.0, 0.05, 0.45))
                fo_frac = float(np.clip(v_out_pct / 100.0, 0.05, 0.45))
                phase0 = 2.0 * math.pi * (v_phase_pct / 100.0)
            elif ndur_s >= 0.42:
                # Subtle natural singing vibrato on the second half of long sustained notes
                v_frac = 0.52
                freq_hz = 5.4
                depth_st = 0.24
                fi_frac = 0.25
                fo_frac = 0.20
                phase0 = 0.0
            else:
                continue

            v_len = int((s1 - s0) * v_frac)
            if v_len < int(sample_rate * 0.10):
                continue
            vs = s1 - v_len
            t = np.arange(v_len, dtype=np.float32) / float(sample_rate)
            env = np.ones(v_len, dtype=np.float32)
            fi_n = max(1, int(v_len * fi_frac))
            fo_n = max(1, int(v_len * fo_frac))
            env[:fi_n] = np.linspace(0.0, 1.0, fi_n, dtype=np.float32)
            env[-fo_n:] = np.minimum(env[-fo_n:], np.linspace(1.0, 0.0, fo_n, dtype=np.float32))
            st_curve[vs:s1] += (depth_st * env * np.sin(2.0 * math.pi * freq_hz * t + phase0)).astype(np.float32)

    return st_curve


# --------------------------------------------------------------------------
# Main UST Singing Renderer
# --------------------------------------------------------------------------
def synthesize_ust(
    project: UstProject,
    voice_dir: str,
    sample_rate: int = 44100,
    transpose: int = 0,
    auto_octave: bool = True,
    resampler: Optional[str] = None,
    resampler_flags: str = '',
    enable_vibrato: bool = True,
    trim_leading_rest: bool = True,
    max_notes: Optional[int] = None,
    is_female: Optional[bool] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Renders a parsed UstProject with any Rozmovlyalka voicebank (snf1/snf2/snf3 or HQ).
    Returns (audio_float32_44100, stats_dict).
    """
    if progress:
        progress('Загружаю войсбанк…')

    is_fem, is_snf1 = ps._detect_voice_flags(voice_dir, is_female_override=is_female)
    is_hq_bank, bank_sr, bank_fmt = ps._detect_bank_storage(voice_dir)
    vmeta = ps._load_voice_meta(voice_dir)

    ip_fn, lp_fn, sd_fn = ('ip2f_hq', 'lp2f_hq', 'Sd2f_hq') if is_hq_bank else ('ip2f', 'lp2f', 'Sd2f')
    with open(os.path.join(voice_dir, ip_fn), 'rb') as f_ip, \
         open(os.path.join(voice_dir, lp_fn), 'rb') as f_lp, \
         open(os.path.join(voice_dir, sd_fn), 'rb') as f_sd:
        ip = struct.unpack('<1764i', f_ip.read())
        lp = struct.unpack('<1764i', f_lp.read())
        sd = f_sd.read()

    resampler_exe = None
    if resampler:
        resampler_exe = ur.resolve_resampler_path(str(resampler))
        if not resampler_exe:
            raise ValueError(f'UTAU ресемплер не найден: {resampler}')

    # Prepare note list (optionally trimming huge leading Rests like 50s intro silence)
    notes = list(project.notes)
    if trim_leading_rest:
        first_sung = next((i for i, n in enumerate(notes) if not n.is_rest), len(notes))
        notes = notes[first_sung:]
    if max_notes is not None and max_notes > 0:
        sung_seen = 0
        clipped = []
        for n in notes:
            clipped.append(n)
            if not n.is_rest:
                sung_seen += 1
                if sung_seen >= max_notes:
                    break
        notes = clipped

    sung_notes = [n for n in notes if not n.is_rest]
    if not sung_notes:
        raise ValueError('В этом .ust файле нет ни одной спетой ноты (только паузы R).')

    # Convert lyrics to Russian syllables & phoneme IDs
    if progress:
        progress(f'Готовлю {len(sung_notes)} нот (текст и дифоны)…')

    prev_v = 'а'
    note_ru: List[str] = []
    note_phones_list: List[List[int]] = []
    for n in notes:
        if n.is_rest:
            note_ru.append('')
            note_phones_list.append([])
        else:
            ru, prev_v = lyric_to_russian(n.lyric, prev_v)
            note_ru.append(ru)
            note_phones_list.append(_syllable_to_stressed_tokens(ru))

    # Build timeline & group contiguous sung notes into phrases (split on Rests or > 5.5s chunks)
    lead_pad_s = 0.12 if trim_leading_rest else 0.0
    cur_t = lead_pad_s
    timeline_items: List[Tuple[UstNote, List[int], int, int]] = []  # (note, phones, s0, s1)
    for n, phones in zip(notes, note_phones_list):
        s0 = int(round(cur_t * sample_rate))
        cur_t += n.duration_s
        s1 = int(round(cur_t * sample_rate))
        timeline_items.append((n, phones, s0, s1))

    total_samples = int(round((cur_t + 0.25) * sample_rate))

    # Group into vocal phrases for smooth pitch continuity and parallel resampler rendering
    phrases: List[List[Tuple[UstNote, List[int], int, int]]] = []
    cur_phrase: List[Tuple[UstNote, List[int], int, int]] = []
    for item in timeline_items:
        n, phones, s0, s1 = item
        if n.is_rest or not phones:
            if cur_phrase:
                phrases.append(cur_phrase)
                cur_phrase = []
            continue
        if cur_phrase and (s1 - cur_phrase[0][2]) > int(5.5 * sample_rate):
            phrases.append(cur_phrase)
            cur_phrase = []
        cur_phrase.append(item)
    if cur_phrase:
        phrases.append(cur_phrase)

    # Render raw note waveforms at bank_sr, upsample to sample_rate, measure bank F0
    raw_phrases: List[Tuple[int, int, np.ndarray, List[Tuple[UstNote, int, int, float]]]] = []
    f0_samples: List[float] = []

    for phr in phrases:
        p_s0 = phr[0][2]
        p_s1 = phr[-1][3]
        p_len = p_s1 - p_s0
        if p_len <= 64:
            continue
        p_buf = np.zeros(p_len, dtype=np.float32)
        p_meta: List[Tuple[UstNote, int, int, float]] = []

        for idx_in_p, (n, phones, s0, s1) in enumerate(phr):
            rel_s0 = s0 - p_s0
            rel_s1 = s1 - p_s0
            n_len_target = rel_s1 - rel_s0
            if n_len_target <= 32:
                continue
            n_len_bank = max(32, int(round(n_len_target * bank_sr / float(sample_rate))))
            prev_p = phr[idx_in_p - 1][1][-1] if (idx_in_p > 0 and phr[idx_in_p - 1][1]) else 40
            next_p = phr[idx_in_p + 1][1][0] if (idx_in_p + 1 < len(phr) and phr[idx_in_p + 1][1]) else 40

            raw_n = _render_note_raw(
                phones, prev_p, next_p, n_len_bank,
                ip, lp, sd, is_hq_bank, is_snf1, bank_sr, is_fem,
            )

            # De-quantize 8-bit 11 kHz banks cleanly & resample to target 44.1 kHz
            if not is_hq_bank and len(raw_n) > 32:
                b_lp, a_lp = signal.butter(4, 4900.0 / (bank_sr / 2.0), btype='lowpass')
                raw_n = signal.filtfilt(b_lp, a_lp, raw_n).astype(np.float32)
            if sample_rate != bank_sr and len(raw_n) > 8:
                g = math.gcd(sample_rate, bank_sr)
                raw_44 = signal.resample_poly(raw_n, sample_rate // g, bank_sr // g).astype(np.float32)
            else:
                raw_44 = raw_n.astype(np.float32)

            if len(raw_44) > n_len_target:
                raw_44 = raw_44[:n_len_target]
            elif len(raw_44) < n_len_target:
                raw_44 = np.pad(raw_44, (0, n_len_target - len(raw_44)))

            # Apply UST Intensity (volume) per note
            vol = float(np.clip(n.intensity / 100.0, 0.15, 1.6))
            raw_44 = raw_44 * vol

            # Measure raw F0 of this note for dead-accurate tuning in TD-PSOLA
            f0_n = ur.estimate_audio_f0_hz(raw_44, sample_rate, is_female=is_fem)
            if f0_n > 55.0:
                f0_samples.append(f0_n)

            # Crossfade seamlessly into phrase buffer (14 ms overlap with previous note)
            ov = min(int(sample_rate * 0.014), rel_s0, len(raw_44) // 3)
            if idx_in_p > 0 and ov > 4:
                w = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                p_buf[rel_s0 - ov:rel_s0] = p_buf[rel_s0 - ov:rel_s0] * (1.0 - w) + raw_44[:ov] * w
                rem = len(raw_44) - ov
                p_buf[rel_s0:rel_s0 + rem] = raw_44[ov:]
            else:
                p_buf[rel_s0:rel_s1] = raw_44

            p_meta.append((n, rel_s0, rel_s1, f0_n))

        raw_phrases.append((p_s0, p_s1, p_buf, p_meta))

    # Determine unified voicebank baseline F0
    if isinstance(vmeta.get('median_f0_hz'), (int, float)) and vmeta['median_f0_hz'] > 55.0:
        bank_f0_hz = float(vmeta['median_f0_hz'])
    elif f0_samples:
        bank_f0_hz = float(np.median(f0_samples))
    else:
        bank_f0_hz = 250.0 if is_fem else 150.0

    # Auto-octave alignment: only shift by ±12/±24 st when song median is > 7.5 st away
    # from the voicebank's native pitch (keeps female voices singing high songs at 0 st
    # while comfortably transposing high songs -12 st for male baritone banks!).
    song_med_midi = float(np.median([n.note_num for n in sung_notes]))
    bank_midi = 69.0 + 12.0 * math.log2(bank_f0_hz / 440.0)
    auto_oct_shift = 0
    if auto_octave:
        diff = bank_midi - song_med_midi
        if abs(diff) >= 7.5:
            auto_oct_shift = int(round(diff / 12.0)) * 12
            auto_oct_shift = max(-24, min(24, auto_oct_shift))
    eff_transpose = int(transpose) + auto_oct_shift

    # Render pitched phrases (either via external UTAU resampler in parallel or built-in TD-PSOLA)
    eff_flags = resampler_flags.strip() or project.flags.strip()
    out = np.zeros(total_samples, dtype=np.float32)
    resamp_ok = 0

    if resampler_exe:
        if progress:
            progress(f'Рендерю {len(raw_phrases)} фраз через {Path(resampler_exe).stem}…')
        note_name, frac_cents = ur.hz_to_utau_note(bank_f0_hz)

        def _render_phr_ext(idx_p: int, p_s0: int, p_s1: int, p_buf: np.ndarray, p_meta, work_dir: str):
            # For external UTAU resamplers, their analyzer tracks input F0 frame-by-frame,
            # so local offset is 0 and pitchbend targets exact MIDI notes relative to bank_f0_hz!
            meta_zero = [(n, rs0, rs1, 0.0) for (n, rs0, rs1, _f0) in p_meta]
            st_c = _build_phrase_pitch_curve(
                meta_zero, len(p_buf), sample_rate, bank_f0_hz, eff_transpose, enable_vibrato=enable_vibrato
            )
            rendered = ur._render_single_chunk(
                p_buf, st_c, sample_rate, resampler_exe,
                note_name, frac_cents, eff_flags, work_dir, idx_p, timeout_s=45.0
            )
            return p_s0, p_s1, p_buf, p_meta, rendered

        with tempfile.TemporaryDirectory(prefix='rozm_ust_sing_') as work_dir:
            with ThreadPoolExecutor(max_workers=min(4, max(1, len(raw_phrases)))) as pool:
                futs = [
                    pool.submit(_render_phr_ext, i, s0, s1, buf, meta, work_dir)
                    for i, (s0, s1, buf, meta) in enumerate(raw_phrases)
                ]
                for fut in futs:
                    p_s0, p_s1, p_buf, p_meta, rendered = fut.result()
                    if rendered is not None and len(rendered) == len(p_buf):
                        out[p_s0:p_s1] += rendered
                        resamp_ok += 1
                    else:
                        # Graceful per-phrase fallback to built-in TD-PSOLA
                        out[p_s0:p_s1] += _render_phrase_psola(
                            p_buf, p_meta, sample_rate, bank_f0_hz, eff_transpose, is_fem, enable_vibrato
                        )
    else:
        if progress:
            progress(f'Пою {len(raw_phrases)} фраз (TD-PSOLA)…')
        for p_s0, p_s1, p_buf, p_meta in raw_phrases:
            out[p_s0:p_s1] += _render_phrase_psola(
                p_buf, p_meta, sample_rate, bank_f0_hz, eff_transpose, is_fem, enable_vibrato
            )

    # Studio mastering pass (HPF, BWE for 11kHz banks, EQ, peak normalize)
    if len(out) > 256 and float(np.max(np.abs(out))) > 1e-4:
        b_hp, a_hp = signal.butter(2, 40.0 / (sample_rate / 2.0), btype='highpass')
        out = signal.filtfilt(b_hp, a_hp, out).astype(np.float32)
        if not is_hq_bank and sample_rate >= 22050:
            out = ps.apply_bandwidth_extension(out, sample_rate=sample_rate, air_level_db=-20.0)
        if sample_rate >= 22050:
            out = ps.apply_vocal_eq(out, sample_rate=sample_rate, is_female=is_fem)
        pk = float(np.max(np.abs(out)))
        if pk > 1e-4:
            out = out * (0.891 / pk)

    # Preview of converted lyrics
    preview_syls = [r for r in note_ru if r][:28]
    stats = {
        'project_name': project.name,
        'tempo': project.tempo,
        'encoding': project.encoding,
        'total_notes': len(notes),
        'sung_notes': len(sung_notes),
        'phrases': len(raw_phrases),
        'duration_s': len(out) / float(sample_rate),
        'bank_f0_hz': bank_f0_hz,
        'auto_octave_shift': auto_oct_shift,
        'effective_transpose': eff_transpose,
        'resampler': Path(resampler_exe).stem if resampler_exe else 'TD-PSOLA',
        'resampler_phrases_ok': resamp_ok,
        'lyrics_preview': ' '.join(preview_syls) + ('…' if len(sung_notes) > 28 else ''),
    }
    return out.astype(np.float32), stats


def _render_phrase_psola(
    p_buf: np.ndarray,
    p_meta: List[Tuple[UstNote, int, int, float]],
    sample_rate: int,
    bank_f0_hz: float,
    eff_transpose: int,
    is_female: bool,
    enable_vibrato: bool,
) -> np.ndarray:
    """Renders a phrase with calibrated per-note F0 tuning through TD-PSOLA."""
    calibrated: List[Tuple[UstNote, int, int, float]] = []
    for n, rs0, rs1, f0_n in p_meta:
        # Calibrate each note's measured raw F0 against bank_f0_hz so every diphone sings in tune!
        if 0.65 * bank_f0_hz <= f0_n <= 1.55 * bank_f0_hz:
            loc_off = 12.0 * math.log2(bank_f0_hz / f0_n)
            loc_off = float(np.clip(loc_off, -4.5, 4.5))
        else:
            loc_off = 0.0
        calibrated.append((n, rs0, rs1, loc_off))

    st_c = _build_phrase_pitch_curve(
        calibrated, len(p_buf), sample_rate, bank_f0_hz, eff_transpose, enable_vibrato=enable_vibrato
    )
    ratio_c = np.power(2.0, st_c / 12.0).astype(np.float32)
    return pr._td_psola_pitch_contour(
        p_buf, ratio_c, sample_rate=sample_rate, is_female=is_female,
        blend_left=True, blend_right=True, min_ratio=0.45, max_ratio=2.35,
    )


def discover_ust_files() -> List[Tuple[str, Path]]:
    """Finds sample .ust project files in common local directories."""
    roots = [
        Path(r'D:\Soft\OpenUtau-win-x64'),
        Path(r'D:\Soft\OpenUtau-win-x64\Export'),
        TOOLS_DIR.parent / 'test_results',
    ]
    found: List[Tuple[str, Path]] = []
    seen = set()
    for base in roots:
        if not base.is_dir():
            continue
        try:
            for p in sorted(base.glob('*.ust')):
                key = os.path.normcase(str(p.resolve()))
                if key not in seen:
                    seen.add(key)
                    found.append((p.stem, p))
        except OSError:
            continue
    return found


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description='Sing an UTAU .ust project with a Rozmovlyalka voicebank!')
    parser.add_argument('ust', help='Path to .ust file')
    parser.add_argument('--voice', default='snf1', help='Built-in voice name (snf1/snf2/snf3)')
    parser.add_argument('--voice-dir', default=None, help='Explicit path to any voicebank folder (overrides --voice)')
    parser.add_argument('--output', '-o', default='ust_song.wav', help='Output WAV path')
    parser.add_argument('--transpose', type=int, default=0, help='Manual transpose in semitones (-24..+24)')
    parser.add_argument('--no-auto-octave', action='store_true', help='Disable automatic octave fitting to voicebank F0')
    parser.add_argument('--resampler', default=None, help='Optional UTAU resampler name or .exe path (e.g. moresampler)')
    parser.add_argument('--resampler-flags', default='', help='Optional UTAU resampler flags (e.g. "g-5 bre20")')
    parser.add_argument('--no-vibrato', action='store_true', help='Disable vibrato')
    parser.add_argument('--keep-leading-rest', action='store_true', help='Keep leading silence (R) for exact backing-track sync')
    parser.add_argument('--max-notes', type=int, default=None, help='Limit to first N sung notes (for quick preview)')
    args = parser.parse_args()

    vdir = args.voice_dir or str(TOOLS_DIR.parent / 'original' / args.voice)
    proj = parse_ust(args.ust)
    lo, hi = proj.pitch_range_midi()
    print(f'UST:       {proj.name} ({proj.encoding}, BPM={proj.tempo:.1f}, notes={len(proj.sung_notes)}, range={midi_to_name(lo)}..{midi_to_name(hi)})')

    audio, stats = synthesize_ust(
        proj,
        vdir,
        transpose=args.transpose,
        auto_octave=not args.no_auto_octave,
        resampler=args.resampler,
        resampler_flags=args.resampler_flags,
        enable_vibrato=not args.no_vibrato,
        trim_leading_rest=not args.keep_leading_rest,
        max_notes=args.max_notes,
        progress=lambda msg: print('  ->', msg),
    )

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 32767.0, -32767, 32767).astype('<i2')
    with wave.open(str(out_p), 'wb') as wf:
        wf.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
        wf.writeframes(pcm.tobytes())

    print(
        f"Saved:     {out_p} ({stats['duration_s']:.2f}s, engine={stats['resampler']}, "
        f"bankF0={stats['bank_f0_hz']:.0f}Hz, shift={stats['effective_transpose']:+d}st)"
    )
    print(f"Lyrics:    {stats['lyrics_preview']}")


if __name__ == '__main__':
    main()
