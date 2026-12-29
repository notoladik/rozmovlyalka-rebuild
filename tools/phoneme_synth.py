#!/usr/bin/env python3
"""
Rozmovlyalka Phoneme Synthesizer & Russian-to-Rozmovlyalka G2P mapper.
Features:
  - Repeated/prolonged vowel vocalization ('аааааааааа', 'привеееет', 'ураааааа!')
  - Studio-grade audio mastering pipeline:
      * Pitch-synchronous phase alignment at voiced diphone junctions
      * Equal-power Hann crossfading
      * Spectral Bandwidth Extension (BWE / harmonic air exciter 5.2 - 10.5 kHz)
      * Vocal Warmth & Intelligibility parametric EQ
      * Dynamic downward expander / noise gate (eliminates 8-bit pause hiss)
      * Polyphase band-limited sinc upsampling (44.1 kHz, 16-bit PCM)
      * Peak normalization (-1.0 dBFS)
  - Fixed voice header bug for snf2 (Стьопа) and snf3 (Руся)
"""

import os
import sys
import struct
import wave
import argparse
import numpy as np
import scipy.signal as signal

try:
    from text_normalizer import normalize_text_for_speech
except ImportError:
    try:
        from tools.text_normalizer import normalize_text_for_speech
    except ImportError:
        def normalize_text_for_speech(t): return t

try:
    from auto_stressor import apply_auto_stress
except ImportError:
    try:
        from tools.auto_stressor import apply_auto_stress
    except ImportError:
        def apply_auto_stress(t): return t

try:
    from prosody import (
        SegmentSpan,
        ClauseInfo,
        PAUSE_TARGET_MS,
        FINAL_LENGTHEN_MS,
        EMOTIONAL_LENGTHEN_KINDS,
        PROSODY_PRESETS,
        apply_prosody,
    )
except ImportError:
    from tools.prosody import (
        SegmentSpan,
        ClauseInfo,
        PAUSE_TARGET_MS,
        FINAL_LENGTHEN_MS,
        EMOTIONAL_LENGTHEN_KINDS,
        PROSODY_PRESETS,
        apply_prosody,
    )

# --------------------------------------------------------------------------
# 42 Phonemes definition
# --------------------------------------------------------------------------
PHONEMES = [
    # 0..5: Stressed vowels
    (0,  0xd2, 'А́', 'stressed [a]'),
    (1,  0xd3, 'Е́', 'stressed [ɛ]'),
    (2,  0xd4, 'И́', 'stressed [ɪ] / [ɨ]'),
    (3,  0xd5, 'І́', 'stressed [i]'),
    (4,  0xd6, 'О́', 'stressed [ɔ]'),
    (5,  0xd7, 'У́', 'stressed [u]'),

    # 6..13: Soft (palatalized) consonants
    (6,  0xd8, 'д’', 'palatalized [dʲ]'),
    (7,  0xd9, 'з’', 'palatalized [zʲ]'),
    (8,  0xda, 'л’', 'palatalized [lʲ]'),
    (9,  0xdb, 'н’', 'palatalized [nʲ]'),
    (10, 0xdc, 'р’', 'palatalized [rʲ]'),
    (11, 0xdd, 'с’', 'palatalized [sʲ]'),
    (12, 0xde, 'т’', 'palatalized [tʲ]'),
    (13, 0xdf, 'ц’', 'palatalized [tsʲ]'),

    # 14..38: Hard consonants & unstressed vowels (CP1251 0xe0..0xf8)
    (14, 0xe0, 'а',  'unstressed [a]'),
    (15, 0xe1, 'б',  'consonant [b]'),
    (16, 0xe2, 'в',  'consonant [w]/[v]'),
    (17, 0xe3, 'г',  'voiced glottal [ɦ]'),
    (18, 0xe4, 'д',  'consonant [d]'),
    (19, 0xe5, 'е',  'unstressed [ɛ]'),
    (20, 0xe6, 'ж',  'consonant [ʒ]'),
    (21, 0xe7, 'з',  'consonant [z]'),
    (22, 0xe8, 'и',  'unstressed [ɪ] / [ɨ]'),
    (23, 0xe9, 'й',  'glide [j]'),
    (24, 0xea, 'к',  'consonant [k]'),
    (25, 0xeb, 'л',  'consonant [l]'),
    (26, 0xec, 'м',  'consonant [m]'),
    (27, 0xed, 'н',  'consonant [n]'),
    (28, 0xee, 'о',  'unstressed [ɔ]'),
    (29, 0xef, 'п',  'consonant [p]'),
    (30, 0xf0, 'р',  'consonant [r]'),
    (31, 0xf1, 'с',  'consonant [s]'),
    (32, 0xf2, 'т',  'consonant [t]'),
    (33, 0xf3, 'у',  'unstressed [u]'),
    (34, 0xf4, 'ф',  'consonant [f]'),
    (35, 0xf5, 'х',  'consonant [x]'),
    (36, 0xf6, 'ц',  'consonant [ts]'),
    (37, 0xf7, 'ч',  'consonant [tʃ]'),
    (38, 0xf8, 'ш',  'consonant [ʃ]'),

    # 39..41: Special & pause
    (39, 0xf9, 'і',  'unstressed [i]'),
    (40, 0xfa, '_',  'pause / silence'),
    (41, 0xfb, '._', 'sentence-ending pause'),
]

PHONEME_MAP = {p[2]: p[0] for p in PHONEMES}
NAME_TO_IDX = {p[2].lower(): p[0] for p in PHONEMES}

SOFT_PAIRS = {
    'д': 6,   # д’
    'з': 7,   # з’
    'л': 8,   # л’
    'н': 9,   # н’
    'р': 10,  # р’
    'с': 11,  # с’
    'т': 12,  # т’
    'ц': 13,  # ц’
}

HARD_CONSONANTS = {
    'б': 15, 'в': 16, 'г': 17, 'д': 18, 'ж': 20, 'з': 21,
    'й': 23, 'к': 24, 'л': 25, 'м': 26, 'н': 27, 'п': 29,
    'р': 30, 'с': 31, 'т': 32, 'ф': 34, 'х': 35, 'ц': 36,
    'ч': 37, 'ш': 38,
}

VOWELS_STRESSED = {
    'а': 0, 'я': 0,
    'э': 1, 'е': 1,
    'ы': 2, 'и': 3,
    'о': 4, 'ё': 4,
    'у': 5, 'ю': 5,
}

VOWELS_UNSTRESSED = {
    'а': 14, 'я': 14,
    'э': 19, 'е': 19,
    'ы': 22, 'и': 39,
    'о': 28, 'ё': 4,
    'у': 33, 'ю': 33,
}

IOTATED_VOWELS = {'е', 'ё', 'ю', 'я'}
RUSSIAN_VOWELS = set('аеёиоуыэюяіїє')

STRESSED_VOWEL_IDS = {0, 1, 2, 3, 4, 5}
UNSTRESSED_VOWEL_IDS = {14, 19, 22, 28, 33, 39}
VOWEL_SET = STRESSED_VOWEL_IDS | UNSTRESSED_VOWEL_IDS
FRICATIVE_IDS = {7, 11, 16, 20, 21, 31, 34, 35, 38}          # з', с', в, ж, з, с, ф, х, ш
AFFRICATE_IDS = {13, 36, 37}                                  # ц', ц, ч
STOP_IDS = {6, 12, 15, 17, 18, 24, 29, 32}                    # д', т', б, г, д, к, п, т
VOICED_STOP_IDS = {6, 15, 17, 18}                             # д', б, г, д
NASAL_GLIDE_IDS = {8, 9, 23, 25, 26, 27}                      # л', н', й, л, м, н
TRILL_IDS = {10, 30}                                          # р', р
CONSONANT_SET = FRICATIVE_IDS | AFFRICATE_IDS | STOP_IDS | NASAL_GLIDE_IDS | TRILL_IDS
# Plosive stop letters stay unmerged when repeated ('пппппривет', 'кккккак', 'тттттак')
# so repeated bursts play out rhythmically as a fun stutter effect in all modes.
STOP_CHARS = {'п', 'б', 'т', 'д', 'к', 'г', 'ґ'}

def russian_to_phonemes(text, return_repeats=False, normalize=True, auto_stress=True, return_meta=False):
    """
    Translates Russian / Ukrainian accented text to Rozmovlyalka phoneme IDs.
    Supports prolonged repeated vowels (e.g. 'аааааааааа', 'привеееет').
    Expands numbers, times, percentages, currency, and Latin words (normalize=True).
    Places automatic stress marks on Russian and Ukrainian words (auto_stress=True).
    Stress mark: backslash '\\' or acute accent after the stressed vowel.
    When return_meta=True, returns (tokens, meta) where meta['clause_breaks'] maps
    pause token indices to punctuation boundary kinds ('comma', 'dash', 'period',
    'question', 'exclamation', 'combo', 'ellipsis').
    """
    if normalize:
        text = normalize_text_for_speech(text)
    if auto_stress:
        text = apply_auto_stress(text)
    text = text.lower()
    n = len(text)
    i = 0
    parsed_chars = []
    paren_depth = 0

    while i < n:
        ch = text[i]

        # Emoticons with eyes: :), :-), ;), =), :(, :-(, =( (and multiple brackets :))) / :((()
        if ch in (':', ';', '='):
            j = i + 1
            if j < n and text[j] == '-':
                j += 1
            if j < n and text[j] in (')', '('):
                bch = text[j]
                cnt = 0
                while j < n and text[j] == bch:
                    cnt += 1
                    j += 1
                parsed_chars.append(('SMILE' if bch == ')' else 'SAD', False, cnt))
                i = j
                continue

        # Closing brackets: '))' / ')))' = smile; single ')' closes open '(' or acts as smile
        if ch == ')':
            j = i
            while j < n and text[j] == ')':
                j += 1
            cnt = j - i
            if cnt >= 2:
                parsed_chars.append(('SMILE', False, cnt))
            elif paren_depth > 0:
                paren_depth -= 1
                parsed_chars.append((',', False, 1))
            else:
                parsed_chars.append(('SMILE', False, 1))
            i = j
            continue

        # Opening brackets: '((' / '(((' = sad; single '(' opens normal parens if paired before a word, else sad
        if ch == '(':
            j = i
            while j < n and text[j] == '(':
                j += 1
            cnt = j - i
            if cnt >= 2:
                parsed_chars.append(('SAD', False, cnt))
            else:
                next_ch = text[j] if j < n else ''
                has_closing = (')' in text[j:])
                if next_ch and (next_ch.isalnum() or next_ch in ('"', '«', '„')) and has_closing:
                    paren_depth += 1
                    parsed_chars.append((' ', False, 1))
                else:
                    parsed_chars.append(('SAD', False, 1))
            i = j
            continue

        # Tilde '~' / '~~' / '~~~': playful sing-song wave intonation
        if ch == '~':
            j = i
            while j < n and text[j] == '~':
                j += 1
            parsed_chars.append(('~', False, j - i))
            i = j
            continue

        # Multi-character punctuation tokens first ('...', '?!', '!?')
        if ch == '…':
            parsed_chars.append(('…', False, 1))
            i += 1
            continue
        if ch == '.' and i + 2 < n and text[i+1] == '.' and text[i+2] == '.':
            while i < n and text[i] == '.':
                i += 1
            parsed_chars.append(('…', False, 1))
            continue
        if ch in ('?', '!') and i + 1 < n and text[i+1] in ('?', '!') and text[i+1] != ch:
            while i < n and text[i] in ('?', '!'):
                i += 1
            parsed_chars.append(('?!', False, 1))
            continue

        if ch in (' ', '-', '—', '–', '\n', '\t', ',', ';', ':', '.', '!', '?'):
            parsed_chars.append((ch, False, 1))
            i += 1
            continue

        is_stressed = False
        if i + 1 < n and text[i+1] in ('\\', '\'', '́'):
            is_stressed = True
            i += 2
        elif ch in ('ё', 'є', 'ї'):
            is_stressed = True
            i += 1
        else:
            i += 1

        repeat_count = 1
        if ch in RUSSIAN_VOWELS:
            while i < n and text[i] == ch:
                repeat_count += 1
                i += 1
                if i < n and text[i] in ('\\', '\'', '́'):
                    is_stressed = True
                    i += 1
            if repeat_count > 1:
                is_stressed = True
        elif (ch in HARD_CONSONANTS or ch in SOFT_PAIRS or ch == 'щ') and ch not in STOP_CHARS:
            while i < n and text[i] == ch:
                repeat_count += 1
                i += 1

        parsed_chars.append((ch, is_stressed, repeat_count))

    tokens = [(40, 1)]
    clause_breaks = {}  # token_idx of pause node -> boundary kind
    idx = 0
    m = len(parsed_chars)

    _BREAK_PRIO = {
        'comma': 1, 'dash': 2, 'period': 3,
        'exclamation': 4, 'question': 4, 'ellipsis': 5, 'combo': 6,
        'smile': 6, 'sad': 6, 'tilde': 6,
        'smile_strong': 7, 'sad_strong': 7, 'tilde_strong': 7,
    }

    def _mark_break(kind):
        # Record stronger punctuation if consecutive punctuation collapses onto one node
        cur_idx = len(tokens) - 1
        prev = clause_breaks.get(cur_idx)
        if prev is None or _BREAK_PRIO.get(kind, 0) >= _BREAK_PRIO.get(prev, 0):
            clause_breaks[cur_idx] = kind

    while idx < m:
        ch, stressed, repeats = parsed_chars[idx]

        if ch in (',', ';'):
            if tokens[-1][0] != 40:
                tokens.append((40, 1))
            _mark_break('comma')
            idx += 1
            continue

        if ch in (':', '—', '–'):
            if tokens[-1][0] != 40:
                tokens.append((40, 1))
            _mark_break('dash')
            idx += 1
            continue

        if ch in ('.', '!', '?', '…', '?!', 'SMILE', 'SAD', '~'):
            if ch == 'SMILE':
                bkind = 'smile_strong' if repeats >= 2 else 'smile'
            elif ch == 'SAD':
                bkind = 'sad_strong' if repeats >= 2 else 'sad'
            elif ch == '~':
                bkind = 'tilde_strong' if repeats >= 2 else 'tilde'
            else:
                kind_map = {
                    '.': 'period',
                    '!': 'exclamation',
                    '?': 'question',
                    '…': 'ellipsis',
                    '?!': 'combo',
                }
                bkind = kind_map[ch]
            if tokens[-1][0] != 40:
                tokens.append((40, 1))
                _mark_break(bkind)
                tokens.append((40, 2))
            elif len(tokens) < 2 or tokens[-2][0] != 40:
                _mark_break(bkind)
                tokens.append((40, 2))
            else:
                # Consecutive sentence-ending punctuation ('..', '!!', '!)))', '...((('): upgrade existing break
                prev_idx = len(tokens) - 2
                if _BREAK_PRIO.get(bkind, 0) >= _BREAK_PRIO.get(clause_breaks.get(prev_idx, ''), 0):
                    clause_breaks[prev_idx] = bkind
            idx += 1
            continue

        if ch in (' ', '-', '\n', '\t'):
            if tokens[-1][0] != 40:
                tokens.append((40, 1))
            idx += 1
            continue

        if ch == 'ь':
            # Separating soft sign before a vowel ('семья', 'друзья', 'воробьи', 'вьюга') inserts 'й' (23)
            if idx + 1 < m and parsed_chars[idx+1][0] in (IOTATED_VOWELS | {'и', 'і', 'є', 'ї'}):
                tokens.append((23, 1))
            idx += 1
            continue

        if ch in ('ъ', '\''):
            if idx + 1 < m and parsed_chars[idx+1][0] in (IOTATED_VOWELS | {'и', 'і', 'є', 'ї'}):
                tokens.append((23, 1))
            idx += 1
            continue

        if ch == 'щ':
            tokens.append((38, repeats))
            tokens.append((37, 1))
            idx += 1
            continue

        if ch in HARD_CONSONANTS or ch in SOFT_PAIRS:
            next_ch = parsed_chars[idx+1][0] if idx + 1 < m else ''
            # 'ц' is hard before 'и'/'е' in Russian ('цирк', 'цена'), soft before 'ь', 'і', 'я', 'ю'
            if ch == 'ц':
                is_softened = (next_ch in ('ь', 'і', 'я', 'ю', 'є', 'ї'))
            else:
                is_softened = (next_ch == 'ь' or next_ch in ('и', 'е', 'ё', 'ю', 'я', 'і', 'є', 'ї'))
            if is_softened and ch in SOFT_PAIRS:
                tokens.append((SOFT_PAIRS[ch], repeats))
            else:
                tokens.append((HARD_CONSONANTS.get(ch, 18), repeats))
            idx += 1
            continue

        prev_is_consonant = False
        if tokens and tokens[-1][0] not in (40, 0, 1, 2, 3, 4, 5, 14, 19, 22, 28, 33, 39):
            prev_is_consonant = True

        if ch in IOTATED_VOWELS and not prev_is_consonant:
            tokens.append((23, 1))
            p_id = VOWELS_STRESSED[ch] if stressed else VOWELS_UNSTRESSED[ch]
            tokens.append((p_id, repeats))
            idx += 1
            continue

        if ch == 'и':
            # After always-hard 'ж', 'ш', 'ц', Russian 'и' sounds as [ɨ] ('ы': 2/22)
            prev_char = parsed_chars[idx-1][0] if idx > 0 else ''
            if prev_char in ('ж', 'ш', 'ц'):
                p_id = 2 if stressed else 22
            else:
                p_id = 3 if stressed else 39
            tokens.append((p_id, repeats))
            idx += 1
            continue

        if ch in VOWELS_STRESSED:
            p_id = VOWELS_STRESSED[ch] if stressed else VOWELS_UNSTRESSED[ch]
            tokens.append((p_id, repeats))
            idx += 1
            continue

        if ch == 'і':
            p_id = 3 if stressed else 39
            tokens.append((p_id, repeats))
            idx += 1
            continue
        if ch == 'ї':
            tokens.append((23, 1))
            tokens.append((3, repeats))
            idx += 1
            continue
        if ch == 'є':
            if not prev_is_consonant:
                tokens.append((23, 1))
            p_id = 1 if stressed else 19
            tokens.append((p_id, repeats))
            idx += 1
            continue

        idx += 1

    # Guarantee a two-node pause at the end so speech finishes with
    # the release diphone (last -> 40) AND the silence diphone (40 -> 40)
    while len(tokens) > 1 and tokens[-1][0] == 40 and tokens[-2][0] == 40:
        popped_idx = len(tokens) - 1
        clause_breaks.pop(popped_idx, None)
        tokens.pop()
    if tokens[-1][0] != 40:
        tokens.append((40, 1))
        clause_breaks[len(tokens) - 1] = 'period'
    elif (len(tokens) - 1) not in clause_breaks and (len(tokens) - 2) not in clause_breaks:
        clause_breaks[len(tokens) - 1] = 'period'
    tokens.append((40, 1))

    if return_meta:
        # Remove any leading index 0 marker if utterance started with punctuation
        clause_breaks = {k: v for k, v in clause_breaks.items() if 0 < k < len(tokens)}
        return tokens, {'clause_breaks': clause_breaks}

    if return_repeats:
        return tokens
    return [t[0] for t in tokens]

STRESS_MIRROR = {0: 14, 14: 0, 1: 19, 19: 1, 2: 22, 22: 2, 3: 39, 39: 3, 4: 28, 28: 4, 5: 33, 33: 5}
SOFT_HARD_MIRROR = {6: 18, 18: 6, 7: 21, 21: 7, 8: 25, 25: 8, 9: 27, 27: 9, 10: 30, 30: 10, 11: 31, 31: 11, 12: 32, 32: 12, 13: 36, 36: 13}
VOWEL_NEAREST = {2: 3, 22: 39, 3: 2, 39: 22}


def build_diphone_chain(phoneme_input, lp_table, clause_breaks=None, return_meta=False):
    """
    Transforms phonemes into executable diphone chain with full fallback bridging
    for incomplete soundbanks (such as snf2 / Стьопа).
    When return_meta=True, returns (chain, chain_meta, clause_kinds) where
    chain_meta[k] = (clause_id, end_kind_or_None, pause_kind_or_None).
    """
    if len(phoneme_input) > 0 and isinstance(phoneme_input[0], tuple):
        nodes = phoneme_input
    else:
        nodes = [(p, 1) for p in phoneme_input]

    cbreaks = clause_breaks or {}
    chain = []
    chain_meta = []
    clause_kinds = {}
    clause_id = 0
    i = 0
    n = len(nodes)

    def _emit(item, cid, ekind=None, pkind=None):
        chain.append(item)
        chain_meta.append((cid, ekind, pkind))

    while i < n - 1:
        p1, rep1 = nodes[i]
        p2, rep2 = nodes[i+1]
        idx = p1 * 42 + p2

        # Determine if this transition closes a clause or carries its silence pause
        ekind = cbreaks.get(i + 1) if (p1 != 40 and p2 == 40) else None
        pkind = None
        if p1 == 40 and p2 == 40 and i in cbreaks:
            pkind = cbreaks[i]
        elif ekind in ('comma', 'dash'):
            # Commas/dashes have a single pause node (no 40->40 diphone), so pad after p1->40
            pkind = ekind

        if ekind is not None:
            clause_kinds[clause_id] = ekind

        extra_p2 = (rep2 - 1) if (p2 in VOWEL_SET and rep2 > 1) else 0
        extra_p1 = (rep1 - 1) if (p1 in VOWEL_SET and rep1 > 1) else 0
        extra_v = extra_p2 or (extra_p1 if p2 in (40, 41) else 0)
        extra_c = (rep1 - 1) if (p1 in CONSONANT_SET and rep1 > 1) else 0

        emitted = False

        # Sentence-ending cadence diphone '._' (41) if supported (e.g. snf2)
        if p1 != 40 and p2 == 40 and (i + 2 < n and nodes[i+2][0] == 40):
            idx_41 = p1 * 42 + 41
            if lp_table[idx_41] > 0:
                _emit((p1, 41, idx_41, extra_v, extra_c), clause_id, ekind, pkind)
                emitted = True

        # 1. Direct match
        if not emitted and lp_table[idx] > 0:
            _emit((p1, p2, idx, extra_v, extra_c), clause_id, ekind, pkind)
            emitted = True

        # 2. Phonetic near-match (soft/hard or stress mirror, or _ -> и => _ -> і)
        if not emitted:
            alt_pairs = []
            if p1 == 40 and p2 in VOWEL_NEAREST:
                alt_pairs.append((40, VOWEL_NEAREST[p2]))
            if p1 == 40 and p2 in STRESS_MIRROR:
                alt_pairs.append((40, STRESS_MIRROR[p2]))
            if p1 != 40 and p2 != 40:
                if p1 in SOFT_HARD_MIRROR:
                    alt_pairs.append((SOFT_HARD_MIRROR[p1], p2))
                if p2 in STRESS_MIRROR:
                    alt_pairs.append((p1, STRESS_MIRROR[p2]))
                if p2 in SOFT_HARD_MIRROR:
                    alt_pairs.append((p1, SOFT_HARD_MIRROR[p2]))
                if p1 in STRESS_MIRROR:
                    alt_pairs.append((STRESS_MIRROR[p1], p2))
                if p1 in SOFT_HARD_MIRROR and p2 in STRESS_MIRROR:
                    alt_pairs.append((SOFT_HARD_MIRROR[p1], STRESS_MIRROR[p2]))

            for a, b in alt_pairs:
                alt_idx = a * 42 + b
                if lp_table[alt_idx] > 0:
                    _emit((a, b, alt_idx, extra_v, extra_c), clause_id, ekind, pkind)
                    emitted = True
                    break

        # 3. Initial/post-pause voiceless stop without 40->C attack (snf2/snf3):
        #    silence before stop is its natural occlusion; next step emits C->next or C->40.
        if not emitted and p1 == 40 and p2 not in VOWEL_SET and p2 not in (40, 41):
            emitted = True

        # 4. General bridge through pause 40 (handles C->C, V->voiceless_stop, etc.)
        if not emitted:
            bridged = False
            if p1 != 40:
                idx_rel = p1 * 42 + 40
                if lp_table[idx_rel] > 0:
                    _emit((p1, 40, idx_rel, extra_p1, extra_c), clause_id, ekind, pkind)
                    bridged = True
            if p2 != 40:
                idx_atk = 40 * 42 + p2
                if lp_table[idx_atk] > 0:
                    _emit((40, p2, idx_atk, extra_p2, 0), clause_id, None, None)
                    bridged = True
                elif p2 not in VOWEL_SET and p2 != 41:
                    # Voiceless stop/affricate with silent pre-closure (played on next step p2->next)
                    bridged = True

            if not bridged:
                _emit((p1, p2, -1, 0, 0), clause_id, ekind, pkind)

        if ekind is not None:
            clause_id += 1
        elif (i + 1) in cbreaks and p1 == 40 and p2 != 40:
            # Handle rare case where pause node itself is followed by punctuation
            clause_kinds[clause_id] = cbreaks[i + 1]
            clause_id += 1

        i += 1

    if return_meta:
        return chain, chain_meta, clause_kinds
    return chain

# --------------------------------------------------------------------------
# Pitch Detection & TD-PSOLA Vowel Stretching
# --------------------------------------------------------------------------
def find_pitch_period(audio, sample_rate=11025, is_female=False):
    """Normalized autocorrelation pitch estimator."""
    if len(audio) < 100:
        return 45 if is_female else 74

    if is_female:
        min_lag = int(sample_rate / 380) # ~29
        max_lag = int(sample_rate / 150) # ~73
    else:
        min_lag = int(sample_rate / 220) # ~50
        max_lag = int(sample_rate / 85)  # ~130

    min_lag = max(10, min_lag)
    max_lag = min(len(audio) // 2, max_lag)
    if min_lag >= max_lag:
        return 45 if is_female else 74

    x = audio - np.mean(audio)
    corr = np.correlate(x, x, mode='full')
    corr = corr[len(x)-1:]

    valid_corr = corr[min_lag:max_lag]
    best_lag = min_lag + np.argmax(valid_corr)
    return int(best_lag)

def psola_extend_vowel_samples(pcm_float, p1, p2, extra_samples, is_female=False, sample_rate=11025):
    """
    Extends steady-state vowel by extra_samples using TD-PSOLA with Hann grains.
    """
    sr_scale = sample_rate / 11025.0
    if extra_samples <= int(10 * sr_scale) or len(pcm_float) < int(120 * sr_scale):
        return pcm_float

    n = len(pcm_float)

    if p1 in VOWEL_SET and p2 not in VOWEL_SET:
        start_idx = 0
        end_idx = int(n * 0.55)
    elif p1 not in VOWEL_SET and p2 in VOWEL_SET:
        start_idx = int(n * 0.45)
        end_idx = n
    elif p1 in (40, 41) and p2 in VOWEL_SET:
        start_idx = int(n * 0.35)
        end_idx = n
    elif p1 in VOWEL_SET and p2 in (40, 41):
        start_idx = int(n * 0.1)
        end_idx = int(n * 0.65)
    elif p1 in VOWEL_SET and p2 in VOWEL_SET:
        start_idx = int(n * 0.25)
        end_idx = int(n * 0.75)
    else:
        return pcm_float

    region = pcm_float[start_idx:end_idx]
    if len(region) < int(80 * sr_scale):
        return pcm_float

    T = find_pitch_period(region, sample_rate=sample_rate, is_female=is_female)
    periods_to_add = max(1, int(round(extra_samples / T)))

    grain_len = 2 * T
    mid = len(region) // 2
    best_anchor = max(0, min(mid, len(region) - grain_len - 1))

    for i in range(max(0, mid - T), min(len(region) - grain_len - 1, mid + T)):
        if region[i] <= 0 and region[i+1] > 0:
            best_anchor = i
            break

    raw_grain = region[best_anchor : best_anchor + grain_len]
    if len(raw_grain) < grain_len:
        return pcm_float

    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(grain_len) / grain_len))
    grain = raw_grain * w

    synth_len = (periods_to_add + 1) * T
    synth_buf = np.zeros(synth_len + grain_len, dtype=np.float32)

    for k in range(periods_to_add + 1):
        pos = k * T
        synth_buf[pos : pos + grain_len] += grain

    added_audio = synth_buf[T : T + periods_to_add * T]

    splice_pt = start_idx + best_anchor + T
    head = pcm_float[:splice_pt]
    tail = pcm_float[splice_pt:]

    return np.concatenate([head, added_audio, tail])


def psola_extend_consonant_samples(pcm_float, p1, p2, extra_samples, is_female=False, sample_rate=11025):
    """
    Prolongs a repeated consonant (p1) by extra_samples using class-appropriate DSP:
      - Fricatives & affricates (с, ш, з, ж, ф, х, в, ц, ч): jittered Hann OLA noise
        (zero metallic comb-filter buzz!)
      - Nasals & approximants (м, н, н', л, л', й): pitch-synchronous TD-PSOLA
      - Trills (р, р'): ~28 Hz rolled flap OLA
      - Pure stops (п, б, т, т', д, д', к, г): realistic held closure before burst
    """
    sr_scale = sample_rate / 11025.0
    if p1 not in CONSONANT_SET or extra_samples <= int(10 * sr_scale) or len(pcm_float) < int(100 * sr_scale):
        return pcm_float

    n = len(pcm_float)

    # 1. Pure stops: lengthen pre-burst closure tension rather than machine-gunning the burst
    if p1 in STOP_IDS:
        hold_len = min(int(extra_samples * 0.65), int(sample_rate * 0.42))
        if hold_len < 16:
            return pcm_float
        closure = np.zeros(hold_len, dtype=np.float32)
        if p1 in VOICED_STOP_IDS and n > int(sample_rate * 0.02):
            # Subtle low-level voiced pre-bar murmur for б/д/г
            murmur = pcm_float[:min(n // 4, int(sample_rate * 0.018))]
            m_rms = float(np.sqrt(np.mean(murmur * murmur))) if len(murmur) else 0.0
            if m_rms > 0.005:
                f0 = 240.0 if is_female else 125.0
                t_arr = np.arange(hold_len, dtype=np.float32) / float(sample_rate)
                env = np.hanning(hold_len).astype(np.float32)
                closure = (np.sin(2.0 * np.pi * f0 * t_arr) * min(0.05, m_rms * 0.45) * env).astype(np.float32)
        return np.concatenate([closure, pcm_float])

    # Determine consonant core region inside (C -> V) vs (C -> 40/41)
    if p2 in VOWEL_SET:
        start_idx = int(n * 0.04)
        end_idx = int(n * (0.44 if p1 in FRICATIVE_IDS else 0.38))
    else:
        start_idx = int(n * 0.12)
        end_idx = int(n * 0.86)

    region = pcm_float[start_idx:end_idx]
    if len(region) < int(80 * sr_scale):
        return pcm_float

    # 2. Nasals & approximants: pitch-synchronous TD-PSOLA (smooth continuous hum)
    if p1 in NASAL_GLIDE_IDS:
        T = find_pitch_period(region, sample_rate=sample_rate, is_female=is_female)
        grain_len = 2 * T
        if len(region) < grain_len + 4:
            return pcm_float
        periods_to_add = max(1, int(round(extra_samples / T)))
        mid = len(region) // 2
        best_anchor = max(0, min(mid, len(region) - grain_len - 1))
        for i in range(max(0, mid - T), min(len(region) - grain_len - 1, mid + T)):
            if region[i] <= 0 and region[i + 1] > 0:
                best_anchor = i
                break
        raw_grain = region[best_anchor:best_anchor + grain_len]
        w = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(grain_len, dtype=np.float32) / grain_len))
        grain = raw_grain * w
        synth_buf = np.zeros((periods_to_add + 1) * T + grain_len, dtype=np.float32)
        for k in range(periods_to_add + 1):
            pos = k * T
            synth_buf[pos:pos + grain_len] += grain
        added = synth_buf[T:T + periods_to_add * T]
        splice_pt = start_idx + best_anchor + T
        return np.concatenate([pcm_float[:splice_pt], added, pcm_float[splice_pt:]])

    # 3. Trills (р / р'): ~28 Hz rolled tongue-flap OLA
    if p1 in TRILL_IDS:
        flap_len = min(len(region) - 2, max(int(sample_rate * 0.028), int(sample_rate * 0.038)))
        if flap_len < 32:
            return pcm_float
        hop = max(16, int(flap_len * 0.78))
        n_flaps = max(1, int(round(extra_samples / hop)))
        center = max(0, (len(region) - flap_len) // 2)
        w = np.hanning(flap_len).astype(np.float32)
        grain = region[center:center + flap_len] * w
        out_len = (n_flaps + 1) * hop + flap_len
        buf = np.zeros(out_len, dtype=np.float32)
        norm = np.zeros(out_len, dtype=np.float32)
        for k in range(n_flaps + 1):
            pos = k * hop
            buf[pos:pos + flap_len] += grain
            norm[pos:pos + flap_len] += w
        norm = np.maximum(norm, 1e-4)
        added = (buf / norm)[hop // 2:hop // 2 + n_flaps * hop]
        splice_pt = start_idx + center + flap_len // 2
        return np.concatenate([pcm_float[:splice_pt], added, pcm_float[splice_pt:]])

    # 4. Fricatives (с, ш, з, ж, ф, х, в) & Affricates (ц, ч): jittered Hann OLA noise
    #    For affricates, target the frication tail in the right 65% of region!
    if p1 in AFFRICATE_IDS and len(region) > int(sample_rate * 0.025):
        sub_off = int(len(region) * 0.35)
        fric_reg = region[sub_off:]
        reg_base = start_idx + sub_off
    else:
        fric_reg = region
        reg_base = start_idx

    grain_len = min(len(fric_reg) - 2, max(int(sample_rate * 0.018), int(sample_rate * 0.026)))
    if grain_len < 24:
        return pcm_float
    hop = max(12, grain_len // 2)
    n_grains = max(2, int(round(extra_samples / hop)) + 2)
    w = np.hanning(grain_len).astype(np.float32)
    max_start = max(0, len(fric_reg) - grain_len)
    rng = np.random.default_rng(seed=p1 * 1009 + len(pcm_float))

    out_len = n_grains * hop + grain_len
    buf = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    unvoiced_fric = p1 in {11, 13, 31, 34, 35, 36, 37, 38}
    for k in range(n_grains):
        pos = k * hop
        src_s = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        g = fric_reg[src_s:src_s + grain_len]
        if unvoiced_fric and (k % 2 == 1):
            g = -g  # Randomize phase polarity on unvoiced frication to eliminate any periodic buzz
        buf[pos:pos + grain_len] += g * w
        norm[pos:pos + grain_len] += w
    norm = np.maximum(norm, 1e-4)
    added = (buf / norm)[hop:hop + extra_samples]
    splice_pt = reg_base + len(fric_reg) // 2
    return np.concatenate([pcm_float[:splice_pt], added, pcm_float[splice_pt:]])

# --------------------------------------------------------------------------
# Studio Audio DSP Enhancements
# --------------------------------------------------------------------------
def apply_noise_gate(audio, threshold_db=-42.0, ratio=3.0, attack_ms=4.0, release_ms=35.0, sample_rate=44100):
    """
    Downward expander / noise gate to eliminate 8-bit pause background noise.
    """
    threshold_linear = 10.0 ** (threshold_db / 20.0)
    attack_coef = np.exp(-1.0 / (attack_ms * 0.001 * sample_rate))
    release_coef = np.exp(-1.0 / (release_ms * 0.001 * sample_rate))

    env = 0.0
    gains = np.ones(len(audio), dtype=np.float32)
    abs_audio = np.abs(audio)

    for i in range(len(audio)):
        val = abs_audio[i]
        if val > env:
            env = attack_coef * env + (1.0 - attack_coef) * val
        else:
            env = release_coef * env + (1.0 - release_coef) * val

        if env < threshold_linear:
            if env > 1e-6:
                diff_db = 20.0 * np.log10(env / threshold_linear)
                gain_db = diff_db * (ratio - 1.0)
                gains[i] = 10.0 ** (gain_db / 20.0)
            else:
                gains[i] = 0.0
        else:
            gains[i] = 1.0

    b_smooth, a_smooth = signal.butter(1, 100.0 / (sample_rate / 2.0))
    gains = signal.filtfilt(b_smooth, a_smooth, gains)
    return audio * gains

def apply_vocal_eq(audio, sample_rate=44100, is_female=False):
    """
    Studio Parametric Vocal EQ:
    - 40 Hz 2nd-order High-Pass (sub-bass cleanup)
    - 150 Hz Warmth Bell (+1.8 dB for male, +1.2 dB for female)
    - 850 Hz Boxiness Dip (-1.2 dB)
    - 3.3 kHz Presence Bell (+2.0 dB)
    """
    nyq = sample_rate / 2.0

    b_hp, a_hp = signal.butter(2, 40.0 / nyq, btype='highpass')
    audio = signal.filtfilt(b_hp, a_hp, audio)

    # 150 Hz Warmth
    center = 150.0 if not is_female else 220.0
    gain_db = 1.8 if not is_female else 1.2
    Q = 1.0
    w0 = 2 * np.pi * center / sample_rate
    alpha = np.sin(w0) / (2 * Q)
    A = 10.0 ** (gain_db / 40.0)
    b_warm = [1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A]
    a_warm = [1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A]
    b_warm = [x / a_warm[0] for x in b_warm]
    a_warm = [x / a_warm[0] for x in a_warm]
    audio = signal.lfilter(b_warm, a_warm, audio)

    # 850 Hz Boxiness dip
    w0 = 2 * np.pi * 850.0 / sample_rate
    alpha = np.sin(w0) / (2 * 1.4)
    A = 10.0 ** (-1.2 / 40.0)
    b_box = [1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A]
    a_box = [1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A]
    b_box = [x / a_box[0] for x in b_box]
    a_box = [x / a_box[0] for x in a_box]
    audio = signal.lfilter(b_box, a_box, audio)

    # 3.3 kHz Presence
    w0 = 2 * np.pi * 3300.0 / sample_rate
    alpha = np.sin(w0) / (2 * 1.2)
    A = 10.0 ** (2.0 / 40.0)
    b_pres = [1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A]
    a_pres = [1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A]
    b_pres = [x / a_pres[0] for x in b_pres]
    a_pres = [x / a_pres[0] for x in a_pres]
    audio = signal.lfilter(b_pres, a_pres, audio)

    return audio

def apply_bandwidth_extension(audio, sample_rate=44100, air_level_db=-20.0):
    """
    Synthesizes natural upper harmonic 'air' (5.2 kHz - 10.5 kHz) from speech mid-highs
    using envelope-normalized harmonic excitation and psychoacoustic spectral tilt.
    """
    nyq = sample_rate / 2.0

    b_mid, a_mid = signal.butter(4, [2500.0 / nyq, 4800.0 / nyq], btype='bandpass')
    mid = signal.filtfilt(b_mid, a_mid, audio)

    env = np.abs(signal.hilbert(audio))
    b_env, a_env = signal.butter(2, 60.0 / nyq)
    env_smooth = signal.filtfilt(b_env, a_env, env)
    env_smooth = np.clip(env_smooth, 0, None)
    max_env = np.max(env_smooth)
    if max_env < 1e-4:
        return audio

    norm_env = env_smooth / max_env
    mid_norm = mid / (env_smooth + 0.01)
    harmonics = np.abs(mid_norm) - np.mean(np.abs(mid_norm))

    b_air, a_air = signal.butter(4, [5200.0 / nyq, 10500.0 / nyq], btype='bandpass')
    air = signal.filtfilt(b_air, a_air, harmonics)
    air = air * (norm_env ** 1.2)

    b_tilt, a_tilt = signal.butter(1, 7500.0 / nyq, btype='lowpass')
    air = signal.filtfilt(b_tilt, a_tilt, air)

    gain = 10.0 ** (air_level_db / 20.0)
    return audio + air * gain

# --------------------------------------------------------------------------
# Authentic Original Rozm.exe Synthesizer (VA 0x466e7c port)
# --------------------------------------------------------------------------
_SNF2_STOP_REPLACE_TARGETS = {12, 13, 24, 29, 32, 36, 37}  # т', ц', к, п, т, ц, ч


def _apply_snf1_blocks(chunk, speed, step, p1, fade_half=8):
    """Faithful port of Rozm.exe 0x46705f..0x4673c1."""
    hdr_len = chunk[0]
    num_blocks = chunk[1]
    out = bytearray()

    for b in range(num_blocks):
        if 2 + b >= len(chunk):
            break
        blk_off = chunk[2 + b]
        if blk_off + 5 > len(chunk):
            break
        blk_type = chunk[blk_off]
        src_start = chunk[blk_off + 1] | (chunk[blk_off + 2] << 8)
        src_len = chunk[blk_off + 3] | (chunk[blk_off + 4] << 8)
        src = chunk[src_start:src_start + src_len]
        if len(src) == 0:
            continue
        read_pos = 0

        if blk_type == 1:
            # Silence block: shrink or extend by src_len // step
            delta = src_len // step
            out_len = (src_len - delta) if speed > 5 else (src_len + delta)
            out.extend(b'\x80' * max(0, out_len))
            continue

        if blk_type == 2:
            # Unvoiced/noise block: fixed chunks of 70 (35 for 'т')
            csize = (70 // 2) if p1 == 32 else 70
            nchunks = src_len // csize
            for k in range(1, nchunks + 1):
                seg = src[read_pos:read_pos + csize]
                if k % step != 0:
                    out.extend(seg)
                    read_pos += csize
                elif speed > 5:
                    read_pos += csize  # Skip chunk to speed up
                else:
                    out.extend(seg)
                    out.extend(seg)    # Duplicate chunk to slow down
                    read_pos += csize
            if read_pos < len(src):
                out.extend(src[read_pos:])
            continue

        if blk_type == 3:
            # Voiced/periodic block: skip/duplicate exact pitch marks from header
            if blk_off + 6 > len(chunk):
                out.extend(src)
                continue
            num_periods = chunk[blk_off + 5]
            pers_end = min(len(chunk), blk_off + 6 + num_periods)
            periods = chunk[blk_off + 6:pers_end]

            # Original copies initial fade_half (8) bytes on the very first block (0x46727f)
            if b == 0 and len(src) >= fade_half:
                out.extend(src[:fade_half])
                read_pos = fade_half

            for k, per in enumerate(periods, start=1):
                if read_pos + per > len(src):
                    break
                seg = src[read_pos:read_pos + per]
                if k % step != 0:
                    out.extend(seg)
                    read_pos += per
                elif speed > 5:
                    read_pos += per    # Skip pitch period
                else:
                    out.extend(seg)
                    out.extend(seg)    # Duplicate pitch period
                    read_pos += per

            if read_pos < len(src):
                out.extend(src[read_pos:])
            continue

        # Fallback for any unknown block type
        out.extend(src)

    return out


def _load_voice_meta(voice_dir):
    meta_path = os.path.join(voice_dir, 'voice_meta.json')
    if os.path.isfile(meta_path):
        try:
            import json
            with open(meta_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _detect_bank_storage(voice_dir):
    """Returns (is_hq, bank_sr, bank_format) for classic (ip2f/lp2f/Sd2f) or exclusive HQ (*_hq) banks."""
    meta = _load_voice_meta(voice_dir)
    bank_fmt = str(meta.get('bank_format', '')).lower()
    has_hq = all(os.path.isfile(os.path.join(voice_dir, fn)) for fn in ('ip2f_hq', 'lp2f_hq', 'Sd2f_hq'))
    if has_hq and (bank_fmt == 'hq' or not os.path.isfile(os.path.join(voice_dir, 'Sd2f'))):
        return True, int(meta.get('sample_rate', 44100)), 'hq'
    return False, 11025, bank_fmt


def synthesize_original_rozm(phonemes, voice_dir, speed=5, use_fallback=False):
    """
    Authentic port of Rozm.exe's original wave synthesizer (VA 0x466e7c):
      - Unsigned 8-bit 11025 Hz mono PCM, zero DSP/EQ/BWE/noise-gate/prosody
      - Original snf2 rule: vowel before {т', ц', к, п, т, ц, ч} -> pause (40)
      - Original snf1 header block processor for speed 1..9 (5 = native speed)
      - Original snf2/snf3 headerless direct slice copy (no speed modulation)
      - Original 17-sample linear crossfade (fade_half=8, w[k] = k / 16.0)
    """
    speed = max(1, min(9, int(speed)))
    meta = _load_voice_meta(voice_dir)
    is_hq, bank_sr, bank_fmt = _detect_bank_storage(voice_dir)
    base_low = os.path.basename(os.path.normpath(voice_dir)).lower()
    is_snf1 = (bank_fmt == 'snf1') or ((not meta) and ('snf1' in base_low))
    is_snf2 = (bank_fmt == 'snf2') or ((not meta) and ('snf2' in base_low))

    ip_fn, lp_fn, sd_fn = ('ip2f_hq', 'lp2f_hq', 'Sd2f_hq') if is_hq else ('ip2f', 'lp2f', 'Sd2f')
    with open(os.path.join(voice_dir, ip_fn), 'rb') as f_ip, \
         open(os.path.join(voice_dir, lp_fn), 'rb') as f_lp, \
         open(os.path.join(voice_dir, sd_fn), 'rb') as f_sd:
        ip = struct.unpack('<1764i', f_ip.read())
        lp = struct.unpack('<1764i', f_lp.read())
        sd = f_sd.read()

    if len(phonemes) > 0 and isinstance(phonemes[0], tuple):
        nodes = [p for p, _ in phonemes]
    else:
        nodes = list(phonemes)

    fade_half = 8
    xfade_len = 2 * fade_half + 1  # 17 samples (~1.54 ms)
    weights = [k / 16.0 for k in range(xfade_len)]  # 0x4643f0: k / 8.0 / 2.0

    out_buf = bytearray()
    trace = []

    if use_fallback:
        pairs = [(a, b, idx) for a, b, idx in (it[:3] for it in build_diphone_chain(nodes, lp))]
    else:
        # Authentic Rozm.exe 0x466c63..0x466d60 pass: insert pause 40 between every C1 -> C2
        # (none of snf1/snf2/snf3 store direct C->C diphones)
        expanded = []
        consonant_set = set(range(40)) - VOWEL_SET
        for i, p in enumerate(nodes):
            expanded.append(p)
            if i + 1 < len(nodes) and p in consonant_set and nodes[i + 1] in consonant_set:
                expanded.append(40)
        pairs = []
        for i in range(len(expanded) - 1):
            p1 = expanded[i]
            p2 = expanded[i + 1]
            # Original snf2 closure rule (VA 0x466f0c..0x466f47)
            if is_snf2 and p1 in VOWEL_SET and p2 in _SNF2_STOP_REPLACE_TARGETS:
                p2 = 40
            idx = p1 * 42 + p2
            pairs.append((p1, p2, idx))

    for p1, p2, idx in pairs:
        if idx < 0 or idx >= 1764 or ip[idx] == -1 or lp[idx] <= 0:
            trace.append((p1, p2, idx, False, 0))
            continue

        off = ip[idx]
        l = lp[idx]
        chunk = sd[off:off + l]

        if is_hq:
            # On-the-fly 11025 Hz 8-bit conversion when previewing an HQ bank in Original mode
            arr_f = np.frombuffer(chunk, dtype='<i2').astype(np.float32) / 32768.0
            if bank_sr != 11025 and len(arr_f) > 8:
                g = int(np.gcd(bank_sr, 11025))
                arr_f = signal.resample_poly(arr_f, 11025 // g, bank_sr // g).astype(np.float32)
            nxt = bytearray(np.clip(np.round(arr_f * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes())
        elif is_snf1:
            if speed < 5:
                step = speed
            elif p2 < 6 or p1 < 6:
                step = 11 - speed
            else:
                step = 12 - speed
            step = max(1, step)
            if speed == 5:
                hdr_len = chunk[0]
                nxt = bytearray(chunk[hdr_len:])
            else:
                nxt = _apply_snf1_blocks(chunk, speed, step, p1, fade_half=fade_half)
        else:
            # snf2 and snf3 have no headers and no speed processing in Rozm.exe
            nxt = bytearray(chunk)

        if len(nxt) == 0:
            trace.append((p1, p2, idx, False, 0))
            continue

        if len(out_buf) == 0:
            out_buf.extend(nxt)
        else:
            ov = min(xfade_len, len(out_buf), len(nxt))
            start_pos = len(out_buf) - ov
            for k in range(ov):
                w = weights[k] if ov == xfade_len else (k / max(1, ov - 1))
                prev_s = out_buf[start_pos + k] - 128
                nxt_s = nxt[k] - 128
                # Exact Delphi rounding blend (0x46742b..0x467493), clamped cleanly
                val = int(round((1.0 - w) * prev_s + 128.0)) + int(round(w * nxt_s))
                out_buf[start_pos + k] = 0 if val < 0 else (255 if val > 255 else val)
            if ov < len(nxt):
                out_buf.extend(nxt[ov:])

        trace.append((p1, p2, idx, True, len(nxt)))

    return out_buf, trace


# --------------------------------------------------------------------------
# Main Synthesizer
# --------------------------------------------------------------------------
def _detect_voice_flags(voice_dir, is_female_override=None):
    """
    Determines (is_female, is_snf1) for a voicebank folder.
    Checks voice_meta.json first (written by build_voicebank.py with measured median_f0_hz
    and bank_format), so custom banks get accurate male/female TD-PSOLA pitch bounds and
    snf1/headerless/HQ handling regardless of folder name.
    """
    meta = _load_voice_meta(voice_dir)

    if is_female_override is not None:
        is_female = bool(is_female_override)
    elif isinstance(meta.get('is_female'), bool):
        is_female = meta['is_female']
    elif isinstance(meta.get('median_f0_hz'), (int, float)) and meta['median_f0_hz'] > 0:
        is_female = (meta['median_f0_hz'] >= 205.0)
    else:
        is_female = ('snf3' in os.path.basename(os.path.normpath(voice_dir)).lower() or 'snf3' in voice_dir.lower())

    bank_fmt = str(meta.get('bank_format', '')).lower()
    is_snf1 = (bank_fmt == 'snf1') or ((not meta) and ('snf1' in os.path.basename(os.path.normpath(voice_dir)).lower()))
    return is_female, is_snf1


def synthesize_phonemes(phonemes, voice_dir,
                        sample_rate=44100,
                        ms_per_extra_vowel=120.0,
                        ms_per_extra_consonant=85.0,
                        enable_stretch=True,
                        stressed_stretch=1.25,
                        hq_audio=True,
                        enable_bwe=True,
                        enable_eq=True,
                        enable_noise_gate=True,
                        clause_breaks=None,
                        prosody_style='off',
                        is_female=None,
                        resampler=None,
                        resampler_flags=''):
    """
    Synthesizes speech from a sequence of phonemes or (phoneme_id, repeat_count) tuples.
    Supports both classic 11025 Hz 8-bit banks (snf1/snf2/snf3) and exclusive native
    44.1 kHz 16-bit Studio HQ banks (ip2f_hq/lp2f_hq/Sd2f_hq).
    """
    is_female, is_snf1 = _detect_voice_flags(voice_dir, is_female_override=is_female)
    is_hq_bank, bank_sr, _bank_fmt = _detect_bank_storage(voice_dir)
    sr_scale = bank_sr / 11025.0
    ms_to_samp = bank_sr * 0.001

    ip_fn, lp_fn, sd_fn = ('ip2f_hq', 'lp2f_hq', 'Sd2f_hq') if is_hq_bank else ('ip2f', 'lp2f', 'Sd2f')
    with open(os.path.join(voice_dir, ip_fn), 'rb') as f_ip, \
         open(os.path.join(voice_dir, lp_fn), 'rb') as f_lp, \
         open(os.path.join(voice_dir, sd_fn), 'rb') as f_sd:
        ip = struct.unpack('<1764i', f_ip.read())
        lp = struct.unpack('<1764i', f_lp.read())
        sd = f_sd.read()

    preset = PROSODY_PRESETS.get(prosody_style, PROSODY_PRESETS['off'])
    use_prosody = (hq_audio and prosody_style != 'off' and clause_breaks is not None)
    pause_scale = preset['pause_scale'] if use_prosody else 0.0
    lengthen_scale = preset['lengthen_scale'] if use_prosody else 0.0

    chain, chain_meta, clause_kinds = build_diphone_chain(
        phonemes, lp, clause_breaks=clause_breaks, return_meta=True
    )

    # Locate the last vowel diphone in each clause so emotional endings ())) / ((( / ~ / ...)
    # lengthen the final vowel even when the last word ends in a consonant ('привет~', 'эхх(((').
    last_vowel_k_by_clause = {}
    for k_i, (it, mt) in enumerate(zip(chain, chain_meta)):
        if it[0] in VOWEL_SET or it[1] in VOWEL_SET:
            last_vowel_k_by_clause[mt[0]] = k_i

    slices = []
    trace = []
    for k_idx, (item, meta) in enumerate(zip(chain, chain_meta)):
        if len(item) >= 5:
            p1, p2, idx, extra_v, extra_c = item[:5]
        elif len(item) == 4:
            p1, p2, idx, extra_v = item
            extra_c = 0
        else:
            p1, p2, idx = item[:3]
            extra_v = 0
            extra_c = 0
        cid, ekind, pkind = meta

        if idx != -1 and ip[idx] != -1 and lp[idx] > 0:
            off = ip[idx]
            l = lp[idx]
            chunk = sd[off:off+l]

            if is_hq_bank:
                pcm_float = np.frombuffer(chunk[:len(chunk) - (len(chunk) % 2)], dtype='<i2').astype(np.float32) / 32768.0
            else:
                hdr_len = chunk[0] if is_snf1 else 0
                raw_pcm = np.frombuffer(chunk[hdr_len:], dtype=np.uint8)
                pcm_float = (raw_pcm.astype(np.float32) - 128.0) / 128.0

            # 1. Prolonged repeated consonant stretching ('сссссс', 'шшшшш', 'ррррр', 'ммммм')
            if enable_stretch and extra_c > 0 and ms_per_extra_consonant > 0.0:
                # Subtle natural geminate (0.65x) for normal double letters ('шоссе', 'кораллы');
                # full expressive stretch for 3+ repeated letters ('ссссс', 'ррррр')
                c_mult = 0.65 if extra_c == 1 else float(extra_c)
                c_extra_samples = int(round(c_mult * ms_per_extra_consonant * ms_to_samp))
                if c_extra_samples > int(10 * sr_scale):
                    pcm_float = psola_extend_consonant_samples(
                        pcm_float, p1, p2, c_extra_samples, is_female=is_female, sample_rate=bank_sr
                    )

            # 2. Prolonged repeated vowel stretching ('ааааа', 'привеееет') + stressed/final lengthening
            extra_samples = 0
            if enable_stretch and extra_v > 0 and ms_per_extra_vowel > 0.0:
                extra_samples = int(extra_v * (ms_per_extra_vowel * ms_to_samp))
            elif (p1 in STRESSED_VOWEL_IDS) or (p2 in STRESSED_VOWEL_IDS):
                if stressed_stretch > 1.01:
                    extra_samples = int(len(pcm_float) * 0.4 * (stressed_stretch - 1.0))

            # Pre-boundary final vowel lengthening for natural phrasing & emotional endings ())) / ((( / ~)
            if lengthen_scale > 0.0:
                if ekind is not None and p1 in VOWEL_SET and p2 in (40, 41):
                    extra_samples += int(round(FINAL_LENGTHEN_MS.get(ekind, 0.0) * lengthen_scale * ms_to_samp))
                elif (
                    last_vowel_k_by_clause.get(cid) == k_idx
                    and clause_kinds.get(cid) in EMOTIONAL_LENGTHEN_KINDS
                    and (p1 in VOWEL_SET or p2 in VOWEL_SET)
                ):
                    ckind = clause_kinds[cid]
                    emo_mult = 0.45 if (enable_stretch and extra_v > 0) else 1.0
                    extra_samples += int(round(FINAL_LENGTHEN_MS.get(ckind, 0.0) * emo_mult * lengthen_scale * ms_to_samp))

            if extra_samples > int(10 * sr_scale):
                pcm_float = psola_extend_vowel_samples(
                    pcm_float, p1, p2, extra_samples, is_female=is_female, sample_rate=bank_sr
                )

            # Punctuation-aware pause padding (internal boundaries only)
            is_last_item = (k_idx == len(chain) - 1)
            pad_after = 0
            if pause_scale > 0.0 and pkind is not None and not is_last_item:
                target_ms = PAUSE_TARGET_MS.get(pkind, 0.0) * pause_scale
                if p1 == 40 and p2 == 40:
                    existing_ms = len(pcm_float) / ms_to_samp
                    pad_ms = max(0.0, target_ms - existing_ms)
                else:
                    # Comma / dash pause inserted after p1 -> 40
                    pad_ms = target_ms
                pad_after = int(round(pad_ms * ms_to_samp))
            elif pause_scale > 0.0 and is_last_item and p1 == 40 and p2 == 40:
                # Keep trailing silence snappy rather than adding a long dead tail
                max_end_samples = int(round(110.0 * ms_to_samp))
                if len(pcm_float) > max_end_samples:
                    pcm_float = pcm_float[:max_end_samples]

            slices.append((p1, p2, pcm_float, cid, pad_after))
            trace.append((p1, p2, idx, True, len(pcm_float)))
        else:
            trace.append((p1, p2, idx, False, 0))

    if not slices:
        return (np.array([], dtype=np.float32) if hq_audio else bytearray()), trace

    # Phase-aligned equal-power Hann crossfade concatenation with exact SegmentSpan tracking
    first_p1, first_p2, first_pcm, first_cid, first_pad = slices[0]
    combined = list(first_pcm)
    spans = [SegmentSpan(start=0, end=len(first_pcm), p1=first_p1, p2=first_p2, clause_id=first_cid)]
    if first_pad > 0:
        combined.extend([0.0] * first_pad)

    T_default = int(round((45 if is_female else 74) * sr_scale))
    xfade_samples = int(round(36 * sr_scale))
    tail_fade_max = int(round(44 * sr_scale))

    for p1, p2, nxt, cid, pad_after in slices[1:]:
        if len(combined) > T_default and len(nxt) > T_default and p1 in VOWEL_SET:
            ref = np.array(combined[-T_default:])
            search = nxt[:min(len(nxt), 2 * T_default)]
            if len(search) >= len(ref):
                corr = np.correlate(search, ref, mode='valid')
                best_tau = int(np.argmax(corr))
                if best_tau > 0:
                    nxt = nxt[best_tau:]

        xfade = min(xfade_samples, len(combined), len(nxt))
        seg_start = max(0, len(combined) - xfade) if xfade > 2 else len(combined)
        if xfade > 2:
            t = np.linspace(0, np.pi / 2.0, xfade)
            w_out = np.cos(t)
            w_in = np.sin(t)
            for k in range(xfade):
                idx_prev = len(combined) - xfade + k
                combined[idx_prev] = combined[idx_prev] * w_out[k] + nxt[k] * w_in[k]
            combined.extend(nxt[xfade:])
        else:
            combined.extend(nxt)
        seg_end = len(combined)
        spans.append(SegmentSpan(start=seg_start, end=seg_end, p1=p1, p2=p2, clause_id=cid))

        if pad_after > 0:
            # Tiny fade into inserted clean silence prevents abrupt edge steps
            tail_fade = min(tail_fade_max, len(combined) // 4)
            if tail_fade > 2:
                ramp = np.cos(np.linspace(0, np.pi / 2.0, tail_fade))
                for k in range(tail_fade):
                    combined[len(combined) - tail_fade + k] *= float(ramp[k])
            combined.extend([0.0] * pad_after)

    audio = np.array(combined, dtype=np.float32)

    if not hq_audio:
        if bank_sr != 11025 and len(audio) > 8:
            g = int(np.gcd(bank_sr, 11025))
            audio = signal.resample_poly(audio, 11025 // g, bank_sr // g).astype(np.float32)
        audio_8bit = np.clip(audio * 128.0 + 128.0, 0, 255).astype(np.uint8)
        return bytearray(audio_8bit.tobytes()), trace

    # 1. 35 Hz High-pass
    b_hp, a_hp = signal.butter(2, 35.0 / (bank_sr / 2.0), btype='highpass')
    audio = signal.filtfilt(b_hp, a_hp, audio)

    # 2. 4900 Hz De-quantization (ONLY for 8-bit 11025 Hz banks — NEVER choke native 44.1 kHz HQ!)
    if not is_hq_bank:
        b_lp, a_lp = signal.butter(4, 4900.0 / (bank_sr / 2.0), btype='lowpass')
        audio = signal.filtfilt(b_lp, a_lp, audio)

    # 3. Polyphase sinc upsampling to target sample rate (skipped when native HQ already at target rate!)
    if sample_rate != bank_sr:
        gcd = np.gcd(sample_rate, bank_sr)
        up = sample_rate // gcd
        down = bank_sr // gcd
        audio = signal.resample_poly(audio, up, down)

    # 4. Live Intonation & Prosody (TD-PSOLA or External UTAU Resampler at full target rate)
    resampler_exe = None
    if hq_audio and resampler:
        from utau_resampler import resolve_resampler_path
        resampler_exe = resolve_resampler_path(str(resampler))
        if not resampler_exe:
            raise ValueError(f'UTAU resampler not found: {resampler}')

    base_f0_hz = None
    _vmeta = _load_voice_meta(voice_dir)
    if isinstance(_vmeta.get('median_f0_hz'), (int, float)) and _vmeta['median_f0_hz'] > 50.0:
        base_f0_hz = float(_vmeta['median_f0_hz'])

    if use_prosody:
        clauses_map = {
            cid: ClauseInfo(clause_id=cid, kind=kind, start=0, end=len(audio))
            for cid, kind in clause_kinds.items()
        }
        audio = apply_prosody(
            audio,
            sample_rate=sample_rate,
            spans=spans,
            clauses=clauses_map,
            is_female=is_female,
            style=prosody_style,
            span_sample_rate=bank_sr,
            resampler_exe=resampler_exe,
            resampler_flags=resampler_flags or '',
            base_f0_hz=base_f0_hz,
        )
    elif resampler_exe:
        from utau_resampler import render_with_utau_resampler
        audio, _ = render_with_utau_resampler(
            audio,
            sample_rate=sample_rate,
            st_curve=None,
            resampler_exe=resampler_exe,
            flags=resampler_flags or '',
            is_female=is_female,
            base_f0_hz=base_f0_hz,
        )

    # 5. Spectral Bandwidth Extension (ONLY for 11 kHz banks; native 44.1 kHz HQ already has full air!)
    if enable_bwe and (not is_hq_bank) and sample_rate >= 22050:
        audio = apply_bandwidth_extension(audio, sample_rate=sample_rate, air_level_db=-20.0)

    # 6. Vocal Mastering EQ (Warmth & Intelligibility)
    if enable_eq and sample_rate >= 22050:
        audio = apply_vocal_eq(audio, sample_rate=sample_rate, is_female=is_female)

    # 7. Downward Expander / Noise Gate
    if enable_noise_gate and sample_rate >= 22050:
        audio = apply_noise_gate(audio, threshold_db=-40.0, ratio=2.8, sample_rate=sample_rate)

    # 8. Normalize peak to -1.0 dBFS
    peak = np.max(np.abs(audio))
    if peak > 1e-4:
        audio = audio * (0.891 / peak)

    # 9. Boundary micro-fades (5 ms fade-in, 15 ms fade-out to prevent DC clicks)
    fade_in_len = min(int(sample_rate * 0.005), len(audio) // 4)
    if fade_in_len > 2:
        audio[:fade_in_len] *= np.sin(np.linspace(0, np.pi / 2.0, fade_in_len))

    fade_out_len = min(int(sample_rate * 0.015), len(audio) // 4)
    if fade_out_len > 2:
        audio[-fade_out_len:] *= np.cos(np.linspace(0, np.pi / 2.0, fade_out_len))

    # 10. Clean trailing silence padding (50 ms) to prevent playback devices/Discord from truncating the end
    pad_samples = int(sample_rate * 0.05)
    audio = np.pad(audio, (0, pad_samples), mode='constant')

    return audio, trace

def format_phonemes(phonemes):
    if len(phonemes) > 0 and isinstance(phonemes[0], tuple):
        syms = [f"{PHONEMES[p][2]}x{r}" if r > 1 else PHONEMES[p][2] for p, r in phonemes]
    else:
        syms = [PHONEMES[p][2] for p in phonemes]
    return " ".join(syms)

def main():
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Rozmovlyalka Russian/Ukrainian Phoneme Synthesizer (original / classic / studio)")
    parser.add_argument('text', nargs='?', default="до\\брый де\\нь, точи\\лка!", help="Text to speak (supports repeated vowels like 'аааааааааа' or 'привеееет')")
    parser.add_argument('--voice', default='snf1', choices=['snf1', 'snf2', 'snf3'], help="Voice: snf1 (Анатоль), snf2 (Стьопа), snf3 (Руся)")
    parser.add_argument('--voice-dir', default=None, help="Explicit path to a custom voicebank folder (overrides --voice/--base-dir)")
    parser.add_argument('--output', '-o', default='output.wav', help="Output WAV file path")
    parser.add_argument('--mode', choices=['original', 'classic', 'studio'], default='original',
                        help="Synthesis engine mode: original (authentic Rozm.exe 0x466e7c), classic (8-bit modern pipeline), studio (44.1 kHz DSP + live prosody)")
    parser.add_argument('--prosody', choices=['off', 'natural', 'expressive'], default='natural',
                        help="Live intonation contour style in studio mode (default: natural)")
    parser.add_argument('--resampler', default=None,
                        help="Optional external UTAU resampler .exe path or name (e.g. moresampler, straycat-rs, doppeltler64) for studio mode")
    parser.add_argument('--resampler-flags', default='',
                        help="Optional UTAU resampler flags (e.g. 'g-5 bre20', 'Mt', 'Mo')")
    parser.add_argument('--speed', type=int, default=5, choices=range(1, 10),
                        help="Original Rozm.exe speed 1..9 (5=normal; affects snf1 in --mode original)")
    parser.add_argument('--original-fallback', action='store_true',
                        help="Enable diphone fallback bridging inside --mode original")
    parser.add_argument('--rate', '-r', type=int, default=44100, choices=[11025, 22050, 44100], help="Audio sample rate for studio mode (default: 44100 Hz)")
    parser.add_argument('--vowel-ms', type=float, default=120.0, help="Milliseconds to prolong per repeated vowel letter (default: 120 ms)")
    parser.add_argument('--consonant-ms', type=float, default=85.0, help="Milliseconds to prolong per repeated consonant letter (default: 85 ms)")
    parser.add_argument('--no-stretch', action='store_true', help="Disable stretching of repeated vowels and consonants ('аааа', 'сссс')")
    parser.add_argument('--no-bwe', action='store_true', help="Disable spectral bandwidth extension (high air)")
    parser.add_argument('--no-eq', action='store_true', help="Disable vocal mastering EQ")
    parser.add_argument('--no-gate', action='store_true', help="Disable noise gate")
    parser.add_argument('--no-stress', action='store_true', help="Disable automatic stress placement")
    parser.add_argument('--no-prosody', action='store_true', help="Shortcut for --prosody off")
    parser.add_argument('--legacy', action='store_true', help="Alias for --mode classic (8-bit 11025 Hz)")
    parser.add_argument('--base-dir', default=os.path.join(os.path.dirname(__file__), '..', 'original'), help="Data dir")
    args = parser.parse_args()

    mode = 'classic' if args.legacy else args.mode
    prosody_style = 'off' if (args.no_prosody or mode != 'studio') else args.prosody

    voice_dir = args.voice_dir if args.voice_dir else os.path.join(args.base_dir, args.voice)
    print(f"Text input: {args.text}")
    resamp_info = f", resampler={args.resampler}" + (f" [{args.resampler_flags}]" if args.resampler_flags else "") if (mode == 'studio' and args.resampler) else ""
    print(f"Mode:       {mode}" + (f" (prosody={prosody_style}{resamp_info})" if mode == 'studio' else f" (speed={args.speed})" if mode == 'original' else ""))
    norm_text = normalize_text_for_speech(args.text)
    if not args.no_stress:
        norm_text = apply_auto_stress(norm_text)
    if norm_text != args.text:
        print(f"Normalized: {norm_text}")
    tokens, meta = russian_to_phonemes(norm_text, return_repeats=True, normalize=False, auto_stress=False, return_meta=True)
    print(f"Phonemes:   {format_phonemes(tokens)}")
    if meta['clause_breaks']:
        print(f"Breaks:     {meta['clause_breaks']}")

    if mode == 'original':
        audio, trace = synthesize_original_rozm(
            tokens,
            voice_dir,
            speed=args.speed,
            use_fallback=args.original_fallback,
        )
        is_8bit = True
    else:
        is_8bit = (mode == 'classic')
        audio, trace = synthesize_phonemes(
            tokens,
            voice_dir,
            sample_rate=args.rate,
            ms_per_extra_vowel=args.vowel_ms,
            ms_per_extra_consonant=args.consonant_ms,
            enable_stretch=not args.no_stretch,
            hq_audio=not is_8bit,
            enable_bwe=not args.no_bwe,
            enable_eq=not args.no_eq,
            enable_noise_gate=not args.no_gate,
            clause_breaks=meta['clause_breaks'],
            prosody_style=prosody_style,
            resampler=args.resampler if mode == 'studio' else None,
            resampler_flags=args.resampler_flags if mode == 'studio' else '',
        )

    print(f"\nDiphone transitions:")
    for item in trace:
        p1, p2, idx, matched, byte_len = item[:5]
        s1 = PHONEMES[p1][2]
        s2 = PHONEMES[p2][2]
        status = f"OK ({byte_len:4d} samples)" if matched else "SKIPPED"
        print(f"  {s1:>3s} -> {s2:<3s} (idx {idx:4d}): {status}")

    # Save WAV
    if is_8bit:
        with wave.open(args.output, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(1)
            wav.setframerate(11025)
            wav.writeframes(audio)
        duration = len(audio) / 11025.0
        fmt_desc = "11025Hz 8-bit"
    else:
        audio_int16 = np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)
        with wave.open(args.output, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(args.rate)
            wav.writeframes(audio_int16.tobytes())
        duration = len(audio) / float(args.rate)
        fmt_desc = f"{args.rate}Hz 16-bit"

    print(f"\nSaved audio [{mode}]: {args.output} ({os.path.getsize(args.output):,} bytes, ~{duration:.2f}s, {fmt_desc})")

if __name__ == '__main__':
    main()
