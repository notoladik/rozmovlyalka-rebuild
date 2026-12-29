#!/usr/bin/env python3
"""
Comprehensive Phonetic Test Suite for Rozmovlyalka.
Runs a set of complex phonetic diagnostic texts (Russian & Ukrainian)
across all voices to verify diphone coverage, consonant clusters,
palatalization, vowels, and pauses without clipping or truncation.
"""

import os
import sys
import wave
import numpy as np

# Ensure tools directory is in path
sys.path.append(os.path.dirname(__file__))
from phoneme_synth import russian_to_phonemes, synthesize_phonemes, format_phonemes, PHONEMES

TEST_SENTENCES = [
    (
        "pangram_full",
        "Съе\шь же ещё э\тих мя\гких францу\зских бу\лок, да вы\пей ча\ю.",
        "Панграмма со всеми буквами, твердым знаком, шипящими и 'ы'"
    ),
    (
        "twister_vydra",
        "В не\драх ту\ндры вы\дры в ге\трах ты\рят в ве\дра я\дра ке\дров!",
        "Скороговорка на сложные кластеры согласных (вн, др, ндр, тр, вд, р'т)"
    ),
    (
        "twister_sasha",
        "Шла Са\ша по шоссе\ и соса\ла су\шку.",
        "Шипящие, свистящие и кластеры (ш, с, сс, шк)"
    ),
    (
        "twister_karl",
        "Карл у Кла\ры укра\л кора\ллы, а Кла\ра у Ка\рла укра\ла кларне\т.",
        "Тяжелые сонорные и взрывные кластеры (рл, кл, кр, лл, рн)"
    ),
    (
        "twister_korabli",
        "Корабли\ лави\ровали, лави\ровали, да не вы\лавировали.",
        "Ритмика, редукция безударных и многократные повторы"
    ),
    (
        "ukrainian_shevchenko",
        "Реве\ та сто\гне Дніпро\ широ\кий, серди\тий ві\тер завива\.",
        "Классический украинский стих (Дніпро, стогне, вітер)"
    ),
]

def run_suite(voice='snf1', out_dir=None):
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), '..', 'test_results', voice)
    os.makedirs(out_dir, exist_ok=True)

    base_dir = os.path.join(os.path.dirname(__file__), '..', 'original')
    voice_dir = os.path.join(base_dir, voice)

    print("=" * 70)
    print(f"  PHONETIC TEST SUITE: VOICE {voice}")
    print("=" * 70)

    total_tests = len(TEST_SENTENCES)
    passed = 0

    for idx, (name, text, desc) in enumerate(TEST_SENTENCES, 1):
        print(f"\n[{idx}/{total_tests}] {name.upper()}")
        print(f"  Описание: {desc}")
        print(f"  Текст:    {text}")

        phonemes = russian_to_phonemes(text)
        print(f"  Фонемы:   {format_phonemes(phonemes)}")

        audio, trace = synthesize_phonemes(phonemes, voice_dir)

        # Analysis of transitions
        matched = [t for t in trace if t[3]]
        skipped = [t for t in trace if not t[3]]
        duration = len(audio) / 11025.0

        out_path = os.path.join(out_dir, f"{name}.wav")
        if isinstance(audio, np.ndarray):
            audio_int16 = np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)
            with wave.open(out_path, 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(44100)
                wav.writeframes(audio_int16.tobytes())
            duration = len(audio) / 44100.0
            byte_size = len(audio_int16.tobytes())
        else:
            with wave.open(out_path, 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(1)
                wav.setframerate(11025)
                wav.writeframes(audio)
            duration = len(audio) / 11025.0
            byte_size = len(audio)

        print(f"  Статус:   Сыграно {len(matched)} дифонов, пропущено {len(skipped)}")
        print(f"  Аудио:    {out_path} ({byte_size:,} байт, ~{duration:.2f} сек)")

        if skipped:
            print("  ВНИМАНИЕ! Пропущенные переходы:")
            for p1, p2, diphone_idx, _, _ in skipped:
                s1 = PHONEMES[p1][2]
                s2 = PHONEMES[p2][2]
                print(f"    {s1} -> {s2} (idx {diphone_idx})")
        else:
            print("  ИДЕАЛЬНО: 100% переходов разрешено без обрывов!")
            passed += 1

    print("\n" + "=" * 70)
    print(f"  ИТОГ ТЕСТИРОВАНИЯ ({voice}): {passed}/{total_tests} тестов со 100% дифонным покрытием")
    print("=" * 70)

if __name__ == '__main__':
    voice_arg = sys.argv[1] if len(sys.argv) > 1 else 'snf1'
    run_suite(voice_arg)
