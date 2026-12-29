# AGENTS.md — Rozmovlyalka Project Handoff Guide

Quick orientation for AI coding assistants working in `d:\странные проекты\rozmovlyalka`.

## 1. Environment & Shell Rules (CRITICAL)
- **Python executable:** Always use `C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe`.
  - Default `python` in `PATH` points to `c:\devkitPro\msys2\usr\bin\python.exe` (missing `numpy`, `scipy`, `soundfile`, `capstone`).
- **Shell:** Windows PowerShell 5.1 — use `;` (NOT `&&`) to chain commands. For inline Python with quotes, prefer standalone scripts or `chr(39)`.
- **Read-only / Do-Not-Touch Paths:**
  - `D:\backup\Розмовлялька` (original backup — NEVER modify)
  - `d:\странные проекты\rozmovlyalka\original\` (clean reference copies of `Rozm.exe`, `snf1/2/3`, `skfs`, `EUtDic.txt`)
  - Source ZIPs in `D:\Soft\DingusPPC-MSVC\папка1\` and OpenUtau singers in `D:\Soft\OpenUtau-win-x64\Singers\`

## 2. Architecture & Sync Map
There are **three copies** of the engine logic that must stay in sync whenever synthesis, G2P, prosody, or text normalization changes:
1. **Primary development & CLI:** `tools/`
   - `tools/phoneme_synth.py` — 42-phoneme RU/UA G2P, diphone chain with fallbacks, authentic `Rozm.exe` `0x466e7c` synth (`synthesize_original_rozm`), studio 44.1 kHz synth (`synthesize_phonemes`).
   - `tools/prosody.py` — Punctuation-aware pauses (`,` `;` `:` `—` `.` `!` `?` `?!` `...`), pre-boundary lengthening, simplified Russian/Ukrainian IK F0 contours, island-based 44.1 kHz Epoch-Tracked TD-PSOLA (unvoiced consonants untouched).
   - `tools/auto_stressor.py` + `tools/stress_db.zlib` (built by `tools/build_stress_db.py`) — 94,551 RU forms + 2,786 UA `skfs` entries + morphological heuristics.
   - `tools/text_normalizer.py` — Numbers, times, currencies, percentages, Latin/English via `EUtDic.txt`.
   - `tools/build_voicebank.py` — Builds `Rozm.exe`-compatible headerless `ip2f`/`lp2f`/`Sd2f` banks from reclist WAVs (`--from-wavs`) or extracted UTAU voicebanks (`--from-utau`).
2. **Standalone distributable:** `dist/rozmovlyalka/` (`rozmovlyalka.py`, `prosody.py`, `auto_stressor.py`, `text_normalizer.py`, `stress_db.zlib`, `EUtDic.txt`, `voices/snf1..3`, `README.md`)
   - Pack into `Rozmovlyalka_Studio_TTS.zip` (exclude `__pycache__`, `.pyc`, `.wav`).
3. **Discord Userbot integration:** `D:\странные проекты\DIGALO NIKOLAI\DISCORD_USERBOT\` (`rozmovlyalka_engine.py`, `prosody.py`, `auto_stressor.py`, `text_normalizer.py`, `stress_db.zlib`).
   - Preserve `ModernRozmovlyalkaEngine.synthesize(text, output_wav, voice=1, speed=5, ...)` default signature for backward compatibility!

## 3. Reverse-Engineered Ground Truth (`original/Rozm.exe`)
Do not contradict these verified disassembly facts:
- **Voicebank format (`ip2f`, `lp2f`, `Sd2f`):** `42 × 42 = 1764` signed int32 offsets/lengths, 11025 Hz unsigned 8-bit mono PCM (silence = `0x80`).
  - `snf1` (Анатоль, 771 diphones): has binary header `hdr_len = chunk[0]`, `num_blocks = chunk[1]`, `Type 1` (silence) / `Type 2` (unvoiced 70B, 35B for `'т'`) / `Type 3` (voiced pitch periods) used by speed `1..9` (`speed=5` copies raw `chunk[hdr_len:]`).
  - `snf2` (Стьопа, 686 diphones) & `snf3` (Руся, 801 diphones): **headerless** (`hdr_len = 0`), no native speed control (`VA 0x466f9f`).
- **Consonant clusters (`0x466c63..0x466d60`):** Zero direct `C → C` diphones exist in `snf1/2/3`. `Rozm.exe` inserts pause `40` (`0xfa`) between every `C1 → C2`.
- **Original wave synth (`0x466e7c`):** 17-sample linear crossfade (`fade_half = 8`, `w[k] = k / 16.0`), zero F0 prosody (`0x465210` is word/stress-mark parsing, NOT intonation). `snf2` replaces `vowel → {т', ц', к, п, т, ц, ч}` with `vowel → 40` (`0x466f0c`).
- **No-doubling rule for custom banks (`build_voicebank.py`):** Like original `snf3`, stops/affricates and Japanese single-tap/glide consonants (`OMIT_INITIAL_ATTACK_IDS`) must NOT emit `(_ → C)`, and `_ → C` / `C → _` must be sliced strictly before `preutterance` (zero vowel bleed), while `VC` stops before the consonant burst/midpoint.

## 4. Modes & CLI Flags
- `--mode studio` *(default)*: 44.1 kHz 16-bit, phase-aligned Hann crossfade, vowel stretching, BWE, EQ, noise gate, `--prosody off|natural|expressive` (default `natural`).
- `--mode classic` (alias `--legacy`): 11025 Hz 8-bit, modern fallbacks & vowel stretching, no DSP/prosody.
- `--mode original`: faithful `0x466e7c` port (`--speed 1..9`, `--original-fallback`).

## 5. UTAU → Rozmovlyalka Voicebank Converter (`tools/build_voicebank.py`)
- **Scope boundary:** Converting UTAU voicebanks into Rozmovlyalka's `ip2f` / `lp2f` / `Sd2f` format lives **here** in `rozmovlyalka/tools/build_voicebank.py` — do **NOT** confuse this with the separate native UTAU TTS engine in `d:\странные проекты\utau_tts\`.
- **Cross-repo inputs (read-only):**
  - Imports `UtauVoicebank` and `note_to_hz` from `d:\странные проекты\utau_tts\oto_parser.py`.
  - Extracted Japanese UTAU source banks: `d:\странные проекты\utau_tts\voicebanks\` (5 banks: `桃音モモ連続音3段階`, `桃音モモSoft`, `桃音モモMellow`, `欲音ルコ♂連続音Ver.1.03`, `欲音ルコ♂単独音Ver.2.02`) and external `D:\Soft\OpenUtau-win-x64\Singers\重音テト音声ライブラリー`.
- **Converted outputs & demos:** `test_results\utau_to_rozm\` (`momo_3pitch_auto_snf3`, `momo_soft_snf3`, `momo_mellow_snf3`, `ruko_vcv_snf2`, `ruko_cv_snf2`, `teto_snf3`, plus `demo_wavs\`).
- **Key converter invariants already solved:**
  - `OMIT_INITIAL_ATTACK_IDS`: stops/affricates & Japanese single-taps/glides (`р/р'/л/л'/й`) must omit `(_ → C)` to prevent doubled bursts/flaps.
  - `_extract_pure_consonant` cuts strictly before `preutterance` (no ghost vowel bleed); `_extract_adaptive_vc` locates the preceding vowel end dynamically (fixes silent `VC` on long `ц`/`ч` closures).
  - Multipitch layers require `≥ 30` clean pitch-tagged entries (prevents Teto's `b1/b2/b3` breath clips in `重音テトエクストラ` from triggering fake multipitch); prefers `連続音`/`vcv` folder on ties.
  - CV-only banks (e.g. `欲音ルコ♂単独音Ver.2.02`) synthesize missing `VC` (stop closure / fricative half without burst), `VV`, and sparse `CV`s; Japanese banks lacking native `l` mirror `р/р' → л/л'` without overwriting native Romaji `la/li/lu/le/lo`.

## 6. Verification Commands
```powershell
# Phonetic regression test (must pass 6/6 with 0 skipped on snf1/snf2/snf3):
C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe tools/phonetic_test_suite.py

# Quick CLI smoke test across all 3 modes:
C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe tools/phoneme_synth.py "Привет, друг! Как дела?" --mode studio --prosody natural -o test_studio.wav
C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe tools/phoneme_synth.py "Добрый день, товарищ!" --mode original --speed 5 -o test_orig.wav
```

## 7. Known Limitations / Future Ideas
- `BSNbn` (19.1 MB Ukrainian root DB) is undecoded; replaced by `stress_db.zlib`.
- Russian homographs without sentence-level disambiguation (e.g. `до́ма` vs `дома́`) pick the dictionary default unless user marks stress with `\`.
- Custom voicebanks currently target 8-bit 11025 Hz for `Rozm.exe` compatibility; a Python-only 16-bit 44.1 kHz format is an easy future extension.
- Sibling project: `d:\странные проекты\utau_tts` (`build_voicebank.py --from-utau` imports `oto_parser.py` from there).
