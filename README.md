# Розмовлялька (Rozmovlyalka) — Reverse Engineering, Studio TTS, UST Singer & Custom Voicebanks

Отреверсенный и модернизированный дифонный движок синтеза речи **«Розмовлялька»** (оригинал 2003–2007 гг., Delphi 7) на Python / NumPy / SciPy: с аутентичным режимом оригинала (`Rozm.exe` `0x466e7c`), студийным `44.1 кГц` мастерингом, автоударением, живой интонацией, пением по `.ust` и сборщиком собственных голосовых банков (реклист, WAV, UTAU, VOCALOID `.ddb`, аудиозапись через STT).

> Технические детали реверса — в [docs/ENGINE_REVERSE_ENGINEERING.md](docs/ENGINE_REVERSE_ENGINEERING.md) и [docs/PHONEMES_AND_RUSSIAN_G2P.md](docs/PHONEMES_AND_RUSSIAN_G2P.md).

> **Важно:** оригинальные файлы `Rozm.exe` и голосовые банки (`snf1`, `snf2`, `snf3`, `skfs`, `EUtDic.txt`) **не включены** в репозиторий. Положите оригинальные файлы в папку `original/`, а дополнительные банки — в `voices/`.

---

## Возможности

- **Три режима синтеза** (`tools/phoneme_synth.py`):
  - `original` — аутентичный порт `Rozm.exe` (`0x466e7c`, 11 025 Гц 8-бит, проход `C → 40 → C`, скорость `1..9` для `snf1`, правило `snf2`).
  - `classic` — классический 8-бит с умными фоллбеками.
  - `studio` — `44.1 кГц` 16-бит мастеринг (фазовая стыковка, BWE, вокальный EQ, noise gate, живая F0-просодия TD-PSOLA).
- **Автоударение и нормализация**: `auto_stressor.py` (`stress_db.zlib` + морфология) и `text_normalizer.py` (цифры, даты, время, валюты, латиница).
- **Выразительность**: растягивание гласных и согласных (`привеееет`, `ссссс`, `ррррр`), повторение взрывных (`пппппривет`), интонации скобочек `)))`/`(((` и тильды `~`, опциональные UTAU-ресемплеры (`utau_resampler.py`).
- **Сборка и конвертация банков** (`tools/build_voicebank.py`, `tools/speech_to_bank.py`, `tools/utau_import_gui.pyw`):
  - Экспорт в 4 формата: **`snf3`**, **`snf2`**, **`snf1`** (с заголовками скорости для `Rozm.exe`) и эксклюзивный **`hq`** (`44.1 кГц` 16-bit lossless `Sd2f_hq`).
  - Источники: свой реклист + WAV, **UTAU** (CV / VCV / CVVC / мультипитч), **VOCALOID** (`.ddb/.ddi`), либо нарезка из произвольного аудио/видео с автовыравниванием.
  - Сохранение родного питча донора при конвертации (без искажений на безударных и концовках).
- **GUI и пение по `.ust`**:
  - `tools/speech_gui.py` — главная студия озвучки текста.
  - `tools/utau_import_gui.pyw` — графический конвертер банков.
  - `tools/ust_gui.py` / `tools/ust_singer.py` — импорт и проигрывание UTAU `.ust` голосами Розмовляльки.

---

## Структура репозитория

```text
├── tools/
│   ├── phoneme_synth.py             # Главный синтезатор (original / classic / studio + CLI)
│   ├── prosody.py                   # Интонационные контуры F0 и TD-PSOLA 44.1 кГц
│   ├── auto_stressor.py             # Автоударение RU/UA
│   ├── stress_db.zlib               # Сжатая база ударений
│   ├── text_normalizer.py           # Числа, время, валюты, проценты, латиница
│   ├── build_voicebank.py           # Конвертер и сборщик банков (snf3 / snf2 / snf1 / hq)
│   ├── speech_to_bank.py            # Сборка банка из произвольной речи (STT + выравнивание)
│   ├── vocaloid_parser.py           # Парсер незашифрованных VOCALOID .ddb/.ddi
│   ├── utau_resampler.py            # Поддержка внешних UTAU-ресемплеров
│   ├── speech_gui.py                # Основной GUI синтеза речи
│   ├── utau_import_gui.pyw          # GUI импорта/конвертации банков
│   ├── ust_singer.py / ust_gui.py   # Импорт и рендер .ust
│   ├── phonetic_test_suite.py       # Регрессионный фонетический тест
│   └── diphone_extractor.py / skfs_reader.py / bsnbn_reader.py / disasm_helper.py
├── docs/
│   ├── ENGINE_REVERSE_ENGINEERING.md
│   ├── PHONEMES_AND_RUSSIAN_G2P.md
│   ├── MODERNIZATION_ROADMAP.md
│   ├── reclist_mvp.txt
│   └── reclist_full.txt
└── AGENTS.md
```

---

## Установка и запуск

Требуется Python 3.10+ (`numpy`, `scipy`; опционально `soundfile`, `pymorphy2`).

```powershell
# Студийный синтез 44.1 кГц с живой интонацией:
python tools/phoneme_synth.py "Привет, друг! Как дела?" --voice snf1 --mode studio --prosody natural -o out.wav

# Аутентичный режим оригинального Rozm.exe:
python tools/phoneme_synth.py "Добрый день, товарищ!" --voice snf1 --mode original --speed 5 -o orig.wav

# Запуск GUI:
python tools/speech_gui.py
python tools/utau_import_gui.pyw

# Конвертация UTAU или VOCALOID банка в формат Розмовляльки (snf3 / snf2 / snf1 / hq):
python tools/build_voicebank.py --from-utau "path/to/utau_bank" --format hq -o voices/my_voice_hq
python tools/build_voicebank.py --from-vocaloid "path/to/bank.ddb" --format snf3 -o voices/my_voice_snf3
```
