"""Text-to-speech studio tab for Rozmovlyalka (built-in & custom UTAU-imported voicebanks)."""

import io
import json
import os
import queue
import re
import tempfile
import threading
import tkinter as tk
import wave
import winsound
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


BANK_FILES = ('ip2f', 'lp2f', 'Sd2f')
HQ_BANK_FILES = ('ip2f_hq', 'lp2f_hq', 'Sd2f_hq')
RATE = 44100

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent

MODE_LABELS = [
    ('studio', 'Studio · 44.1 кГц + DSP'),
    ('classic', 'Classic · 8-бит + фоллбек'),
    ('original', 'Original · Rozm.exe (0x466e7c)'),
]
PROSODY_LABELS = [
    ('natural', 'Естественная (natural)'),
    ('expressive', 'Выразительная (expressive)'),
    ('off', 'Ровная (без интонации)'),
]
GENDER_LABELS = [
    ('auto', 'Авто (по банку)'),
    ('male', 'Мужской (80–240 Гц)'),
    ('female', 'Женский (145–390 Гц)'),
]

SAMPLE_PHRASES = [
    ('Диалог', 'Привет, друг! Как у тебя дела? Я сегодня проверил движок, вроде работает хорошо... А ты как думаешь?'),
    ('Эмоции', 'Привет))) Как дела~ Эхх((( Ну ладно, всё будет хорошо~~'),
    ('Карл', 'Карл у Клары украл кораллы, а Клара у Карла украла кларнет.'),
    ('Українська', 'Доброго ранку! Реве та стогне Дніпро широкий, сердитий вітер завива.'),
    ('Протяжка', 'Привеееет! Ураааааа, всё заработало на 100%!'),
]

BUILTIN_NAMES = {
    'snf1': 'Анатоль (snf1 · мужской)',
    'snf2': 'Стьопа (snf2 · мужской)',
    'snf3': 'Руся (snf3 · женский)',
}


def is_valid_bank_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    for files in (HQ_BANK_FILES, BANK_FILES):
        if all((path / name).is_file() for name in files):
            try:
                if all((path / name).stat().st_size == 42 * 42 * 4 for name in files[:2]):
                    return True
            except OSError:
                pass
    return False


def read_bank_summary(path: Path) -> str:
    meta_file = path / 'voice_meta.json'
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding='utf-8'))
            parts = []
            if meta.get('vocaloid_name') or meta.get('utau_name'):
                parts.append(str(meta.get('vocaloid_name') or meta.get('utau_name')))
            if meta.get('source') == 'vocaloid_bank':
                parts.append('VOCALOID')
            fmt = str(meta.get('bank_format', '')).lower()
            if fmt == 'hq':
                parts.append('Studio HQ 44.1 кГц')
            elif fmt in ('snf1', 'snf2', 'snf3'):
                parts.append(fmt)
            if meta.get('selected_pitch_layer'):
                parts.append(f"слой {meta['selected_pitch_layer']}")
            if meta.get('total_diphones'):
                parts.append(f"{meta['total_diphones']} дифонов")
            if meta.get('median_f0_hz'):
                g = 'женский' if meta.get('is_female') else 'мужской'
                parts.append(f"~{meta['median_f0_hz']:.0f} Гц ({g})")
            if parts:
                return ' · '.join(parts)
        except Exception:
            pass
    base = path.name.lower()
    if base in BUILTIN_NAMES:
        return f'Встроенный банк: {BUILTIN_NAMES[base]}'
    if is_valid_bank_dir(path):
        sd_file = path / 'Sd2f_hq' if (path / 'Sd2f_hq').is_file() else path / 'Sd2f'
        sd_kb = sd_file.stat().st_size / 1024.0
        kind = 'Studio HQ' if sd_file.name == 'Sd2f_hq' else 'Розмовлялька'
        return f'Банк {kind} ({sd_kb:.0f} КБ {sd_file.name})'
    return 'Выберите папку с файлами ip2f/lp2f/Sd2f или ip2f_hq/lp2f_hq/Sd2f_hq'


def discover_voicebanks() -> list:
    """Finds built-in snf1/snf2/snf3 and converted custom banks in test_results/utau_to_rozm."""
    found = []
    seen = set()

    def _add(label: str, path: Path):
        key = os.path.normcase(str(path.resolve()))
        if key not in seen and is_valid_bank_dir(path):
            seen.add(key)
            found.append((label, path))

    for root_cand in (PROJECT_ROOT / 'original', PROJECT_ROOT / 'dist' / 'rozmovlyalka' / 'voices'):
        for snf in ('snf1', 'snf2', 'snf3'):
            _add(f'[Оригинал] {BUILTIN_NAMES[snf]}', root_cand / snf)

    main = PROJECT_ROOT / 'voices'
    if main.is_dir():
        for child in sorted(main.iterdir()):
            _add('[Банк] ' + child.name, child)

    for folder_name, default_tag in (('speech_to_rozm', 'Speech'), ('vocaloid_to_rozm', 'VOCALOID'), ('utau_to_rozm', 'UTAU')):
        custom_root = PROJECT_ROOT / 'test_results' / folder_name
        if not custom_root.is_dir():
            continue
        for child in sorted(custom_root.iterdir()):
            if not is_valid_bank_dir(child):
                continue
            label = child.name
            tag = default_tag
            meta_file = child / 'voice_meta.json'
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding='utf-8'))
                    if meta.get('source') == 'vocaloid_bank':
                        tag = 'VOCALOID'
                    elif meta.get('source') == 'utau_bank':
                        tag = 'UTAU'
                    elif meta.get('source') == 'speech_audio':
                        tag = 'Speech'
                    fmt = str(meta.get('bank_format', '')).lower()
                    fmt_tag = ' · HQ 44кГц' if fmt == 'hq' else (f' · {fmt}' if fmt in ('snf1', 'snf2') else '')
                    layer = f" [{meta['selected_pitch_layer']}]" if meta.get('selected_pitch_layer') else ''
                    f0 = f" · {meta['median_f0_hz']:.0f} Гц" if meta.get('median_f0_hz') else ''
                    label = f"{child.name}{layer}{fmt_tag}{f0}"
                except Exception:
                    pass
            _add(f'[{tag}] {label}', child)

    return found


def _render(messages, text: str, voice: Path, opts: dict):
    try:
        if not is_valid_bank_dir(voice):
            raise ValueError('В выбранной папке не хватает валидных файлов банка (ip2f/lp2f/Sd2f или ip2f_hq/lp2f_hq/Sd2f_hq).')

        import numpy as np
        from phoneme_synth import (
            apply_auto_stress,
            normalize_text_for_speech,
            russian_to_phonemes,
            synthesize_original_rozm,
            synthesize_phonemes,
            _detect_voice_flags,
        )

        norm_text = normalize_text_for_speech(text) if opts['normalize'] else text
        if opts['auto_stress']:
            norm_text = apply_auto_stress(norm_text)

        tokens, meta = russian_to_phonemes(
            norm_text, return_repeats=True, normalize=False, auto_stress=False, return_meta=True
        )
        if not any(p < 40 for p, _ in tokens):
            raise ValueError('Не нашёл, что озвучить. Введи русский или украинский текст.')

        mode = opts['mode']
        speed = int(opts['speed'])
        gender = opts['gender']
        is_fem_override = None if gender == 'auto' else (gender == 'female')
        eff_female, _ = _detect_voice_flags(str(voice), is_female_override=is_fem_override)

        buffer = io.BytesIO()
        if mode == 'original':
            buf, trace = synthesize_original_rozm(
                tokens, str(voice), speed=speed, use_fallback=opts['orig_fallback']
            )
            if not buf:
                raise ValueError('Этот банк не дал звука в режиме Original.')
            with wave.open(buffer, 'wb') as wav:
                wav.setparams((1, 1, 11025, 0, 'NONE', 'not compressed'))
                wav.writeframes(buf)
            seconds = len(buf) / 11025.0
            fmt_label = '11 кГц, 8 бит · Original'
            skipped = sum(1 for t in trace if not t[3])
        else:
            speed_factor = 1.0 + (5 - speed) * 0.08
            is_studio = (mode == 'studio')
            audio, trace = synthesize_phonemes(
                tokens,
                str(voice),
                sample_rate=RATE,
                ms_per_extra_vowel=120.0 * speed_factor,
                ms_per_extra_consonant=85.0 * speed_factor,
                enable_stretch=bool(opts.get('stretch', True)),
                stressed_stretch=1.0 + 0.25 * speed_factor,
                hq_audio=is_studio,
                clause_breaks=meta['clause_breaks'],
                prosody_style=opts['prosody'] if is_studio else 'off',
                is_female=is_fem_override,
                resampler=opts.get('resampler') if is_studio else None,
                resampler_flags=opts.get('resampler_flags', '') if is_studio else '',
            )
            if is_studio:
                if not np.any(np.abs(audio) > 1e-4):
                    raise ValueError('Этот банк не дал слышимого звука для введённого текста.')
                pcm = np.clip(audio * 32767, -32767, 32767).astype('<i2').tobytes()
                with wave.open(buffer, 'wb') as wav:
                    wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                    wav.writeframes(pcm)
                seconds = len(audio) / float(RATE)
                f0_tag = 'женский F0' if eff_female else 'мужской F0'
                res_path = opts.get('resampler')
                res_tag = f" · {Path(res_path).stem}" if res_path else ''
                if res_path and opts.get('resampler_flags'):
                    res_tag += f" ({opts['resampler_flags'].strip()})"
                fmt_label = f"44,1 кГц, 16 бит · {opts['prosody']} · {f0_tag}{res_tag}"
            else:
                if not buf_len(audio):
                    raise ValueError('Этот банк не дал слышимого звука в режиме Classic.')
                with wave.open(buffer, 'wb') as wav:
                    wav.setparams((1, 1, 11025, 0, 'NONE', 'not compressed'))
                    wav.writeframes(audio)
                seconds = len(audio) / 11025.0
                fmt_label = '11 кГц, 8 бит · Classic'
            skipped = sum(1 for t in trace if not t[3])

        messages.put(('done', {
            'wav': buffer.getvalue(),
            'seconds': seconds,
            'voice_name': voice.name,
            'fmt': fmt_label,
            'norm_text': norm_text,
            'mode': mode,
            'skipped': skipped,
        }))
    except Exception as exc:
        messages.put(('error', str(exc) or type(exc).__name__))


def buf_len(audio) -> int:
    return len(audio) if audio is not None else 0


class SpeechPanel:
    def __init__(self, panel, root, settings=None, on_change=None):
        self.root = root
        self.settings = settings or {}
        self.on_change = on_change

        self.voice = tk.StringVar(master=root, value=self.settings.get('speech_voice', ''))
        self.voice_choice = tk.StringVar(master=root)
        self.voice_info = tk.StringVar(master=root, value='Выбери встроенный голос или сконвертированный UTAU / VOCALOID-банк')

        self.mode_map = {lbl: key for key, lbl in MODE_LABELS}
        self.mode_rev = {key: lbl for key, lbl in MODE_LABELS}
        self.prosody_map = {lbl: key for key, lbl in PROSODY_LABELS}
        self.prosody_rev = {key: lbl for key, lbl in PROSODY_LABELS}
        self.gender_map = {lbl: key for key, lbl in GENDER_LABELS}
        self.gender_rev = {key: lbl for key, lbl in GENDER_LABELS}

        self.mode_var = tk.StringVar(master=root, value=self.mode_rev.get(self.settings.get('speech_mode', 'original'), self.mode_rev['original']))
        self.prosody_var = tk.StringVar(master=root, value=self.prosody_rev.get(self.settings.get('speech_prosody', 'natural'), PROSODY_LABELS[0][1]))
        self.gender_var = tk.StringVar(master=root, value=self.gender_rev.get(self.settings.get('speech_gender', 'auto'), GENDER_LABELS[0][1]))
        self.speed_var = tk.IntVar(master=root, value=int(self.settings.get('speech_speed', 5)))
        self.auto_stress_var = tk.BooleanVar(master=root, value=bool(self.settings.get('speech_stress', True)))
        self.normalize_var = tk.BooleanVar(master=root, value=bool(self.settings.get('speech_norm', True)))
        self.stretch_var = tk.BooleanVar(master=root, value=bool(self.settings.get('speech_stretch', True)))
        self.autoplay_var = tk.BooleanVar(master=root, value=bool(self.settings.get('speech_autoplay', True)))
        self.orig_fallback_var = tk.BooleanVar(master=root, value=bool(self.settings.get('speech_orig_fb', False)))
        self.resampler_path = tk.StringVar(master=root, value=str(self.settings.get('speech_resampler', '') or ''))
        self.resampler_choice = tk.StringVar(master=root, value='Встроенный (TD-PSOLA)')
        self.resampler_flags_var = tk.StringVar(master=root, value=str(self.settings.get('speech_resampler_flags', '') or ''))

        self.status = tk.StringVar(master=root, value='Готов к синтезу (Ctrl+Enter — сгенерировать, Esc — стоп)')
        self.norm_preview = tk.StringVar(master=root, value='')
        self.messages = queue.Queue()
        self.busy = False
        self.wav = None
        self.last_meta = None
        self.preview = None
        self._play_token = 0
        self._bank_choices = []
        self._resampler_choices = []

        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(3, weight=1)

        # Header
        hdr = ttk.Frame(panel)
        hdr.grid(row=0, sticky='ew', pady=(0, 10))
        hdr.columnconfigure(0, weight=1)
        ttk.Label(hdr, text='Синтез речи', style='Title.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(hdr, text='Тестирование оригинальных голосов и импортированных UTAU-банков', style='Subtitle.TLabel').grid(row=1, column=0, sticky='w', pady=(2, 0))

        # Voice selection card
        vcard = ttk.LabelFrame(panel, text=' Голосовой банк ', padding=(12, 8))
        vcard.grid(row=1, sticky='ew', pady=(0, 10))
        vcard.columnconfigure(0, weight=1)

        vrow = ttk.Frame(vcard)
        vrow.grid(row=0, sticky='ew')
        vrow.columnconfigure(0, weight=1)
        self.voice_combo = ttk.Combobox(vrow, textvariable=self.voice_choice, state='readonly')
        self.voice_combo.grid(row=0, column=0, sticky='ew')
        self.voice_combo.bind('<<ComboboxSelected>>', self._on_combo_select)
        self.refresh_btn = ttk.Button(vrow, text='Обновить', width=10, command=self.refresh_voices)
        self.refresh_btn.grid(row=0, column=1, padx=(6, 0))
        self.browse_btn = ttk.Button(vrow, text='Другая папка…', command=self._browse)
        self.browse_btn.grid(row=0, column=2, padx=(6, 0))

        ttk.Label(vcard, textvariable=self.voice_info, style='Muted.TLabel').grid(row=1, sticky='w', pady=(5, 0))

        # Synthesis parameters card
        pcard = ttk.LabelFrame(panel, text=' Параметры синтеза ', padding=(12, 8))
        pcard.grid(row=2, sticky='ew', pady=(0, 10))
        for col in (0, 1, 2):
            pcard.columnconfigure(col, weight=1)

        ttk.Label(pcard, text='Режим движка').grid(row=0, column=0, sticky='w')
        ttk.Label(pcard, text='Живая интонация').grid(row=0, column=1, sticky='w', padx=(10, 0))
        ttk.Label(pcard, text='Диапазон F0').grid(row=0, column=2, sticky='w', padx=(10, 0))
        ttk.Label(pcard, text='Скорость').grid(row=0, column=3, sticky='w', padx=(10, 0))

        self.mode_cb = ttk.Combobox(pcard, textvariable=self.mode_var, values=[l for _, l in MODE_LABELS], state='readonly')
        self.mode_cb.grid(row=1, column=0, sticky='ew', pady=(2, 6))
        self.mode_cb.bind('<<ComboboxSelected>>', self._sync_mode_controls)

        self.prosody_cb = ttk.Combobox(pcard, textvariable=self.prosody_var, values=[l for _, l in PROSODY_LABELS], state='readonly')
        self.prosody_cb.grid(row=1, column=1, sticky='ew', padx=(10, 0), pady=(2, 6))

        self.gender_cb = ttk.Combobox(pcard, textvariable=self.gender_var, values=[l for _, l in GENDER_LABELS], state='readonly')
        self.gender_cb.grid(row=1, column=2, sticky='ew', padx=(10, 0), pady=(2, 6))

        self.speed_spin = ttk.Spinbox(pcard, from_=1, to=9, textvariable=self.speed_var, width=5, state='readonly')
        self.speed_spin.grid(row=1, column=3, sticky='ew', padx=(10, 0), pady=(2, 6))

        # Optional UTAU Resampler + Flags row (active in Studio mode)
        rrow = ttk.Frame(pcard)
        rrow.grid(row=2, column=0, columnspan=4, sticky='ew', pady=(0, 6))
        rrow.columnconfigure(1, weight=2)
        rrow.columnconfigure(4, weight=1)

        ttk.Label(rrow, text='Ресемплер UTAU').grid(row=0, column=0, sticky='w', padx=(0, 6))
        self.resampler_cb = ttk.Combobox(rrow, textvariable=self.resampler_choice, state='readonly')
        self.resampler_cb.grid(row=0, column=1, sticky='ew')
        self.resampler_cb.bind('<<ComboboxSelected>>', self._on_resampler_select)
        self.resampler_browse_btn = ttk.Button(rrow, text='Обзор…', width=8, command=self._browse_resampler)
        self.resampler_browse_btn.grid(row=0, column=2, padx=(6, 12))

        ttk.Label(rrow, text='Флаги (напр. g-5 bre20)').grid(row=0, column=3, sticky='w', padx=(0, 6))
        self.resampler_flags_entry = ttk.Entry(rrow, textvariable=self.resampler_flags_var, width=14)
        self.resampler_flags_entry.grid(row=0, column=4, sticky='ew')

        chk_row = ttk.Frame(pcard)
        chk_row.grid(row=3, column=0, columnspan=4, sticky='w')
        self.chk_stress = ttk.Checkbutton(chk_row, text='Автоударение', variable=self.auto_stress_var)
        self.chk_norm = ttk.Checkbutton(chk_row, text='Числа и латиница', variable=self.normalize_var)
        self.chk_stretch = ttk.Checkbutton(chk_row, text='Растягивать повторы', variable=self.stretch_var)
        self.chk_auto = ttk.Checkbutton(chk_row, text='Автовоспроизведение', variable=self.autoplay_var)
        self.chk_fb = ttk.Checkbutton(chk_row, text='Фоллбек в Original', variable=self.orig_fallback_var)
        for idx, chk in enumerate((self.chk_stress, self.chk_norm, self.chk_stretch, self.chk_auto, self.chk_fb)):
            chk.pack(side='left', padx=(0 if idx == 0 else 10, 0))

        # Text editor card
        tcard = ttk.LabelFrame(panel, text=' Текст (русский / украинский, ударение вручную: \\ после гласной) ', padding=(12, 8))
        tcard.grid(row=3, sticky='nsew', pady=(0, 10))
        tcard.columnconfigure(0, weight=1)
        tcard.rowconfigure(1, weight=1)

        presets_bar = ttk.Frame(tcard)
        presets_bar.grid(row=0, sticky='ew', pady=(0, 6))
        ttk.Label(presets_bar, text='Примеры:', style='Muted.TLabel').pack(side='left', padx=(0, 6))
        for title, sample in SAMPLE_PHRASES:
            ttk.Button(
                presets_bar, text=title, width=max(7, len(title) + 1),
                command=lambda s=sample: self._set_text(s)
            ).pack(side='left', padx=(0, 4))
        ttk.Button(presets_bar, text='Очистить', command=lambda: self._set_text('')).pack(side='right')

        editor = ttk.Frame(tcard)
        editor.grid(row=1, sticky='nsew')
        editor.columnconfigure(0, weight=1)
        editor.rowconfigure(0, weight=1)
        self.text = tk.Text(
            editor, height=6, width=52, wrap='word', undo=True,
            font=('Segoe UI', 10), padx=8, pady=6, relief='solid', borderwidth=1
        )
        self.text.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(editor, command=self.text.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        self.text.configure(yscrollcommand=scroll.set)
        self.text.bind('<Control-Return>', self._shortcut)
        self.text.bind('<F5>', self._shortcut)
        self.text.bind('<Escape>', self._esc_stop)
        initial_text = self.settings.get('speech_text') or SAMPLE_PHRASES[0][1]
        self.text.insert('1.0', initial_text)

        # Normalized stress preview
        self.norm_lbl = ttk.Label(tcard, textvariable=self.norm_preview, style='Muted.TLabel', wraplength=600)
        self.norm_lbl.grid(row=2, sticky='ew', pady=(6, 0))
        self.norm_lbl.bind('<Configure>', lambda e: self.norm_lbl.configure(wraplength=max(240, e.width)))

        # Controls + status bar
        actions = ttk.Frame(panel)
        actions.grid(row=4, sticky='ew', pady=(0, 6))
        self.generate = ttk.Button(actions, text='▶ Сгенерировать', style='Accent.TButton', command=self._start)
        self.play = ttk.Button(actions, text='Прослушать', command=self._play, state='disabled')
        self.stop = ttk.Button(actions, text='■ Стоп', command=self._stop, state='disabled')
        self.save = ttk.Button(actions, text='Сохранить WAV…', command=self._save, state='disabled')
        for btn in (self.generate, self.play, self.stop, self.save):
            btn.pack(side='left', padx=(0, 8))

        self.progress = ttk.Progressbar(panel, mode='indeterminate')
        self.progress.grid(row=5, sticky='ew', pady=(0, 6))

        self.status_lbl = ttk.Label(panel, textvariable=self.status, style='Status.TLabel', wraplength=620)
        self.status_lbl.grid(row=6, sticky='ew')
        self.status_lbl.bind('<Configure>', lambda e: self.status_lbl.configure(wraplength=max(240, e.width)))

        self.controls = (
            self.voice_combo, self.refresh_btn, self.browse_btn,
            self.mode_cb, self.prosody_cb, self.gender_cb, self.speed_spin,
            self.resampler_cb, self.resampler_browse_btn, self.resampler_flags_entry,
            self.chk_stress, self.chk_norm, self.chk_stretch, self.chk_auto, self.chk_fb, self.generate,
        )

        self.refresh_voices()
        self.refresh_resamplers()
        self._sync_mode_controls(notify=False)

    def _set_status(self, text: str, tone: str = 'normal'):
        style_map = {
            'normal': 'Status.TLabel',
            'working': 'Working.TLabel',
            'ok': 'Success.TLabel',
            'error': 'Error.TLabel',
        }
        self.status_lbl.configure(style=style_map.get(tone, 'Status.TLabel'))
        self.status.set(text)

    def _set_text(self, value: str):
        if self.busy:
            return
        self.text.delete('1.0', 'end')
        if value:
            self.text.insert('1.0', value)
        self.text.focus_set()

    def _sync_mode_controls(self, _event=None, notify: bool = True):
        if self.busy:
            return
        mode = self.mode_map.get(self.mode_var.get(), 'original')
        has_ext_resamp = bool(self.resampler_path.get().strip())
        if mode == 'studio':
            self.prosody_cb.configure(state='readonly')
            self.gender_cb.configure(state='readonly')
            self.resampler_cb.configure(state='readonly')
            self.resampler_browse_btn.state(['!disabled'])
            self.resampler_flags_entry.configure(state='normal' if has_ext_resamp else 'disabled')
            self.chk_stretch.state(['!disabled'])
            self.chk_fb.state(['disabled'])
        elif mode == 'original':
            self.prosody_cb.configure(state='disabled')
            self.gender_cb.configure(state='disabled')
            self.resampler_cb.configure(state='disabled')
            self.resampler_browse_btn.state(['disabled'])
            self.resampler_flags_entry.configure(state='disabled')
            self.chk_stretch.state(['disabled'])
            self.chk_fb.state(['!disabled'])
        else:
            self.prosody_cb.configure(state='disabled')
            self.gender_cb.configure(state='disabled')
            self.resampler_cb.configure(state='disabled')
            self.resampler_browse_btn.state(['disabled'])
            self.resampler_flags_entry.configure(state='disabled')
            self.chk_stretch.state(['!disabled'])
            self.chk_fb.state(['disabled'])
        if notify:
            self._notify_settings()

    def refresh_resamplers(self, select_path: str = None):
        choices = [('Встроенный (TD-PSOLA)', '')]
        try:
            from utau_resampler import discover_resamplers
            for stem, exe in discover_resamplers():
                choices.append((f'UTAU: {stem}', str(exe)))
        except Exception:
            pass

        target = (select_path if select_path is not None else self.resampler_path.get()).strip().strip('"')
        if target and os.path.isfile(target):
            norm_t = os.path.normcase(os.path.abspath(target))
            if not any(p and os.path.normcase(os.path.abspath(p)) == norm_t for _, p in choices):
                choices.insert(1, (f'UTAU: {Path(target).stem} [выбран]', os.path.abspath(target)))

        self._resampler_choices = choices
        self.resampler_cb.configure(values=[lbl for lbl, _ in choices])

        chosen_idx = 0
        if target:
            norm_t = os.path.normcase(os.path.abspath(target)) if os.path.isfile(target) else ''
            for i, (_, p) in enumerate(choices):
                if p and norm_t and os.path.normcase(os.path.abspath(p)) == norm_t:
                    chosen_idx = i
                    break

        lbl, path = choices[chosen_idx]
        self.resampler_choice.set(lbl)
        self.resampler_path.set(path)

    def _on_resampler_select(self, _event=None):
        sel = self.resampler_choice.get()
        for lbl, path in self._resampler_choices:
            if lbl == sel:
                self.resampler_path.set(path)
                break
        self._sync_mode_controls(notify=True)

    def _browse_resampler(self):
        current = self.resampler_path.get().strip().strip('"')
        initial = str(Path(current).parent) if current and Path(current).parent.is_dir() else r'D:\Soft\OpenUtau-win-x64\Resamplers'
        if not Path(initial).is_dir():
            initial = str(PROJECT_ROOT)
        path = filedialog.askopenfilename(
            parent=self.root,
            title='Выберите UTAU ресемплер (.exe)',
            initialdir=initial,
            filetypes=[('UTAU ресемплер (*.exe)', '*.exe'), ('Все файлы', '*.*')],
        )
        if path:
            self.refresh_resamplers(select_path=path)
            self._sync_mode_controls(notify=True)

    def refresh_voices(self, select_path: Path = None):
        self._bank_choices = discover_voicebanks()
        target = select_path or (Path(self.voice.get()) if self.voice.get().strip() else None)

        if target and is_valid_bank_dir(target):
            norm_t = os.path.normcase(str(target.resolve()))
            if not any(os.path.normcase(str(p.resolve())) == norm_t for _, p in self._bank_choices):
                self._bank_choices.insert(0, (f'[Выбран] {target.name}', target))

        labels = [lbl for lbl, _ in self._bank_choices]
        self.voice_combo.configure(values=labels)

        chosen_idx = 0 if self._bank_choices else -1
        if target:
            try:
                norm_t = os.path.normcase(str(target.resolve()))
                for i, (_, p) in enumerate(self._bank_choices):
                    if os.path.normcase(str(p.resolve())) == norm_t:
                        chosen_idx = i
                        break
            except OSError:
                pass

        if chosen_idx >= 0:
            lbl, path = self._bank_choices[chosen_idx]
            self.voice_choice.set(lbl)
            self.voice.set(str(path))
            self.voice_info.set(f'{read_bank_summary(path)}  ·  {path}')
        else:
            self.voice_choice.set('')
            self.voice_info.set('Банки не найдены — нажмите «Другая папка…» или импортируйте UTAU.')

    def _on_combo_select(self, _event=None):
        sel = self.voice_choice.get()
        for lbl, path in self._bank_choices:
            if lbl == sel:
                self.set_voice(path)
                break

    def set_voice(self, path):
        p = Path(path)
        self.voice.set(str(p))
        self.refresh_voices(select_path=p)
        if not self.busy:
            self._set_status(f'Выбран банк: {p.name}. Нажми «Сгенерировать» или Ctrl+Enter.', 'normal')
        self._notify_settings()

    def _browse(self):
        current = self.voice.get().strip().strip('"')
        initial = current if current and Path(current).is_dir() else str(PROJECT_ROOT / 'test_results' / 'utau_to_rozm')
        if not Path(initial).is_dir():
            initial = str(PROJECT_ROOT)
        path = filedialog.askdirectory(parent=self.root, mustexist=True, initialdir=initial)
        if path:
            self.set_voice(Path(path))

    def _shortcut(self, _event):
        self._start()
        return 'break'

    def _esc_stop(self, _event):
        self._stop()
        return 'break'

    def export_settings(self) -> dict:
        return {
            'speech_voice': self.voice.get().strip(),
            'speech_mode': self.mode_map.get(self.mode_var.get(), 'original'),
            'speech_prosody': self.prosody_map.get(self.prosody_var.get(), 'natural'),
            'speech_gender': self.gender_map.get(self.gender_var.get(), 'auto'),
            'speech_speed': int(self.speed_var.get()),
            'speech_resampler': self.resampler_path.get().strip(),
            'speech_resampler_flags': self.resampler_flags_var.get().strip(),
            'speech_stress': bool(self.auto_stress_var.get()),
            'speech_norm': bool(self.normalize_var.get()),
            'speech_stretch': bool(self.stretch_var.get()),
            'speech_autoplay': bool(self.autoplay_var.get()),
            'speech_orig_fb': bool(self.orig_fallback_var.get()),
            'speech_text': self.text.get('1.0', 'end-1c').strip()[:500],
        }

    def _notify_settings(self):
        if self.on_change:
            self.on_change()

    def _start(self):
        if self.busy:
            return
        text = self.text.get('1.0', 'end-1c').strip()
        path = self.voice.get().strip().strip('"')
        if not text:
            self._set_status('Введи текст для озвучки.', 'error')
            self.text.focus_set()
            return
        if not path or not Path(path).is_dir():
            self._set_status('Выбери существующую папку войсбанка.', 'error')
            return

        self._notify_settings()
        self.cleanup()
        self.wav = None
        self.last_meta = None
        self.busy = True
        for widget in (self.play, self.save, *self.controls):
            try:
                widget.state(['disabled'])
            except Exception:
                widget.configure(state='disabled')
        self.text.configure(state='disabled')
        self.progress.start(12)
        self._set_status('Генерирую речь…', 'working')

        opts = {
            'mode': self.mode_map.get(self.mode_var.get(), 'original'),
            'prosody': self.prosody_map.get(self.prosody_var.get(), 'natural'),
            'gender': self.gender_map.get(self.gender_var.get(), 'auto'),
            'speed': max(1, min(9, int(self.speed_var.get()))),
            'resampler': self.resampler_path.get().strip() or None,
            'resampler_flags': self.resampler_flags_var.get().strip(),
            'auto_stress': bool(self.auto_stress_var.get()),
            'normalize': bool(self.normalize_var.get()),
            'stretch': bool(self.stretch_var.get()),
            'orig_fallback': bool(self.orig_fallback_var.get()),
        }
        threading.Thread(
            target=_render, args=(self.messages, text, Path(path).expanduser(), opts), daemon=True
        ).start()
        self.root.after(60, self._poll)

    def _poll(self):
        try:
            event, result = self.messages.get_nowait()
        except queue.Empty:
            self.root.after(60, self._poll)
            return

        self.progress.stop()
        self.busy = False
        for widget in self.controls:
            try:
                widget.state(['!disabled'])
            except Exception:
                widget.configure(state='normal')
        self.voice_combo.configure(state='readonly')
        self.mode_cb.configure(state='readonly')
        self.speed_spin.configure(state='readonly')
        self.text.configure(state='normal')
        self._sync_mode_controls()

        if event == 'done':
            self.wav = result['wav']
            self.last_meta = result
            skip_note = f" · пропусков: {result['skipped']}" if result['skipped'] else ''
            self._set_status(
                f"✓ Готово: {result['voice_name']} · {result['seconds']:.2f} с · {result['fmt']}{skip_note}",
                'ok',
            )
            norm = result.get('norm_text', '').strip()
            self.norm_preview.set(f'Ударения: {norm}' if norm else '')
            self.play.state(['!disabled'])
            self.save.state(['!disabled'])
            if self.autoplay_var.get():
                self._play()
        else:
            self._set_status('Не удалось сгенерировать речь', 'error')
            messagebox.showerror('Ошибка синтеза', result, parent=self.root)

    def _play(self):
        if self.wav is None:
            return
        try:
            if self.preview is None:
                self.preview = tempfile.TemporaryDirectory(prefix='rozm-preview-')
                try:
                    (Path(self.preview.name) / 'preview.wav').write_bytes(self.wav)
                except OSError:
                    self.cleanup()
                    raise
            path = Path(self.preview.name) / 'preview.wav'
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            self.stop.state(['!disabled'])
            self._play_token += 1
            tok = self._play_token
            dur_ms = int((self.last_meta['seconds'] if self.last_meta else 2.0) * 1000) + 250
            self.root.after(dur_ms, lambda: self._on_play_finished(tok))
        except (OSError, RuntimeError) as exc:
            messagebox.showerror('Не удалось воспроизвести WAV', str(exc), parent=self.root)

    def _on_play_finished(self, token: int):
        if token == self._play_token and self.stop.instate(['!disabled']):
            self.stop.state(['disabled'])

    def _stop(self):
        self._play_token += 1
        if self.stop.instate(['!disabled']):
            winsound.PlaySound(None, 0)
            self.stop.state(['disabled'])

    def _save(self):
        if self.wav is None:
            return
        vname = re.sub(r'[^0-9A-Za-zА-Яа-яЁё_-]+', '_', (self.last_meta or {}).get('voice_name', 'speech'))
        mode = (self.last_meta or {}).get('mode', 'studio')
        path = filedialog.asksaveasfilename(
            parent=self.root,
            initialfile=f'{vname}_{mode}.wav',
            defaultextension='.wav',
            filetypes=[('Аудио WAV', '*.wav')],
        )
        if path:
            try:
                Path(path).write_bytes(self.wav)
            except OSError as exc:
                messagebox.showerror('Не удалось сохранить WAV', str(exc), parent=self.root)
            else:
                self._set_status(f'✓ Сохранено: {path}', 'ok')

    def cleanup(self):
        self._stop()
        if self.preview is not None:
            self.preview.cleanup()
            self.preview = None
