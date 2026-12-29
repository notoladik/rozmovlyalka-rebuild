#!/usr/bin/env python3
"""Desktop Studio & Importer UI for Rozmovlyalka (UTAU / VOCALOID -> ip2f/lp2f/Sd2f + TTS Studio)."""

import ctypes
import json
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from speech_gui import SpeechPanel
from ust_gui import UstPanel

SETTINGS_FILE = TOOLS_DIR / '.gui_settings.json'
DEFAULT_EXPORT_PARENT = PROJECT_ROOT / 'test_results' / 'utau_to_rozm'

STAGES = {
    'read': '1/4 · Читаю индекс войсбанка (oto.ini / .ddi)…',
    'slice': '2/4 · Отбираю дубли и нарезаю дифоны…',
    'fill': '3/4 · Синтезирую недостающие переходы и зеркала…',
    'write': '4/4 · Нормализую громкость, замеряю F0 и сохраняю банк…',
}

EXPORT_FORMATS = (
    ('hq', 'Studio HQ · 44.1 кГц 16-bit (эксклюзив)'),
    ('snf3', 'Стандарт snf3 · 11 кГц 8-bit (Rozm.exe)'),
    ('snf2', 'Оригинал snf2 · 11 кГц 8-bit (Стьопа)'),
    ('snf1', 'Оригинал snf1 · 11 кГц 8-bit (скорость 1..9)'),
)


def _enable_hidpi():
    if os.name == 'nt':
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _load_settings() -> dict:
    if SETTINGS_FILE.is_file():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding='utf-8'))
        except Exception:
            pass
    return {}


def _save_settings(data: dict):
    try:
        SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    except OSError:
        pass


def _detect_source_kind(path: Path) -> str:
    """Returns 'vocaloid' for .ddb/.ddi files or folders containing them (without oto.ini), else 'utau'."""
    if path.is_file() and path.suffix.lower() in ('.ddb', '.ddi'):
        return 'vocaloid'
    if path.is_dir():
        try:
            has_oto = (path / 'oto.ini').is_file() or any(
                (sub / 'oto.ini').is_file() for sub in path.iterdir() if sub.is_dir()
            )
            if has_oto:
                return 'utau'
            for d in [path] + [s for s in path.iterdir() if s.is_dir()]:
                for ddb in d.glob('*.ddb'):
                    if ddb.with_suffix('.ddi').is_file():
                        return 'vocaloid'
                for sub in d.iterdir():
                    if sub.is_dir():
                        for ddb in sub.glob('*.ddb'):
                            if ddb.with_suffix('.ddi').is_file():
                                return 'vocaloid'
        except OSError:
            pass
    return 'utau'


def _discover_utau_sources() -> list:
    """Finds known extracted UTAU voicebanks and local VOCALOID .ddb/.ddi banks nearby."""
    utau_roots = [
        PROJECT_ROOT.parent / 'utau_tts' / 'voicebanks',
        Path(r'D:\Soft\OpenUtau-win-x64\Singers'),
    ]
    found = []
    seen = set()
    for base in utau_roots:
        try:
            if not base.is_dir():
                continue
            for child in sorted(base.iterdir()):
                if not child.is_dir():
                    continue
                has_oto = (child / 'oto.ini').is_file() or any(
                    (sub / 'oto.ini').is_file() for sub in child.iterdir() if sub.is_dir()
                )
                if not has_oto:
                    continue
                key = os.path.normcase(str(child.resolve()))
                if key not in seen:
                    seen.add(key)
                    tag = 'OpenUtau' if 'OpenUtau' in str(base) else 'utau_tts'
                    found.append((f'[{tag}] {child.name}', child))
        except OSError:
            continue

    # Discover installed VOCALOID .ddi + .ddb voicebanks (depth <= 2)
    vocaloid_roots = [
        Path(r'C:\Program Files (x86)\VoiceDB'),
        Path(r'C:\Program Files\VoiceDB'),
        Path(r'D:\Soft\VoiceDB'),
        Path(r'H:\Program File\tetov4'),
    ]
    for base in vocaloid_roots:
        try:
            if not base.is_dir():
                continue
            scan_dirs = [base]
            for c1 in sorted(base.iterdir()):
                if c1.is_dir():
                    scan_dirs.append(c1)
                    for c2 in sorted(c1.iterdir()):
                        if c2.is_dir():
                            scan_dirs.append(c2)
            for d in scan_dirs:
                for ddb in sorted(d.glob('*.ddb')):
                    if not ddb.with_suffix('.ddi').is_file():
                        continue
                    key = os.path.normcase(str(ddb.resolve()))
                    if key not in seen:
                        seen.add(key)
                        found.append((f'[VOCALOID] {ddb.stem}', ddb))
        except OSError:
            continue
    return found


def _suggest_unique_name(parent: Path, base_name: str, allow_overwrite: bool) -> str:
    if allow_overwrite or not parent.is_dir() or not (parent / base_name).exists():
        return base_name
    for n in range(2, 100):
        cand = f'{base_name}_{n}'
        if not (parent / cand).exists():
            return cand
    return base_name


def _problem(exc) -> str:
    raw = str(exc)
    hints = (
        ('No usable oto.ini aliases found', 'В выбранной папке и её подпапках не нашлось записей в oto.ini.'),
        ('No usable UTAU diphones found', 'Не нашлось пригодных переходов. Проверь алиасы и WAV, на которые указывает oto.ini.'),
        ('UTAU parser not found', 'Не найден oto_parser.py. Папка utau_tts должна лежать рядом с rozmovlyalka.'),
        ("Expected plain 'SND ' chunk", 'Этот файл .ddb, похоже, зашифрован или повреждён. Поддерживаются только незашифрованные банки VOCALOID (.ddi + .ddb с обычным PCM).'),
        ('Matching .ddi file not found', 'Рядом с .ddb не найден парный индексный файл .ddi.'),
        ('No matching .ddi + .ddb', 'В выбранной папке не найдена пара файлов .ddi и .ddb.'),
        ('Output already exists', 'Папка результата уже существует. Включи «Перезаписать» или задай другое имя.'),
        ('Choose an output folder outside', 'Папка результата должна быть вне исходного войсбанка.'),
    )
    for prefix, hint in hints:
        if raw.startswith(prefix):
            return hint + '\n\n' + raw
    if isinstance(exc, ModuleNotFoundError):
        return f'Не хватает модуля {exc.name}. Нужны NumPy и SciPy для Python 3.10.\n\n{raw}'
    return raw or type(exc).__name__


def _inspect_worker(messages, req_id: int, source: Path):
    try:
        kind = _detect_source_kind(source)
        if kind == 'vocaloid':
            from build_voicebank import inspect_vocaloid_bank
            info = inspect_vocaloid_bank(str(source))
            info['source_kind'] = 'vocaloid'
        else:
            from build_voicebank import inspect_utau_bank
            info = inspect_utau_bank(str(source))
            info['source_kind'] = 'utau'
        messages.put(('inspect_ok', (req_id, info)))
    except Exception as exc:
        messages.put(('inspect_err', (req_id, str(exc))))


def _convert_worker(messages, source: Path, target: Path, pitch: str, mirrors: bool, overwrite: bool, bank_format: str):
    try:
        kind = _detect_source_kind(source)
        if kind == 'vocaloid':
            from build_voicebank import compile_from_vocaloid
            meta = compile_from_vocaloid(
                str(source),
                str(target),
                pitch_hint=pitch,
                fill_mirrors=mirrors,
                overwrite=overwrite,
                bank_format=bank_format,
                progress=lambda stage: messages.put(('stage', stage)),
            )
        else:
            from build_voicebank import compile_from_utau
            meta = compile_from_utau(
                str(source),
                str(target),
                pitch_hint=pitch,
                fill_mirrors=mirrors,
                overwrite=overwrite,
                bank_format=bank_format,
                progress=lambda stage: messages.put(('stage', stage)),
            )
    except Exception as exc:
        messages.put(('error', _problem(exc)))
    else:
        messages.put(('done', (target, meta)))


class ImportWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.settings = _load_settings()

        root.title('Розмовлялька — Студия и импорт UTAU / VOCALOID')
        root.minsize(740, 620)
        root.geometry('780x660')
        root.protocol('WM_DELETE_WINDOW', self._close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self._setup_styles()

        default_parent = self.settings.get('import_parent') or str(DEFAULT_EXPORT_PARENT)
        self.fmt_map = {lbl: key for key, lbl in EXPORT_FORMATS}
        self.fmt_rev = {key: lbl for key, lbl in EXPORT_FORMATS}
        saved_fmt = self.settings.get('import_format', 'hq')
        self.source = tk.StringVar(master=root, value=self.settings.get('import_source', ''))
        self.source_choice = tk.StringVar(master=root)
        self.parent = tk.StringVar(master=root, value=default_parent)
        self.name = tk.StringVar(master=root)
        self.pitch = tk.StringVar(master=root, value='Авто')
        self.format_var = tk.StringVar(master=root, value=self.fmt_rev.get(saved_fmt, EXPORT_FORMATS[0][1]))
        self.mirrors = tk.BooleanVar(master=root, value=bool(self.settings.get('import_mirrors', True)))
        self.overwrite = tk.BooleanVar(master=root, value=False)
        self.bank_info = tk.StringVar(master=root, value='Выбери папку UTAU или файл .ddb / .ddi VOCALOID — тип и слои высоты определятся автоматически.')
        self.status = tk.StringVar(master=root, value='Готов к импорту')
        self.summary = tk.StringVar(master=root, value='После конвертации здесь появится подробный отчёт по дифонам, F0 и качеству срезов.')

        self.messages = queue.Queue()
        self.busy = False
        self.result = None
        self._inspect_seq = 0
        self._utau_sources = []
        self._pitch_choices = ['Авто']
        self.inputs = []

        self.tabs = ttk.Notebook(root)
        self.tabs.grid(sticky='nsew', padx=10, pady=10)
        import_tab = ttk.Frame(self.tabs, padding=16)
        speech_tab = ttk.Frame(self.tabs, padding=16)
        ust_tab = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(import_tab, text='  Импорт UTAU / VOCALOID  ')
        self.tabs.add(speech_tab, text='  Синтез речи (Студия)  ')
        self.tabs.add(ust_tab, text='  Пение (.ust)  ')
        self.speech_tab = speech_tab
        self.ust_tab = ust_tab
        self.speech = SpeechPanel(speech_tab, root, settings=self.settings, on_change=self._persist_settings)
        self.ust = UstPanel(ust_tab, root, settings=self.settings, on_change=self._persist_settings)

        self._build_import_tab(import_tab)
        self._refresh_utau_sources()
        self.root.after(70, self._poll)

    def _setup_styles(self):
        style = ttk.Style(self.root)
        for theme in ('vista', 'winnative', 'clam'):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure('.', font=('Segoe UI', 9))
        style.configure('Title.TLabel', font=('Segoe UI', 15, 'bold'))
        style.configure('Subtitle.TLabel', font=('Segoe UI', 9), foreground='#555555')
        style.configure('Muted.TLabel', font=('Segoe UI', 8), foreground='#5a5a5a')
        style.configure('Info.TLabel', font=('Segoe UI', 9), foreground='#1b4f72')
        style.configure('Status.TLabel', font=('Segoe UI', 9, 'bold'), foreground='#333333')
        style.configure('Working.TLabel', font=('Segoe UI', 9, 'bold'), foreground='#1565c0')
        style.configure('Success.TLabel', font=('Segoe UI', 9, 'bold'), foreground='#1a7f37')
        style.configure('Error.TLabel', font=('Segoe UI', 9, 'bold'), foreground='#c62828')
        style.configure('Accent.TButton', font=('Segoe UI', 9, 'bold'), padding=(12, 5))
        style.configure('TButton', padding=(8, 4))
        style.configure('TNotebook.Tab', padding=(10, 5), font=('Segoe UI', 9, 'bold'))

    def _build_import_tab(self, panel: ttk.Frame):
        panel.columnconfigure(0, weight=1)

        ttk.Label(panel, text='Импорт войсбанка UTAU / VOCALOID', style='Title.TLabel').grid(row=0, sticky='w')
        ttk.Label(
            panel,
            text='Конвертирует UTAU (CV/VCV/CVVC, oto.ini + WAV) и VOCALOID (.ddi + .ddb) в формат ip2f / lp2f / Sd2f для Розмовляльки',
            style='Subtitle.TLabel',
        ).grid(row=1, sticky='w', pady=(2, 12))

        # Source bank card
        scard = ttk.LabelFrame(panel, text=' 1. Исходный войсбанк (UTAU или VOCALOID) ', padding=(12, 8))
        scard.grid(row=2, sticky='ew', pady=(0, 10))
        scard.columnconfigure(0, weight=1)

        qrow = ttk.Frame(scard)
        qrow.grid(row=0, sticky='ew', pady=(0, 6))
        qrow.columnconfigure(1, weight=1)
        ttk.Label(qrow, text='Найденные банки:').grid(row=0, column=0, sticky='w', padx=(0, 8))
        self.src_combo = ttk.Combobox(qrow, textvariable=self.source_choice, state='readonly')
        self.src_combo.grid(row=0, column=1, sticky='ew')
        self.src_combo.bind('<<ComboboxSelected>>', self._on_source_combo)
        self.src_refresh = ttk.Button(qrow, text='Обновить', width=10, command=self._refresh_utau_sources)
        self.src_refresh.grid(row=0, column=2, padx=(6, 0))

        srow = ttk.Frame(scard)
        srow.grid(row=1, sticky='ew')
        srow.columnconfigure(0, weight=1)
        src_entry = ttk.Entry(srow, textvariable=self.source)
        src_entry.grid(row=0, column=0, sticky='ew')
        src_entry.bind('<FocusOut>', lambda _e: self._trigger_inspect())
        src_browse = ttk.Button(srow, text='Папка…', command=self._choose_source)
        src_browse.grid(row=0, column=1, padx=(6, 0))
        src_ddb = ttk.Button(srow, text='Файл .ddb…', command=self._choose_vocaloid_file)
        src_ddb.grid(row=0, column=2, padx=(6, 0))

        self.info_lbl = ttk.Label(scard, textvariable=self.bank_info, style='Info.TLabel', wraplength=640)
        self.info_lbl.grid(row=2, sticky='ew', pady=(6, 0))
        self.info_lbl.bind('<Configure>', lambda e: self.info_lbl.configure(wraplength=max(240, e.width)))
        self.inputs.extend((self.src_combo, self.src_refresh, src_entry, src_browse, src_ddb))

        # Output & options card
        ocard = ttk.LabelFrame(panel, text=' 2. Куда сохранить и параметры ', padding=(12, 8))
        ocard.grid(row=3, sticky='ew', pady=(0, 10))
        ocard.columnconfigure(0, weight=1)

        ttk.Label(ocard, text='Родительская папка результата').grid(row=0, sticky='w')
        prow = ttk.Frame(ocard)
        prow.grid(row=1, sticky='ew', pady=(2, 8))
        prow.columnconfigure(0, weight=1)
        parent_entry = ttk.Entry(prow, textvariable=self.parent)
        parent_entry.grid(row=0, column=0, sticky='ew')
        parent_browse = ttk.Button(prow, text='Обзор…', command=lambda: self._choose(self.parent))
        parent_browse.grid(row=0, column=1, padx=(6, 0))

        grid2 = ttk.Frame(ocard)
        grid2.grid(row=2, sticky='ew', pady=(0, 8))
        grid2.columnconfigure(0, weight=2)
        grid2.columnconfigure(1, weight=1)
        grid2.columnconfigure(2, weight=2)
        ttk.Label(grid2, text='Имя папки нового банка').grid(row=0, column=0, sticky='w')
        ttk.Label(grid2, text='Слой высоты').grid(row=0, column=1, sticky='w', padx=(10, 0))
        ttk.Label(grid2, text='Формат экспорта').grid(row=0, column=2, sticky='w', padx=(10, 0))
        name_entry = ttk.Entry(grid2, textvariable=self.name)
        name_entry.grid(row=1, column=0, sticky='ew', pady=(2, 0))
        self.pitch_cb = ttk.Combobox(grid2, textvariable=self.pitch, values=self._pitch_choices)
        self.pitch_cb.grid(row=1, column=1, sticky='ew', padx=(10, 0), pady=(2, 0))
        self.fmt_cb = ttk.Combobox(grid2, textvariable=self.format_var, values=[lbl for _, lbl in EXPORT_FORMATS], state='readonly')
        self.fmt_cb.grid(row=1, column=2, sticky='ew', padx=(10, 0), pady=(2, 0))

        opt_row = ttk.Frame(ocard)
        opt_row.grid(row=3, sticky='w')
        chk_mir = ttk.Checkbutton(opt_row, text='Заполнять пустые звуки близкими зеркалами (рекомендуется для RU/UA)', variable=self.mirrors)
        chk_mir.pack(side='left')
        chk_ow = ttk.Checkbutton(opt_row, text='Перезаписать существующую папку', variable=self.overwrite)
        chk_ow.pack(side='left', padx=(16, 0))
        self.inputs.extend((parent_entry, parent_browse, name_entry, self.pitch_cb, self.fmt_cb, chk_mir, chk_ow))

        # Action bar
        buttons = ttk.Frame(panel)
        buttons.grid(row=4, sticky='ew', pady=(2, 8))
        self.start = ttk.Button(buttons, text='▶ Конвертировать банк', style='Accent.TButton', command=self._start)
        self.start.pack(side='left')
        self.try_voice = ttk.Button(buttons, text='Озвучить этим банком →', command=self._try_voice, state='disabled')
        self.try_voice.pack(side='left', padx=(8, 0))
        self.open = ttk.Button(buttons, text='Открыть папку результата', command=self._open, state='disabled')
        self.open.pack(side='left', padx=(8, 0))

        self.progress = ttk.Progressbar(panel, mode='indeterminate')
        self.progress.grid(row=5, sticky='ew', pady=(0, 6))

        self.status_lbl = ttk.Label(panel, textvariable=self.status, style='Status.TLabel')
        self.status_lbl.grid(row=6, sticky='w', pady=(0, 6))

        rcard = ttk.LabelFrame(panel, text=' Отчёт конвертации ', padding=(12, 8))
        rcard.grid(row=7, sticky='ew')
        rcard.columnconfigure(0, weight=1)
        self.report = ttk.Label(rcard, textvariable=self.summary, justify='left', wraplength=640)
        self.report.grid(sticky='ew')
        self.report.bind('<Configure>', lambda e: self.report.configure(wraplength=max(240, e.width)))

    def _set_status(self, text: str, tone: str = 'normal'):
        styles = {'normal': 'Status.TLabel', 'working': 'Working.TLabel', 'ok': 'Success.TLabel', 'error': 'Error.TLabel'}
        self.status_lbl.configure(style=styles.get(tone, 'Status.TLabel'))
        self.status.set(text)

    def _refresh_utau_sources(self):
        self._utau_sources = _discover_utau_sources()
        labels = [lbl for lbl, _ in self._utau_sources]
        self.src_combo.configure(values=labels)
        cur = self.source.get().strip().strip('"')
        if cur and Path(cur).exists():
            norm_c = os.path.normcase(str(Path(cur).resolve()))
            for lbl, p in self._utau_sources:
                if os.path.normcase(str(p.resolve())) == norm_c:
                    self.source_choice.set(lbl)
                    break
            self._trigger_inspect()
        elif self._utau_sources:
            lbl, p = self._utau_sources[0]
            self.source_choice.set(lbl)
            self._apply_source(p)

    def _on_source_combo(self, _event=None):
        sel = self.source_choice.get()
        for lbl, p in self._utau_sources:
            if lbl == sel:
                self._apply_source(p)
                break

    def _apply_source(self, src: Path):
        self.source.set(str(src))
        parent = Path(self.parent.get().strip() or str(DEFAULT_EXPORT_PARENT))
        base = src.stem if src.is_file() else src.name
        self.name.set(_suggest_unique_name(parent, f'{base}_rozm', self.overwrite.get()))
        self._trigger_inspect()

    def _trigger_inspect(self):
        raw = self.source.get().strip().strip('"')
        if not raw or not Path(raw).exists():
            return
        self._inspect_seq += 1
        seq = self._inspect_seq
        self.bank_info.set('Сканирую индекс войсбанка и слои высоты…')
        threading.Thread(target=_inspect_worker, args=(self.messages, seq, Path(raw)), daemon=True).start()

    def _choose(self, var):
        current = var.get().strip().strip('"')
        initial = current if current and os.path.isdir(current) else str(DEFAULT_EXPORT_PARENT if DEFAULT_EXPORT_PARENT.is_dir() else PROJECT_ROOT)
        picked = filedialog.askdirectory(parent=self.root, initialdir=initial, mustexist=True)
        if picked:
            var.set(os.path.normpath(picked))
        return picked

    def _choose_source(self):
        if picked := self._choose(self.source):
            self.source_choice.set('')
            self._apply_source(Path(picked))

    def _choose_vocaloid_file(self):
        current = self.source.get().strip().strip('"')
        initial = str(Path(current).parent) if current and Path(current).exists() else r'C:\Program Files (x86)\VoiceDB'
        if not os.path.isdir(initial):
            initial = str(PROJECT_ROOT)
        picked = filedialog.askopenfilename(
            parent=self.root,
            title='Выбери файл войсбанка VOCALOID (.ddb или .ddi)',
            initialdir=initial,
            filetypes=[('VOCALOID VoiceDB', '*.ddb *.ddi'), ('Все файлы', '*.*')],
        )
        if picked:
            self.source_choice.set('')
            self._apply_source(Path(os.path.normpath(picked)))

    def _resolved_pitch(self) -> str:
        val = self.pitch.get().strip()
        if not val or val.startswith('Авто') or val.startswith('Один слой'):
            return ''
        return val

    def _input_paths(self):
        src = self.source.get().strip().strip('"')
        parent = self.parent.get().strip().strip('"')
        name = self.name.get().strip()
        src_p = Path(src) if src else None
        if not src_p or not src_p.exists():
            raise ValueError('Выбери существующую папку UTAU или файл .ddb / .ddi VOCALOID.')
        if not parent:
            raise ValueError('Укажи родительскую папку для сохранения.')
        p_parent = Path(parent)
        p_parent.mkdir(parents=True, exist_ok=True)
        if (not name or name in ('.', '..') or name.endswith('.') or Path(name).is_reserved()
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)):
            raise ValueError('Введи допустимое имя новой папки без пути и запрещённых символов.')
        src_r = src_p.resolve()
        src_dir = src_r if src_r.is_dir() else src_r.parent
        dst = p_parent.resolve() / name
        if dst.resolve().is_relative_to(src_dir):
            raise ValueError('Папка результата должна быть вне исходного войсбанка.')
        if os.path.lexists(dst) and not self.overwrite.get():
            raise ValueError('Такая папка уже существует. Включи «Перезаписать» или задай другое имя.')
        return src_r, dst

    def _start(self):
        if self.busy:
            return
        try:
            source, target = self._input_paths()
        except (ValueError, OSError) as exc:
            messagebox.showwarning('Проверь параметры', str(exc), parent=self.root)
            return

        self._persist_settings()
        self.result = None
        self.open.state(['disabled'])
        self.try_voice.state(['disabled'])
        self.busy = True
        for widget in (*self.inputs, self.start):
            try:
                widget.state(['disabled'])
            except Exception:
                widget.configure(state='disabled')
        self.summary.set('Исходные файлы войсбанка не изменяются — сборка идёт во временную папку и публикуется целиком.')
        self._set_status('Запускаю конвертацию…', 'working')
        self.progress.start(12)
        bank_fmt = self.fmt_map.get(self.format_var.get(), 'snf3')
        threading.Thread(
            target=_convert_worker,
            args=(self.messages, source, target, self._resolved_pitch(), self.mirrors.get(), self.overwrite.get(), bank_fmt),
            daemon=True,
        ).start()

    def _poll(self):
        try:
            while True:
                event, data = self.messages.get_nowait()
                if event == 'inspect_ok':
                    req_id, info = data
                    if req_id == self._inspect_seq:
                        if info['layers']:
                            auto_lbl = f"Авто ({info['default_layer']})"
                            self._pitch_choices = [auto_lbl, *info['layers']]
                            self.pitch_cb.configure(values=self._pitch_choices)
                            self.pitch.set(auto_lbl)
                            ltxt = f"слои: {', '.join(info['layers'])}"
                        else:
                            self._pitch_choices = ['Один слой (авто)']
                            self.pitch_cb.configure(values=self._pitch_choices)
                            self.pitch.set('Один слой (авто)')
                            ltxt = 'одновысотный'
                        if info.get('source_kind') == 'vocaloid':
                            self.bank_info.set(
                                f"✓ {info['name']} · {info['kind']} · {info['total_diphones']} дифонов · {ltxt}"
                            )
                        else:
                            self.bank_info.set(
                                f"✓ {info['name']} · {info['kind']} · {info['total_aliases']} алиасов · {ltxt}"
                            )
                    continue
                if event == 'inspect_err':
                    req_id, msg = data
                    if req_id == self._inspect_seq:
                        self.bank_info.set(f'⚠ Не удалось прочитать банк: {msg}')
                    continue
                if event == 'stage':
                    self._set_status(STAGES.get(data, data), 'working')
                    continue

                self.progress.stop()
                self.busy = False
                for widget in (*self.inputs, self.start):
                    try:
                        widget.state(['!disabled'])
                    except Exception:
                        widget.configure(state='normal')
                self.src_combo.configure(state='readonly')
                self.fmt_cb.configure(state='readonly')

                if event == 'done':
                    self.result, meta = data
                    self.open.state(['!disabled'])
                    self.try_voice.state(['!disabled'])
                    layer_txt = meta.get('selected_pitch_layer') or 'по умолчанию'
                    fmt_key = meta.get('bank_format', 'snf3')
                    fmt_badge = 'Studio HQ 44.1 кГц' if fmt_key == 'hq' else fmt_key
                    sd_lbl = 'Sd2f_hq' if fmt_key == 'hq' else 'Sd2f'
                    f0_txt = ''
                    if meta.get('median_f0_hz'):
                        g = 'женский' if meta.get('is_female') else 'мужской'
                        f0_txt = f" · F0 ~{meta['median_f0_hz']:.0f} Гц ({g})"
                    self._set_status(f"✓ Готово: {meta['utau_name']} · {fmt_badge} · слой: {layer_txt}{f0_txt}", 'ok')
                    self.summary.set(
                        f"Всего дифонов: {meta['total_diphones']} / 1764  "
                        f"(из исходников: {meta['source_diphones']}, прямых VC: {meta['direct_vc_pairs']}, "
                        f"{sd_lbl}: {meta['sd2f_bytes'] / 1024:.0f} КБ)\n"
                        f"Синтезировано переходов: CV={meta['synthesized_cv']}, VC={meta['synthesized_vc']}, "
                        f"VV={meta['synthesized_vv']} · зеркал: {meta['borrowed_pairs'] + meta['mirrored_unstressed']}\n"
                        f"Алиасов пропущено (битые/нераспозн.): {meta['unusable_aliases']} / {meta['unsupported_aliases']} · "
                        f"запасных дублей: {meta['fallback_aliases']}\n"
                        f"Папка: {self.result}"
                    )
                    self.speech.refresh_voices(select_path=self.result)
                    self.ust.refresh_voices(select_path=self.result)
                else:
                    self._set_status('Конвертация не завершилась', 'error')
                    self.summary.set(data)
                    messagebox.showerror('Ошибка импорта', data, parent=self.root)
        except queue.Empty:
            pass
        self.root.after(70, self._poll)

    def _open(self):
        if self.result is not None:
            try:
                os.startfile(str(self.result))
            except OSError as exc:
                messagebox.showerror('Не удалось открыть папку', str(exc), parent=self.root)

    def _try_voice(self):
        if self.result is not None:
            self.tabs.select(self.speech_tab)
            if not self.speech.busy:
                self.speech.set_voice(self.result)
                self.speech.text.focus_set()
            else:
                messagebox.showinfo('Синтез выполняется', 'Дождись завершения текущей озвучки.', parent=self.root)

    def _persist_settings(self):
        if not hasattr(self, 'speech'):
            return
        data = self.speech.export_settings()
        if hasattr(self, 'ust'):
            data.update(self.ust.export_settings())
        data.update({
            'import_source': self.source.get().strip(),
            'import_parent': self.parent.get().strip(),
            'import_mirrors': bool(self.mirrors.get()),
            'import_format': self.fmt_map.get(self.format_var.get(), 'hq'),
        })
        _save_settings(data)

    def _close(self):
        if self.busy:
            messagebox.showinfo('Импорт выполняется', 'Дождись завершения конвертации.', parent=self.root)
            return
        self._persist_settings()
        self.speech.cleanup()
        if hasattr(self, 'ust'):
            self.ust.cleanup()
        self.root.destroy()


def main():
    _enable_hidpi()
    root = tk.Tk()
    ImportWindow(root)
    root.mainloop()


if __name__ == '__main__':
    main()
