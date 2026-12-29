"""UST Singing tab for Rozmovlyalka Studio GUI (sing .ust projects with any Rozmovlyalka voicebank!)."""

import io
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

from speech_gui import discover_voicebanks, is_valid_bank_dir, read_bank_summary

RATE = 44100
TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent


def _render_ust_worker(messages, ust_path: Path, voice_path: Path, opts: dict):
    try:
        if not ust_path.is_file():
            raise ValueError('Выбери существующий .ust файл.')
        if not is_valid_bank_dir(voice_path):
            raise ValueError('В выбранной папке не хватает файлов банка (ip2f/lp2f/Sd2f или ip2f_hq/lp2f_hq/Sd2f_hq).')

        import numpy as np
        from ust_singer import parse_ust, synthesize_ust

        messages.put(('stage', 'Читаю .ust проект…'))
        proj = parse_ust(str(ust_path))
        audio, stats = synthesize_ust(
            proj,
            str(voice_path),
            sample_rate=RATE,
            transpose=int(opts.get('transpose', 0)),
            auto_octave=bool(opts.get('auto_octave', True)),
            resampler=opts.get('resampler') or None,
            resampler_flags=opts.get('resampler_flags', ''),
            enable_vibrato=bool(opts.get('vibrato', True)),
            trim_leading_rest=bool(opts.get('trim_rest', True)),
            progress=lambda msg: messages.put(('stage', msg)),
        )
        if not np.any(np.abs(audio) > 1e-4):
            raise ValueError('Рендер не дал слышимого звука.')

        buf = io.BytesIO()
        pcm = np.clip(audio * 32767.0, -32767, 32767).astype('<i2').tobytes()
        with wave.open(buf, 'wb') as wf:
            wf.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            wf.writeframes(pcm)

        messages.put(('done', {
            'wav': buf.getvalue(),
            'voice_name': voice_path.name,
            'stats': stats,
        }))
    except Exception as exc:
        messages.put(('error', str(exc) or type(exc).__name__))


class UstPanel:
    def __init__(self, panel: ttk.Frame, root: tk.Tk, settings=None, on_change=None):
        self.root = root
        self.settings = settings or {}
        self.on_change = on_change

        self.ust_path = tk.StringVar(master=root, value=str(self.settings.get('ust_file', '') or ''))
        self.ust_choice = tk.StringVar(master=root)
        self.ust_info = tk.StringVar(master=root, value='Выбери .ust проект из списка или нажми «Файл .ust…»')

        self.voice = tk.StringVar(master=root, value=str(self.settings.get('ust_voice', '') or self.settings.get('speech_voice', '') or ''))
        self.voice_choice = tk.StringVar(master=root)
        self.voice_info = tk.StringVar(master=root, value='Выбери голос (Анатоль, Стьопа, Руся или импортированный банк)')

        self.resampler_path = tk.StringVar(master=root, value=str(self.settings.get('ust_resampler', '') or ''))
        self.resampler_choice = tk.StringVar(master=root, value='Встроенный (TD-PSOLA)')
        self.resampler_flags_var = tk.StringVar(master=root, value=str(self.settings.get('ust_resampler_flags', '') or ''))

        self.transpose_var = tk.IntVar(master=root, value=int(self.settings.get('ust_transpose', 0)))
        self.auto_octave_var = tk.BooleanVar(master=root, value=bool(self.settings.get('ust_auto_octave', True)))
        self.vibrato_var = tk.BooleanVar(master=root, value=bool(self.settings.get('ust_vibrato', True)))
        self.trim_rest_var = tk.BooleanVar(master=root, value=bool(self.settings.get('ust_trim_rest', True)))
        self.autoplay_var = tk.BooleanVar(master=root, value=bool(self.settings.get('ust_autoplay', True)))

        self.lyrics_preview = tk.StringVar(master=root, value='')
        self.status = tk.StringVar(master=root, value='Готов спеть .ust (поддерживает русский, хирагану, катакану, ромадзи и VCV)')

        self.messages = queue.Queue()
        self.busy = False
        self.wav = None
        self.last_meta = None
        self.preview = None
        self._play_token = 0
        self._ust_choices = []
        self._bank_choices = []
        self._resampler_choices = []

        panel.columnconfigure(0, weight=1)

        # Header
        hdr = ttk.Frame(panel)
        hdr.grid(row=0, sticky='ew', pady=(0, 10))
        hdr.columnconfigure(0, weight=1)
        ttk.Label(hdr, text='Пение по .ust (UTAU)', style='Title.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(
            hdr,
            text='Заставляет любой голос Розмовляльки петь настоящие .ust проекты по нотам, темпу и вибрато',
            style='Subtitle.TLabel',
        ).grid(row=1, column=0, sticky='w', pady=(2, 0))

        # 1. UST File card
        ucard = ttk.LabelFrame(panel, text=' 1. Проект песни (.ust) ', padding=(12, 8))
        ucard.grid(row=1, sticky='ew', pady=(0, 10))
        ucard.columnconfigure(0, weight=1)

        urow = ttk.Frame(ucard)
        urow.grid(row=0, sticky='ew')
        urow.columnconfigure(0, weight=1)
        self.ust_combo = ttk.Combobox(urow, textvariable=self.ust_choice, state='readonly')
        self.ust_combo.grid(row=0, column=0, sticky='ew')
        self.ust_combo.bind('<<ComboboxSelected>>', self._on_ust_select)
        self.ust_refresh_btn = ttk.Button(urow, text='Обновить', width=10, command=self.refresh_usts)
        self.ust_refresh_btn.grid(row=0, column=1, padx=(6, 0))
        self.ust_browse_btn = ttk.Button(urow, text='Файл .ust…', command=self._browse_ust)
        self.ust_browse_btn.grid(row=0, column=2, padx=(6, 0))

        self.ust_info_lbl = ttk.Label(ucard, textvariable=self.ust_info, style='Info.TLabel', wraplength=640)
        self.ust_info_lbl.grid(row=1, sticky='ew', pady=(6, 0))
        self.ust_info_lbl.bind('<Configure>', lambda e: self.ust_info_lbl.configure(wraplength=max(240, e.width)))

        self.lyrics_lbl = ttk.Label(ucard, textvariable=self.lyrics_preview, style='Muted.TLabel', wraplength=640)
        self.lyrics_lbl.grid(row=2, sticky='ew', pady=(3, 0))
        self.lyrics_lbl.bind('<Configure>', lambda e: self.lyrics_lbl.configure(wraplength=max(240, e.width)))

        # 2. Voicebank card
        vcard = ttk.LabelFrame(panel, text=' 2. Голосовой банк Розмовляльки ', padding=(12, 8))
        vcard.grid(row=2, sticky='ew', pady=(0, 10))
        vcard.columnconfigure(0, weight=1)

        vrow = ttk.Frame(vcard)
        vrow.grid(row=0, sticky='ew')
        vrow.columnconfigure(0, weight=1)
        self.voice_combo = ttk.Combobox(vrow, textvariable=self.voice_choice, state='readonly')
        self.voice_combo.grid(row=0, column=0, sticky='ew')
        self.voice_combo.bind('<<ComboboxSelected>>', self._on_voice_select)
        self.v_refresh_btn = ttk.Button(vrow, text='Обновить', width=10, command=self.refresh_voices)
        self.v_refresh_btn.grid(row=0, column=1, padx=(6, 0))
        self.v_browse_btn = ttk.Button(vrow, text='Другая папка…', command=self._browse_voice)
        self.v_browse_btn.grid(row=0, column=2, padx=(6, 0))

        ttk.Label(vcard, textvariable=self.voice_info, style='Muted.TLabel').grid(row=1, sticky='w', pady=(5, 0))

        # 3. Singing parameters card
        pcard = ttk.LabelFrame(panel, text=' 3. Параметры пения ', padding=(12, 8))
        pcard.grid(row=3, sticky='ew', pady=(0, 10))
        pcard.columnconfigure(1, weight=2)
        pcard.columnconfigure(4, weight=1)

        ttk.Label(pcard, text='Ресемплер UTAU').grid(row=0, column=0, sticky='w', padx=(0, 6))
        self.resampler_cb = ttk.Combobox(pcard, textvariable=self.resampler_choice, state='readonly')
        self.resampler_cb.grid(row=0, column=1, sticky='ew', pady=(0, 6))
        self.resampler_cb.bind('<<ComboboxSelected>>', self._on_resampler_select)
        self.resampler_browse_btn = ttk.Button(pcard, text='Обзор…', width=8, command=self._browse_resampler)
        self.resampler_browse_btn.grid(row=0, column=2, padx=(6, 12), pady=(0, 6))

        ttk.Label(pcard, text='Флаги (напр. g-5 bre20)').grid(row=0, column=3, sticky='w', padx=(0, 6), pady=(0, 6))
        self.resampler_flags_entry = ttk.Entry(pcard, textvariable=self.resampler_flags_var, width=14)
        self.resampler_flags_entry.grid(row=0, column=4, sticky='ew', pady=(0, 6))

        opt_row = ttk.Frame(pcard)
        opt_row.grid(row=1, column=0, columnspan=5, sticky='ew')
        ttk.Label(opt_row, text='Транспозиция (ст.):').pack(side='left')
        self.transpose_spin = ttk.Spinbox(opt_row, from_=-24, to=24, textvariable=self.transpose_var, width=5)
        self.transpose_spin.pack(side='left', padx=(6, 14))
        self.chk_auto_oct = ttk.Checkbutton(opt_row, text='Авто-октава под голос', variable=self.auto_octave_var)
        self.chk_vib = ttk.Checkbutton(opt_row, text='Вибрато', variable=self.vibrato_var)
        self.chk_trim = ttk.Checkbutton(opt_row, text='Обрезать тишину в начале', variable=self.trim_rest_var)
        self.chk_auto = ttk.Checkbutton(opt_row, text='Автовоспроизведение', variable=self.autoplay_var)
        for chk in (self.chk_auto_oct, self.chk_vib, self.chk_trim, self.chk_auto):
            chk.pack(side='left', padx=(0, 10))

        # Actions
        actions = ttk.Frame(panel)
        actions.grid(row=4, sticky='ew', pady=(2, 6))
        self.sing_btn = ttk.Button(actions, text='♪ Спеть .ust', style='Accent.TButton', command=self._start)
        self.play_btn = ttk.Button(actions, text='Прослушать', command=self._play, state='disabled')
        self.stop_btn = ttk.Button(actions, text='■ Стоп', command=self._stop, state='disabled')
        self.save_btn = ttk.Button(actions, text='Сохранить WAV…', command=self._save, state='disabled')
        for btn in (self.sing_btn, self.play_btn, self.stop_btn, self.save_btn):
            btn.pack(side='left', padx=(0, 8))

        self.progress = ttk.Progressbar(panel, mode='indeterminate')
        self.progress.grid(row=5, sticky='ew', pady=(0, 6))

        self.status_lbl = ttk.Label(panel, textvariable=self.status, style='Status.TLabel', wraplength=640)
        self.status_lbl.grid(row=6, sticky='ew')
        self.status_lbl.bind('<Configure>', lambda e: self.status_lbl.configure(wraplength=max(240, e.width)))

        self.controls = (
            self.ust_combo, self.ust_refresh_btn, self.ust_browse_btn,
            self.voice_combo, self.v_refresh_btn, self.v_browse_btn,
            self.resampler_cb, self.resampler_browse_btn, self.resampler_flags_entry,
            self.transpose_spin, self.chk_auto_oct, self.chk_vib, self.chk_trim, self.chk_auto,
            self.sing_btn,
        )

        self.refresh_usts()
        self.refresh_voices()
        self.refresh_resamplers()
        self._sync_resampler_flags()

    def _set_status(self, text: str, tone: str = 'normal'):
        style_map = {
            'normal': 'Status.TLabel',
            'working': 'Working.TLabel',
            'ok': 'Success.TLabel',
            'error': 'Error.TLabel',
        }
        self.status_lbl.configure(style=style_map.get(tone, 'Status.TLabel'))
        self.status.set(text)

    def _notify_settings(self):
        if self.on_change:
            self.on_change()

    def _sync_resampler_flags(self):
        if self.busy:
            return
        has_ext = bool(self.resampler_path.get().strip())
        self.resampler_flags_entry.configure(state='normal' if has_ext else 'disabled')

    def refresh_usts(self, select_path: Path = None):
        from ust_singer import discover_ust_files
        found = discover_ust_files()
        target = select_path or (Path(self.ust_path.get()) if self.ust_path.get().strip() else None)
        if target and target.is_file():
            nt = os.path.normcase(str(target.resolve()))
            if not any(os.path.normcase(str(p.resolve())) == nt for _, p in found):
                found.insert(0, (f'[Выбран] {target.stem}', target))

        self._ust_choices = found
        self.ust_combo.configure(values=[lbl for lbl, _ in found])

        chosen_idx = 0 if found else -1
        if target and target.is_file():
            nt = os.path.normcase(str(target.resolve()))
            for i, (_, p) in enumerate(found):
                if os.path.normcase(str(p.resolve())) == nt:
                    chosen_idx = i
                    break

        if chosen_idx >= 0:
            lbl, path = found[chosen_idx]
            self.ust_choice.set(lbl)
            self.ust_path.set(str(path))
            self._inspect_ust(path)
        else:
            self.ust_choice.set('')
            self.ust_info.set('Локальные .ust не найдены — нажми «Файл .ust…» чтобы выбрать песню.')
            self.lyrics_preview.set('')

    def _inspect_ust(self, path: Path):
        try:
            from ust_singer import parse_ust, midi_to_name, lyric_to_russian
            proj = parse_ust(str(path))
            lo, hi = proj.pitch_range_midi()
            sung = proj.sung_notes
            self.ust_info.set(
                f"♪ {proj.name} · {len(sung)} нот · BPM {proj.tempo:.1f} · "
                f"диапазон {midi_to_name(lo)}–{midi_to_name(hi)} · {proj.total_duration_s:.1f} с ({proj.encoding})"
            )
            prev_v = 'а'
            syls = []
            for n in sung[:26]:
                ru, prev_v = lyric_to_russian(n.lyric, prev_v)
                if ru:
                    syls.append(ru)
            self.lyrics_preview.set(
                'Слоги: ' + ' '.join(syls) + ('…' if len(sung) > 26 else '')
            )
        except Exception as exc:
            self.ust_info.set(f'⚠ Ошибка чтения .ust: {exc}')
            self.lyrics_preview.set('')

    def _on_ust_select(self, _event=None):
        sel = self.ust_choice.get()
        for lbl, path in self._ust_choices:
            if lbl == sel:
                self.ust_path.set(str(path))
                self._inspect_ust(path)
                self._notify_settings()
                break

    def _browse_ust(self):
        cur = self.ust_path.get().strip().strip('"')
        initial = str(Path(cur).parent) if cur and Path(cur).parent.is_dir() else r'D:\Soft\OpenUtau-win-x64'
        if not Path(initial).is_dir():
            initial = str(PROJECT_ROOT)
        path = filedialog.askopenfilename(
            parent=self.root,
            title='Выберите проект UTAU (.ust)',
            initialdir=initial,
            filetypes=[('UTAU проект (*.ust)', '*.ust'), ('Все файлы', '*.*')],
        )
        if path:
            self.refresh_usts(select_path=Path(path))
            self._notify_settings()

    def refresh_voices(self, select_path: Path = None):
        self._bank_choices = discover_voicebanks()
        target = select_path or (Path(self.voice.get()) if self.voice.get().strip() else None)
        if target and is_valid_bank_dir(target):
            nt = os.path.normcase(str(target.resolve()))
            if not any(os.path.normcase(str(p.resolve())) == nt for _, p in self._bank_choices):
                self._bank_choices.insert(0, (f'[Выбран] {target.name}', target))

        self.voice_combo.configure(values=[lbl for lbl, _ in self._bank_choices])
        chosen_idx = 0 if self._bank_choices else -1
        if target:
            try:
                nt = os.path.normcase(str(target.resolve()))
                for i, (_, p) in enumerate(self._bank_choices):
                    if os.path.normcase(str(p.resolve())) == nt:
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
            self.voice_info.set('Банки не найдены — выбери папку войсбанка.')

    def _on_voice_select(self, _event=None):
        sel = self.voice_choice.get()
        for lbl, path in self._bank_choices:
            if lbl == sel:
                self.voice.set(str(path))
                self.voice_info.set(f'{read_bank_summary(path)}  ·  {path}')
                self._notify_settings()
                break

    def _browse_voice(self):
        cur = self.voice.get().strip().strip('"')
        initial = cur if cur and Path(cur).is_dir() else str(PROJECT_ROOT)
        path = filedialog.askdirectory(parent=self.root, mustexist=True, initialdir=initial)
        if path:
            self.refresh_voices(select_path=Path(path))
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
            nt = os.path.normcase(os.path.abspath(target))
            if not any(p and os.path.normcase(os.path.abspath(p)) == nt for _, p in choices):
                choices.insert(1, (f'UTAU: {Path(target).stem} [выбран]', os.path.abspath(target)))

        self._resampler_choices = choices
        self.resampler_cb.configure(values=[lbl for lbl, _ in choices])

        chosen_idx = 0
        if target and os.path.isfile(target):
            nt = os.path.normcase(os.path.abspath(target))
            for i, (_, p) in enumerate(choices):
                if p and os.path.normcase(os.path.abspath(p)) == nt:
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
        self._sync_resampler_flags()
        self._notify_settings()

    def _browse_resampler(self):
        cur = self.resampler_path.get().strip().strip('"')
        initial = str(Path(cur).parent) if cur and Path(cur).parent.is_dir() else r'D:\Soft\OpenUtau-win-x64\Resamplers'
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
            self._sync_resampler_flags()
            self._notify_settings()

    def export_settings(self) -> dict:
        try:
            tr = int(self.transpose_var.get())
        except Exception:
            tr = 0
        return {
            'ust_file': self.ust_path.get().strip(),
            'ust_voice': self.voice.get().strip(),
            'ust_resampler': self.resampler_path.get().strip(),
            'ust_resampler_flags': self.resampler_flags_var.get().strip(),
            'ust_transpose': max(-24, min(24, tr)),
            'ust_auto_octave': bool(self.auto_octave_var.get()),
            'ust_vibrato': bool(self.vibrato_var.get()),
            'ust_trim_rest': bool(self.trim_rest_var.get()),
            'ust_autoplay': bool(self.autoplay_var.get()),
        }

    def _start(self):
        if self.busy:
            return
        ust_p = Path(self.ust_path.get().strip().strip('"'))
        voice_p = Path(self.voice.get().strip().strip('"'))
        if not ust_p.is_file():
            self._set_status('Выбери существующий файл .ust.', 'error')
            return
        if not voice_p.is_dir():
            self._set_status('Выбери папку голосового банка.', 'error')
            return

        self._notify_settings()
        self.cleanup()
        self.wav = None
        self.last_meta = None
        self.busy = True
        for w in (self.play_btn, self.save_btn, *self.controls):
            try:
                w.state(['disabled'])
            except Exception:
                w.configure(state='disabled')
        self.progress.start(12)
        self._set_status('Готовлю песню…', 'working')

        try:
            tr = int(self.transpose_var.get())
        except Exception:
            tr = 0
        opts = {
            'transpose': max(-24, min(24, tr)),
            'auto_octave': bool(self.auto_octave_var.get()),
            'resampler': self.resampler_path.get().strip() or None,
            'resampler_flags': self.resampler_flags_var.get().strip(),
            'vibrato': bool(self.vibrato_var.get()),
            'trim_rest': bool(self.trim_rest_var.get()),
        }
        threading.Thread(
            target=_render_ust_worker, args=(self.messages, ust_p, voice_p, opts), daemon=True
        ).start()
        self.root.after(70, self._poll)

    def _poll(self):
        done = False
        try:
            while True:
                event, data = self.messages.get_nowait()
                if event == 'stage':
                    self._set_status(data, 'working')
                    continue
                done = True
                self.progress.stop()
                self.busy = False
                for w in self.controls:
                    try:
                        w.state(['!disabled'])
                    except Exception:
                        w.configure(state='normal')
                self.ust_combo.configure(state='readonly')
                self.voice_combo.configure(state='readonly')
                self.resampler_cb.configure(state='readonly')
                self._sync_resampler_flags()

                if event == 'done':
                    self.wav = data['wav']
                    self.last_meta = data
                    st = data['stats']
                    self._set_status(
                        f"✓ Спето: {data['voice_name']} · {st['project_name']} · {st['duration_s']:.2f} с · "
                        f"{st['resampler']} · сдвиг {st['effective_transpose']:+d} ст.",
                        'ok',
                    )
                    self.play_btn.state(['!disabled'])
                    self.save_btn.state(['!disabled'])
                    if self.autoplay_var.get():
                        self._play()
                else:
                    self._set_status('Не удалось отрендерить .ust', 'error')
                    messagebox.showerror('Ошибка пения .ust', data, parent=self.root)
                break
        except queue.Empty:
            pass
        if not done:
            self.root.after(70, self._poll)

    def _play(self):
        if self.wav is None:
            return
        try:
            if self.preview is None:
                self.preview = tempfile.TemporaryDirectory(prefix='rozm-ust-preview-')
                (Path(self.preview.name) / 'song.wav').write_bytes(self.wav)
            p = Path(self.preview.name) / 'song.wav'
            winsound.PlaySound(str(p), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            self.stop_btn.state(['!disabled'])
            self._play_token += 1
            tok = self._play_token
            dur_ms = int((self.last_meta['stats']['duration_s'] if self.last_meta else 5.0) * 1000) + 300
            self.root.after(dur_ms, lambda: self._on_play_finished(tok))
        except (OSError, RuntimeError) as exc:
            messagebox.showerror('Не удалось воспроизвести WAV', str(exc), parent=self.root)

    def _on_play_finished(self, token: int):
        if token == self._play_token and self.stop_btn.instate(['!disabled']):
            self.stop_btn.state(['disabled'])

    def _stop(self):
        self._play_token += 1
        if self.stop_btn.instate(['!disabled']):
            winsound.PlaySound(None, 0)
            self.stop_btn.state(['disabled'])

    def _save(self):
        if self.wav is None:
            return
        st = (self.last_meta or {}).get('stats', {})
        vname = re.sub(r'[^0-9A-Za-zА-Яа-яЁё_-]+', '_', (self.last_meta or {}).get('voice_name', 'voice'))
        sname = re.sub(r'[^0-9A-Za-zА-Яа-яЁё_-]+', '_', st.get('project_name', 'song'))
        path = filedialog.asksaveasfilename(
            parent=self.root,
            initialfile=f'{vname}_{sname}.wav',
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
