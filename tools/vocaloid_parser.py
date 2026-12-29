#!/usr/bin/env python3
"""
Standalone read-only parser for unencrypted VOCALOID (.ddi + .ddb) voicebanks.

Parses plain 'SND ' 44.1 kHz 16-bit mono PCM blocks and DDI articulation (ART)
diphone/triphone indexes with pitch/dynamics metadata, cutoff offsets, and EpR
frame spans. Never modifies source voicebank files and only supports standard
unencrypted .ddb files containing plain 'SND ' PCM chunks.
"""

from __future__ import annotations

import io
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np

EPR_HOP_SAMPLES = 256  # Standard VOCALOID EpR frame hop (256 samples @ 44.1 kHz = 5.805 ms)
NOTE_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')


@dataclass
class ArtTake:
    """Single diphone/triphone recording take referenced by DDI ARTp."""
    chunk_offset: int      # Byte offset of 'SND ' chunk header in .ddb
    cutoff_bytes: int      # Active window start offset inside PCM payload (bytes)
    epr_frames: int        # Number of EpR frames (active window length = epr_frames * 256 samples)
    pitch_cents: float     # Cents relative to A4 (440 Hz); 0 or extreme negative for unvoiced
    pitch_hz: Optional[float]
    dynamics: float
    sample_rate: int = 44100


@dataclass
class PitchLayer:
    """Detected pitch cluster in a multipitch VOCALOID bank."""
    label: str             # Musical note label (e.g. 'C4', 'F4')
    median_hz: float
    median_cents: float
    count: int


@dataclass
class VocaloidBank:
    """Parsed metadata and ART diphone index of a VOCALOID voicebank."""
    name: str
    ddi_path: str
    ddb_path: str
    diphones: Dict[Tuple[str, str], List[ArtTake]] = field(default_factory=dict)
    triphones: Dict[Tuple[str, str, str], List[ArtTake]] = field(default_factory=dict)
    phonemes: List[str] = field(default_factory=list)
    layers: List[PitchLayer] = field(default_factory=list)
    default_layer: str = ''


def cents_to_hz(cents: float) -> Optional[float]:
    """Converts VOCALOID pitch1 (cents relative to A4=440 Hz) to Hz, or None if unvoiced/invalid."""
    if not math.isfinite(cents) or cents < -3600.0 or cents > 2400.0 or abs(cents) < 1e-6:
        return None
    return 440.0 * (2.0 ** (cents / 1200.0))


def hz_to_note_label(hz: float) -> str:
    if hz <= 0.0:
        return ''
    midi = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
    note = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f'{note}{octave}'


def resolve_vocaloid_pair(source_path: str) -> Tuple[str, str, str]:
    """
    Resolves a user-provided .ddb file, .ddi file, or directory (up to depth 2)
    into (ddi_path, ddb_path, display_name).
    """
    p = Path(source_path)
    if not p.exists():
        raise ValueError(f'VOCALOID source path not found: {source_path}')

    if p.is_file():
        suf = p.suffix.lower()
        if suf == '.ddb':
            ddb = p
            ddi = p.with_suffix('.ddi')
            if not ddi.is_file():
                cands = sorted(p.parent.glob('*.ddi'))
                if len(cands) == 1:
                    ddi = cands[0]
                else:
                    raise ValueError(f'Matching .ddi file not found next to {p.name}')
            return str(ddi), str(ddb), ddb.stem
        if suf == '.ddi':
            ddi = p
            ddb = p.with_suffix('.ddb')
            if not ddb.is_file():
                cands = sorted(p.parent.glob('*.ddb'))
                if len(cands) == 1:
                    ddb = cands[0]
                else:
                    raise ValueError(f'Matching .ddb file not found next to {p.name}')
            return str(ddi), str(ddb), ddb.stem
        raise ValueError(f'Expected a .ddb/.ddi file or folder, got: {p.name}')

    # Directory search up to depth 2
    pairs: List[Tuple[Path, Path]] = []
    search_dirs = [p]
    for child in sorted(p.iterdir()):
        if child.is_dir():
            search_dirs.append(child)
            for grand in sorted(child.iterdir()):
                if grand.is_dir():
                    search_dirs.append(grand)
    for d in search_dirs:
        for ddb in sorted(d.glob('*.ddb')):
            ddi = ddb.with_suffix('.ddi')
            if ddi.is_file():
                pairs.append((ddi, ddb))
    if not pairs:
        raise ValueError(f'No matching .ddi + .ddb voicebank pair found in {source_path}')
    ddi, ddb = pairs[0]
    return str(ddi), str(ddb), ddb.stem


def _read_str(buf: io.BytesIO) -> str:
    raw_len = buf.read(4)
    if len(raw_len) < 4:
        raise ValueError('Unexpected EOF while reading DDI string length')
    n = int.from_bytes(raw_len, 'little')
    raw = buf.read(n)
    if len(raw) < n:
        raise ValueError('Unexpected EOF while reading DDI string body')
    return raw.decode('utf-8', errors='replace')


def _read_arr(buf: io.BytesIO) -> bytes:
    tag = buf.read(4)
    if tag != b'ARR ':
        raise ValueError(f'Expected ARR chunk in DDI, got {tag!r}')
    buf.read(4)  # usually 0 (Tonio exception)
    one = int.from_bytes(buf.read(8), 'little')
    if one != 1:
        raise ValueError(f'Unexpected ARR flag in DDI: {one}')
    return buf.read(4)


def _reverse_find(data: bytes, needle: bytes, offset: int) -> int:
    idx = data.rfind(needle, 0, max(0, offset))
    return idx


def _parse_art_block(buf: io.BytesIO, raw_bytes: bytes) -> dict:
    """Recursively parses an ART block into {'phoneme', 'artu', 'art'}."""
    art_data = {'phoneme': '', 'artu': {}, 'art': {}}
    buf.read(4)  # usually 0
    if int.from_bytes(buf.read(4), 'little') != 1 or int.from_bytes(buf.read(4), 'little') != 0:
        raise ValueError('Unexpected ART header flags in DDI')
    _art_idx = int.from_bytes(buf.read(4), 'little')
    artu_num = int.from_bytes(buf.read(4), 'little')

    for _ in range(artu_num):
        if int.from_bytes(buf.read(8), 'little') != 0:
            raise ValueError('Unexpected ART child prefix in DDI')
        block_type = buf.read(4)
        if block_type == b'ART ':
            sub = _parse_art_block(buf, raw_bytes)
            art_data['art'][sub['phoneme']] = sub
            continue
        if block_type != b'ARTu':
            raise ValueError(f'Expected ARTu or ART in DDI, got {block_type!r}')

        buf.read(4)  # 0 or Tonio
        buf.read(8)  # 0, 0
        _artu_idx = int.from_bytes(buf.read(4), 'little')
        flag = int.from_bytes(buf.read(8), 'little')
        if flag not in (0, 1):
            raise ValueError(f'Unexpected ARTu flag: {flag}')
        if buf.read(8) != b'\xFF' * 8:
            raise ValueError('Expected 0xFF*8 before ARTp count')
        artp_num = int.from_bytes(buf.read(4), 'little')

        takes: List[ArtTake] = []
        for _ in range(artp_num):
            buf.read(8)  # dev_artp_offset
            if buf.read(4) != b'ARTp':
                raise ValueError('Expected ARTp chunk in DDI')
            buf.read(4)  # 0
            buf.read(4)  # 0
            buf.read(4)  # 1
            buf.read(0x0A)  # unknown1
            pitch1, _pitch2, _u2, dynamics, _u3 = struct.unpack('<5f', buf.read(20))
            if int.from_bytes(buf.read(4), 'little') != 2:
                raise ValueError('Unexpected ARTp marker != 2')
            buf.read(8)  # artp_idx
            if buf.read(4) != b'EMPT':
                raise ValueError('Expected EMPT before SND in ARTp')
            buf.read(4)
            if _read_str(buf) != 'SND':
                raise ValueError('Expected SND label in ARTp')
            buf.read(8)  # unknown_snd + 0
            if buf.read(4) != b'EMPT':
                raise ValueError('Expected EMPT before EpR in ARTp')
            buf.read(4)
            if _read_str(buf) != 'EpR':
                raise ValueError('Expected EpR label in ARTp')

            loc = buf.tell()
            sr = 44100
            epr_num = 0
            # Handle both standard V3/V4 layout and Tonio/V2 4-byte padded EpR count
            parsed_epr = False
            for skip_prefix in (0, 4):
                buf.seek(loc + skip_prefix)
                cand_num = int.from_bytes(buf.read(4), 'little')
                if cand_num > 50000:
                    continue
                buf.seek(loc + skip_prefix + 4 + cand_num * 8)
                sr_bytes = buf.read(4)
                ch_bytes = buf.read(2)
                if len(sr_bytes) == 4 and len(ch_bytes) == 2:
                    cand_sr = int.from_bytes(sr_bytes, 'little')
                    cand_ch = int.from_bytes(ch_bytes, 'little')
                    if cand_sr in (44100, 48000, 22050) and cand_ch in (1, 2):
                        sr = cand_sr
                        epr_num = cand_num
                        parsed_epr = True
                        break
            if not parsed_epr:
                raise ValueError('Could not locate sample-rate marker after EpR list in ARTp')

            _snd_ident = int.from_bytes(buf.read(4), 'little')
            snd_offset = int.from_bytes(buf.read(8), 'little')
            snd_offset2 = int.from_bytes(buf.read(8), 'little')

            # Skip trailing metadata up to 'default' string (4-byte len prefix + b'default')
            cur = buf.tell()
            def_pos = raw_bytes.find(b'\x07\x00\x00\x00default', cur)
            if def_pos < 0:
                raise ValueError('Could not locate "default" terminator in ARTp')
            buf.seek(def_pos + 11)

            chunk_offset = max(0, snd_offset - 0x12)
            cutoff_bytes = max(0, snd_offset2 - snd_offset) if snd_offset2 > snd_offset else 0
            takes.append(ArtTake(
                chunk_offset=chunk_offset,
                cutoff_bytes=cutoff_bytes,
                epr_frames=epr_num,
                pitch_cents=pitch1,
                pitch_hz=cents_to_hz(pitch1),
                dynamics=dynamics,
                sample_rate=sr,
            ))

        phoneme = _read_str(buf)
        art_data['artu'][phoneme] = takes

    art_data['phoneme'] = _read_str(buf)
    return art_data


def _detect_pitch_layers(diphones: Dict[Tuple[str, str], List[ArtTake]]) -> Tuple[List[PitchLayer], str]:
    """
    Clusters multi-take diphone pitches into distinct pitch layers (separated by >= 1.5 semitones).
    Defaults to the layer closest to natural speech (preferring ~235 Hz for female / ~145 Hz for male).
    """
    # Group voiced takes by their pitch rank within multi-take diphones (immune to single-take outliers)
    buckets: Dict[int, List[Tuple[float, float, float]]] = {}
    for takes in diphones.values():
        voiced = sorted([t for t in takes if t.pitch_hz is not None], key=lambda t: t.pitch_cents)
        if len(voiced) >= 2:
            for idx, t in enumerate(voiced):
                buckets.setdefault(idx, []).append((69.0 + t.pitch_cents / 100.0, t.pitch_hz, t.pitch_cents))

    clusters = [b for b in buckets.values() if len(b) >= 30]
    if clusters:
        max_n = max(len(c) for c in clusters)
        clusters = [c for c in clusters if len(c) >= max(30, max_n // 3)]
    if len(clusters) < 2:
        return [], ''
    meds = [float(np.median([x[0] for x in c])) for c in clusters]
    if max(meds) - min(meds) < 1.5:
        return [], ''

    layers: List[PitchLayer] = []
    used_labels: Dict[str, int] = {}
    for c in clusters:
        med_hz = float(np.median([x[1] for x in c]))
        med_cents = float(np.median([x[2] for x in c]))
        lbl = hz_to_note_label(med_hz) or f'{int(round(med_hz))}Hz'
        if lbl in used_labels:
            used_labels[lbl] += 1
            lbl = f'{lbl}_{used_labels[lbl]}'
        else:
            used_labels[lbl] = 1
        layers.append(PitchLayer(label=lbl, median_hz=round(med_hz, 1), median_cents=round(med_cents, 1), count=len(c)))

    layers.sort(key=lambda l: l.median_hz)
    if len(layers) < 2:
        return [], ''

    # For speech TTS, prefer the layer closest to natural speaking register
    # (for female banks >200 Hz, lower speaking note ~230-270 Hz sounds far more natural than singing F4/G4)
    target_speech_hz = 235.0 if layers[0].median_hz >= 190.0 else 145.0
    best = min(layers, key=lambda l: abs(math.log2(l.median_hz / target_speech_hz)))
    return layers, best.label


def resolve_take_snd(ddb_file: BinaryIO, take: ArtTake) -> Tuple[int, int]:
    """
    Resolves (real_snd_chunk_offset, effective_cutoff_bytes) for both:
      - VOCALOID4 DDI: chunk_offset points directly to 'SND ' and take.cutoff_bytes is payload offset.
      - VOCALOID2/V3 DDI (e.g. Miku V3 Dark/Light): snd_offset points directly inside the 'SND ' PCM
        payload (typically +0x800 bytes after PCM start), so 'SND ' precedes chunk_offset.
    """
    raw_off = take.chunk_offset
    # 1. VOCALOID4 fast path: 'SND ' right at raw_off
    ddb_file.seek(raw_off)
    hdr = ddb_file.read(18)
    if len(hdr) == 18 and hdr[:4] == b'SND ':
        chunk_size = struct.unpack('<I', hdr[4:8])[0]
        pcm_bytes = max(0, chunk_size - 18)
        eff_cut = take.cutoff_bytes if 0 <= take.cutoff_bytes < pcm_bytes else 0
        return raw_off, eff_cut

    # 2. VOCALOID3 fast path: 'SND ' exactly 0x800 bytes earlier (standard 2048-byte pre-roll)
    if raw_off >= 0x800:
        cand = raw_off - 0x800
        ddb_file.seek(cand)
        hdr2 = ddb_file.read(18)
        if len(hdr2) == 18 and hdr2[:4] == b'SND ':
            chunk_size = struct.unpack('<I', hdr2[4:8])[0]
            if cand + 18 <= raw_off + 18 < cand + chunk_size:
                return cand, 0x800

    # 3. General VOCALOID2/V3 fallback: reverse scan up to 256 KB for enclosing 'SND ' header
    back = min(raw_off, 256 * 1024)
    if back > 0:
        ddb_file.seek(raw_off - back)
        buf = ddb_file.read(back + 4)
        pos = buf.rfind(b'SND ')
        while pos >= 0:
            cand = (raw_off - back) + pos
            ddb_file.seek(cand)
            hdr3 = ddb_file.read(18)
            if len(hdr3) == 18 and hdr3[:4] == b'SND ':
                chunk_size = struct.unpack('<I', hdr3[4:8])[0]
                sr = struct.unpack('<I', hdr3[8:12])[0]
                ch = struct.unpack('<H', hdr3[12:14])[0]
                if (sr in (11025, 22050, 44100, 48000) and ch in (1, 2)
                        and cand + 18 <= raw_off + 18 < cand + chunk_size):
                    return cand, (raw_off - cand)
            pos = buf.rfind(b'SND ', 0, pos)

    raise ValueError(f"Expected plain 'SND ' chunk at 0x{raw_off:x}; file may be encrypted or corrupt")


def read_snd_chunk(ddb_file: BinaryIO, chunk_offset: int) -> Tuple[np.ndarray, int]:
    """Reads a single unencrypted 'SND ' PCM chunk at chunk_offset from an open .ddb file."""
    ddb_file.seek(chunk_offset)
    hdr = ddb_file.read(18)
    if len(hdr) < 18 or hdr[:4] != b'SND ':
        raise ValueError(f"Expected plain 'SND ' chunk at 0x{chunk_offset:x}; file may be encrypted or corrupt")
    chunk_size = struct.unpack('<I', hdr[4:8])[0]
    sr = struct.unpack('<I', hdr[8:12])[0]
    ch = struct.unpack('<H', hdr[12:14])[0]
    if chunk_size < 20 or sr not in (11025, 22050, 44100, 48000) or ch not in (1, 2):
        raise ValueError(f"Invalid 'SND ' header at 0x{chunk_offset:x} (size={chunk_size}, sr={sr}, ch={ch})")
    if (chunk_size - 18) % (2 * ch) or chunk_offset + chunk_size > ddb_file.seek(0, 2):
        raise ValueError(f'Truncated or misaligned PCM chunk at {chunk_offset}')
    ddb_file.seek(chunk_offset + 18)
    raw = ddb_file.read(chunk_size - 18)
    if len(raw) != chunk_size - 18:
        raise ValueError('Incomplete PCM data')
    arr = np.frombuffer(raw[:len(raw) - (len(raw) % 2)], dtype='<i2').astype(np.float32) / 32768.0
    if ch == 2:
        arr = arr.reshape(-1, 2).mean(axis=1)
    return arr, sr


def read_take_audio(ddb_file: BinaryIO, take: ArtTake) -> Tuple[np.ndarray, int, int]:
    """Reads PCM audio and returns (pcm_float32, sample_rate, mono_cutoff_bytes) for V2/V3/V4."""
    real_off, eff_cut = resolve_take_snd(ddb_file, take)
    arr, sr = read_snd_chunk(ddb_file, real_off)
    # Offsets in the DDB payload count bytes across all channels.
    ddb_file.seek(real_off + 12)
    channels = struct.unpack('<H', ddb_file.read(2))[0]
    return arr, sr, eff_cut // channels  # equivalent mono PCM16 byte offset


def load_vocaloid_bank(source_path: str, *, verify_ddb: bool = True) -> VocaloidBank:
    """
    Loads a VOCALOID .ddi + .ddb voicebank index (fast, metadata-only; reads 1-3 SND
    headers from .ddb to confirm the archive is unencrypted plain PCM).
    """
    ddi_path, ddb_path, name = resolve_vocaloid_pair(source_path)
    with open(ddi_path, 'rb') as f:
        ddi_bytes = f.read()

    art_pos = ddi_bytes.find(b'\x00' * 8 + b'ART ')
    if art_pos < 0:
        art_pos = ddi_bytes.find(b'\xFF' * 8 + b'ART ')
    if art_pos < 0:
        raise ValueError(f'No ART articulation table found in {os.path.basename(ddi_path)}')

    arr_pos = _reverse_find(ddi_bytes, b'ARR ', art_pos)
    if arr_pos < 8:
        raise ValueError(f'Malformed ART table header in {os.path.basename(ddi_path)}')

    buf = io.BytesIO(ddi_bytes)
    buf.seek(arr_pos - 8)
    buf.read(8)
    _read_arr(buf)

    diphones: Dict[Tuple[str, str], List[ArtTake]] = {}
    triphones: Dict[Tuple[str, str, str], List[ArtTake]] = {}
    phoneme_set = set()

    while True:
        prefix = buf.read(8)
        if prefix not in (b'\x00' * 8, b'\xFF' * 8):
            buf.seek(buf.tell() - 8)
            end_tag = _read_str(buf)
            if end_tag != 'articulation':
                raise ValueError(f'Unexpected ART section terminator: {end_tag!r}')
            break
        if buf.read(4) != b'ART ':
            raise ValueError('Expected ART block inside articulation table')
        block = _parse_art_block(buf, ddi_bytes)
        p1 = block['phoneme']
        for p2, takes in block['artu'].items():
            phoneme_set.add(p1)
            phoneme_set.add(p2)
            diphones[(p1, p2)] = takes
        for p2, sub in block['art'].items():
            for p3, takes in sub['artu'].items():
                triphones[(p1, p2, p3)] = takes

    if not diphones:
        raise ValueError(f'No ART diphones parsed from {os.path.basename(ddi_path)}')

    # Verify .ddb actually has plain unencrypted 'SND ' PCM chunks (supports both V2/V3 and V4 offsets)
    if verify_ddb:
        with open(ddb_path, 'rb') as f:
            # A corrupt first take must not prevent fallback during conversion.
            import itertools
            for take in itertools.islice(itertools.chain.from_iterable(diphones.values()), 32):
                try:
                    arr, sr, _ = read_take_audio(f, take)
                except (ValueError, OSError, OverflowError):
                    continue
                if len(arr) and sr > 0:
                    break
            else:
                raise ValueError(f'No readable plain SND chunk in first 32 takes of {os.path.basename(ddb_path)}')

    layers, default_layer = _detect_pitch_layers(diphones)
    return VocaloidBank(
        name=name,
        ddi_path=ddi_path,
        ddb_path=ddb_path,
        diphones=diphones,
        triphones=triphones,
        phonemes=sorted(phoneme_set),
        layers=layers,
        default_layer=default_layer,
    )


def inspect_vocaloid_bank(source_path: str) -> dict:
    """Fast metadata summary for CLI & GUI."""
    bank = load_vocaloid_bank(source_path, verify_ddb=True)
    return {
        'name': bank.name,
        'ddi_path': bank.ddi_path,
        'ddb_path': bank.ddb_path,
        'kind': 'VOCALOID (ART)',
        'total_diphones': len(bank.diphones),
        'total_triphones': len(bank.triphones),
        'phoneme_count': len(bank.phonemes),
        'layers': [l.label for l in bank.layers],
        'layer_details': [(l.label, l.median_hz, l.count) for l in bank.layers],
        'default_layer': bank.default_layer,
    }


def select_take_for_layer(takes: List[ArtTake], target_hz: Optional[float]) -> ArtTake:
    """Selects the best ArtTake matching target_hz (or lowest speaking pitch if multiple)."""
    if len(takes) == 1:
        return takes[0]
    voiced = [t for t in takes if t.pitch_hz is not None]
    if not voiced:
        return takes[0]
    if target_hz is not None and target_hz > 0.0:
        return min(voiced, key=lambda t: abs(math.log2(t.pitch_hz / target_hz)))
    return min(voiced, key=lambda t: t.pitch_hz)
