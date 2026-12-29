#!/usr/bin/env python3
"""
Rozmovlyalka Voice Diphone Extractor
Analyzes and extracts diphones from snf1, snf2, snf3 voice soundfonts.
Format: 11025 Hz, 8-bit unsigned mono PCM with pitch mark headers.
"""

import os
import sys
import struct
import wave
import argparse

VOICE_NAMES = {
    'snf1': 'Анатоль (snf1)',
    'snf2': 'Стьопа (snf2)',
    'snf3': 'Руся (snf3)',
}

def load_voice(voice_dir):
    ip_path = os.path.join(voice_dir, 'ip2f')
    lp_path = os.path.join(voice_dir, 'lp2f')
    sd_path = os.path.join(voice_dir, 'Sd2f')

    if not all(os.path.exists(p) for p in [ip_path, lp_path, sd_path]):
        raise FileNotFoundError(f"Missing voice files in {voice_dir}")

    with open(ip_path, 'rb') as f:
        ip = struct.unpack('<1764i', f.read())
    with open(lp_path, 'rb') as f:
        lp = struct.unpack('<1764i', f.read())
    with open(sd_path, 'rb') as f:
        sd = f.read()

    return ip, lp, sd

def extract_diphone_pcm(sd_data, offset, length):
    """
    Extracts raw audio samples from a diphone slice in Sd2f,
    stripping the pitch-mark metadata header.
    Header format:
      byte 0: audio offset (hdr_len)
      byte 1: pitch marks count
      bytes 2..hdr_len-1: pitch mark offsets
      bytes hdr_len..: unsigned 8-bit PCM samples
    """
    chunk = sd_data[offset:offset+length]
    if len(chunk) < 2:
        return b'', 0, []
    
    hdr_len = chunk[0]
    pitch_marks_count = chunk[1]
    pitch_marks = list(chunk[2:hdr_len])
    pcm = chunk[hdr_len:]
    return pcm, hdr_len, pitch_marks

def save_wav(output_path, pcm_bytes, sample_rate=11025):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with wave.open(output_path, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1) # 8-bit unsigned
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_bytes)

def main():
    parser = argparse.ArgumentParser(description="Rozmovlyalka Diphone Tool")
    parser.add_argument('--voice', default='snf1', choices=['snf1', 'snf2', 'snf3'], help="Voice folder name")
    parser.add_argument('--base-dir', default=os.path.join(os.path.dirname(__file__), '..', 'original'), help="Path to original data")
    parser.add_argument('--stats', action='store_true', help="Print voice statistics")
    parser.add_argument('--extract-all', action='store_true', help="Extract all diphones to WAV files")
    parser.add_argument('--out-dir', default=os.path.join(os.path.dirname(__file__), '..', 'extracted_diphones'), help="Output folder for extracted WAVs")
    args = parser.parse_args()

    voice_dir = os.path.join(args.base_dir, args.voice)
    print(f"Loading voice {VOICE_NAMES.get(args.voice, args.voice)} from: {voice_dir}")
    ip, lp, sd = load_voice(voice_dir)

    valid_indices = [i for i in range(1764) if ip[i] != -1 and lp[i] > 0]
    print(f"Total diphones available: {len(valid_indices)} / 1764")

    if args.stats or not args.extract_all:
        total_audio_bytes = 0
        total_hdr_bytes = 0
        for idx in valid_indices:
            pcm, hdr_len, _ = extract_diphone_pcm(sd, ip[idx], lp[idx])
            total_audio_bytes += len(pcm)
            total_hdr_bytes += hdr_len
        duration_sec = total_audio_bytes / 11025.0
        print(f"Total audio data: {total_audio_bytes:,} bytes (~{duration_sec:.2f} seconds)")
        print(f"Header/Pitch metadata: {total_hdr_bytes:,} bytes")

    if args.extract_all:
        target_dir = os.path.join(args.out_dir, args.voice)
        print(f"Extracting {len(valid_indices)} WAV files to {target_dir}...")
        for idx in valid_indices:
            pcm, _, _ = extract_diphone_pcm(sd, ip[idx], lp[idx])
            p1 = idx // 42
            p2 = idx % 42
            filename = f"diphone_{idx:04d}_p{p1:02d}_p{p2:02d}.wav"
            save_wav(os.path.join(target_dir, filename), pcm)
        print("Done!")

if __name__ == '__main__':
    main()
