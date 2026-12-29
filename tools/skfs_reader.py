#!/usr/bin/env python3
"""
Rozmovlyalka Stress Dictionary (skfs) Inspector
Parses skf, wif, wlf files into readable words with stress annotations.
"""

import os
import sys
import struct
import argparse
import json

def load_skfs(skfs_dir):
    skf_path = os.path.join(skfs_dir, 'skf')
    wif_path = os.path.join(skfs_dir, 'wif')
    wlf_path = os.path.join(skfs_dir, 'wlf')

    with open(skf_path, 'rb') as f:
        skf = f.read()
    with open(wif_path, 'rb') as f:
        wif = struct.unpack(f'<{len(f.read())//4}i', f.seek(0) or f.read())
    with open(wlf_path, 'rb') as f:
        wlf = list(f.read())

    entries = []
    for i in range(len(wif)):
        off = wif[i]
        length = wlf[i]
        raw = skf[off:off+length]
        text = raw.decode('cp1251', errors='replace')
        
        # Word text and stress digit
        stress_digit = None
        word = text
        if text and text[-1].isdigit():
            stress_digit = int(text[-1])
            word = text[:-1]

        entries.append({
            'index': i,
            'word': word,
            'stress_syllable': stress_digit,
            'raw': text,
            'offset': off,
            'length': length
        })

    return entries

def main():
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Rozmovlyalka skfs stress dictionary reader")
    parser.add_argument('--dir', default=os.path.join(os.path.dirname(__file__), '..', 'original', 'skfs'))
    parser.add_argument('--search', help="Search for word prefix or pattern")
    parser.add_argument('--dump-json', help="Export all entries to a JSON file")
    parser.add_argument('--limit', type=int, default=20, help="Number of items to print")
    args = parser.parse_args()

    entries = load_skfs(args.dir)
    print(f"Total entries loaded: {len(entries)}")

    if args.dump_json:
        with open(args.dump_json, 'w', encoding='utf-8') as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
        print(f"Exported to {args.dump_json}")
        return

    if args.search:
        results = [e for e in entries if args.search.lower() in e['word'].lower()]
        print(f"Found {len(results)} matches for '{args.search}':")
        for e in results[:args.limit]:
            print(f"  #{e['index']:4d}: {e['word']} (stress: {e['stress_syllable']})")
    else:
        print(f"First {args.limit} entries:")
        for e in entries[:args.limit]:
            if e['word']:
                print(f"  #{e['index']:4d}: {e['word']} (stress: {e['stress_syllable']})")

if __name__ == '__main__':
    main()
