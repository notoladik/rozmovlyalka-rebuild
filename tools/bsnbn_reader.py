#!/usr/bin/env python3
"""
Rozmovlyalka BSNbn (Root & Inflection Dictionary) Inspector
Decodes the 19MB morphological database using the internal alphabet.
"""

import os
import sys
import argparse

# Alphabet table extracted from Rozm.exe at 0x6d495 (56 characters)
ALPHABET = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя'\\- 0123456789:;<=>?@#$"

def read_bsnbn(path, max_bytes=100000):
    with open(path, 'rb') as f:
        data = f.read(max_bytes)

    # Convert bytes using alphabet
    chars = []
    for b in data:
        if b < len(ALPHABET):
            chars.append(ALPHABET[b])
        else:
            chars.append(f"[{b}]")
    return "".join(chars)

def main():
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Rozmovlyalka BSNbn Reader")
    parser.add_argument('--path', default=os.path.join(os.path.dirname(__file__), '..', 'original', 'BSNbn'))
    parser.add_argument('--bytes', type=int, default=1000, help="Number of bytes to decode")
    parser.add_argument('--offset', type=int, default=0, help="Byte offset into file")
    args = parser.parse_args()

    with open(args.path, 'rb') as f:
        f.seek(args.offset)
        data = f.read(args.bytes)

    decoded = []
    for b in data:
        if b < len(ALPHABET):
            decoded.append(ALPHABET[b])
        else:
            decoded.append(f"[{b}]")

    text = "".join(decoded)
    print(f"Decoded {len(data)} bytes from offset {args.offset}:")
    print("-" * 60)
    print(text[:1000])

if __name__ == '__main__':
    main()
