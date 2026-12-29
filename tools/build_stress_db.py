#!/usr/bin/env python3
"""
Builds compact compressed bilingual stress database (`stress_db.zlib`) from:
  1. D:\странные проекты\DIGALO NIKOLAI\Elan\exc_rus.txt (Russian 94k+ forms)
  2. original/skfs (Ukrainian 2.7k+ exception dictionary)

Output binary/zlib format (JSON-free UTF-8 compact lines for fastest load):
  Section RUS:  word<TAB>vowel_idx
  Section SKFS: word<TAB>syllable_idx (0=unstressed, 1..N=stressed syllable)
"""

import os
import re
import sys
import struct
import zlib

EXC_RUS_PATH = r"D:\странные проекты\DIGALO NIKOLAI\Elan\exc_rus.txt"
SKFS_DIR = os.path.join(os.path.dirname(__file__), "..", "original", "skfs")
OUT_PATH = os.path.join(os.path.dirname(__file__), "stress_db.zlib")

VOWELS_RU = set("аеёиоуыэюя")

def build_db(exc_rus_path=EXC_RUS_PATH, skfs_dir=SKFS_DIR, out_path=OUT_PATH):
    rus_map = {}
    yo_map = {}

    if os.path.exists(exc_rus_path):
        with open(exc_rus_path, "r", encoding="cp1251", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("//") or ":" not in line:
                    continue
                left, right = line.split(":", 1)
                key = left.strip().lower()
                if not key or " " in key:
                    continue
                m = re.search(r"<([^>]+)>", right)
                if not m:
                    continue
                val = m.group(1).lower()
                if "##" in val:
                    continue
                plain_val = val.replace("<", "")
                if plain_val.replace("ё", "е") != key.replace("ё", "е"):
                    continue

                # If exc_rus restores 'ё' in place of 'е'
                if "ё" in plain_val and len(plain_val) == len(key):
                    yo_idxs = [str(idx) for idx, ch in enumerate(plain_val) if ch == "ё"]
                    if yo_idxs:
                        yo_map[key] = ",".join(yo_idxs)

                pos = val.find("<")
                if pos > 0:
                    v_idx = sum(1 for c in val[:pos] if c in VOWELS_RU) - 1
                    if v_idx >= 0:
                        rus_map[key] = v_idx
                elif "ё" in plain_val:
                    v_idx = plain_val.rfind("ё")
                    v_ord = sum(1 for c in plain_val[:v_idx + 1] if c in VOWELS_RU) - 1
                    if v_ord >= 0:
                        rus_map[key] = v_ord

    skfs_map = {}
    skf_p = os.path.join(skfs_dir, "skf")
    wif_p = os.path.join(skfs_dir, "wif")
    wlf_p = os.path.join(skfs_dir, "wlf")
    if os.path.exists(skf_p) and os.path.exists(wif_p) and os.path.exists(wlf_p):
        with open(skf_p, "rb") as f:
            skf = f.read()
        with open(wif_p, "rb") as f:
            raw_wif = f.read()
            wif = struct.unpack(f"<{len(raw_wif)//4}i", raw_wif)
        with open(wlf_p, "rb") as f:
            wlf = list(f.read())

        for i in range(len(wif)):
            raw = skf[wif[i] : wif[i] + wlf[i]]
            txt = raw.decode("cp1251", errors="replace")
            if txt and txt[-1].isdigit():
                syl_idx = int(txt[-1])
                word = txt[:-1].lower()
                if word:
                    skfs_map[word] = syl_idx

    lines = []
    for k in sorted(rus_map.keys()):
        lines.append(f"R\t{k}\t{rus_map[k]}")
    for k in sorted(yo_map.keys()):
        lines.append(f"Y\t{k}\t{yo_map[k]}")
    for k in sorted(skfs_map.keys()):
        lines.append(f"U\t{k}\t{skfs_map[k]}")

    payload = "\n".join(lines).encode("utf-8")
    compressed = zlib.compress(payload, level=9)
    with open(out_path, "wb") as f:
        f.write(compressed)

    print(f"Russian entries:   {len(rus_map):,}")
    print(f"Ukrainian (skfs):  {len(skfs_map):,}")
    print(f"Raw payload:       {len(payload):,} bytes")
    print(f"Compressed output: {out_path} ({len(compressed):,} bytes)")

if __name__ == "__main__":
    if sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    build_db()
