#!/usr/bin/env python3
"""
Rozmovlyalka Disassembly Helper
Uses Capstone to disassemble routines in Rozm.exe with VA mapping.
"""

import os
import sys
import argparse
import capstone

PE_IMAGE_BASE = 0x400000
RAW_CODE_OFFSET = 0x400
VA_CODE_BASE = 0x401000

def va_to_raw(va):
    return va - VA_CODE_BASE + RAW_CODE_OFFSET

def raw_to_va(raw):
    return raw - RAW_CODE_OFFSET + VA_CODE_BASE

def disassemble(exe_data, va_start, length=200):
    raw_start = va_to_raw(va_start)
    if raw_start < 0 or raw_start + length > len(exe_data):
        print(f"Error: VA {hex(va_start)} (raw {hex(raw_start)}) out of bounds")
        return

    code = exe_data[raw_start:raw_start+length]
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32)
    for i in md.disasm(code, va_start):
        print(f"{hex(i.address)}:\t{i.mnemonic:<8}\t{i.op_str}")

def main():
    parser = argparse.ArgumentParser(description="Disassemble Rozm.exe functions")
    parser.add_argument('--exe', default=os.path.join(os.path.dirname(__file__), '..', 'original', 'Rozm.exe'))
    parser.add_argument('--va', type=lambda x: int(x, 16), default=0x4678b4, help="Virtual Address in hex (e.g. 0x4678b4)")
    parser.add_argument('--len', type=int, default=120, help="Number of bytes to disassemble")
    args = parser.parse_args()

    with open(args.exe, 'rb') as f:
        exe_data = f.read()

    print(f"Disassembling at VA {hex(args.va)} (raw {hex(va_to_raw(args.va))}):")
    print("-" * 50)
    disassemble(exe_data, args.va, args.len)

if __name__ == '__main__':
    main()
