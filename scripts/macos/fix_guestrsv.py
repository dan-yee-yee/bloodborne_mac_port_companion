#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 dan-yee-yee
# SPDX-License-Identifier: GPL-2.0-or-later
"""Repair bbgpu-host-macos27 after linking with the old Apple ld (CLT ld-1167, Apr 2025).

Two ld bugs when the guest-range segment is pinned with -segaddr:
  1. __PAGEZERO is written as vmaddr=0x100000000 vmsize=0 (kernel: EBADMACHO "Malformed Mach-o file").
  2. __GUESTRSV vmsize / __rsv size are truncated to 32 bits (0x8C00000000 -> 0).
Fix: rewrite those load-command fields, move __LINKEDIT behind the segment, re-sign ad hoc.
Usage: fix_guestrsv.py <binary> [size_hex]   (default size 0x8C00000000 = GUEST_MAX - GUEST_MIN)
"""
import struct, subprocess, sys

LC_SEGMENT_64 = 0x19
path = sys.argv[1]
size = int(sys.argv[2], 16) if len(sys.argv) > 2 else 0x8C00000000
PAGE = 0x4000

data = bytearray(open(path, "rb").read())
magic, cputype, _, _, ncmds, sizeofcmds = struct.unpack_from("<IiiIII", data, 0)
assert magic == 0xFEEDFACF, "not a thin 64-bit Mach-O"
off = 32
guest_vmaddr = None
for _ in range(ncmds):
    cmd, cmdsize = struct.unpack_from("<II", data, off)
    if cmd == LC_SEGMENT_64:
        segname = bytes(data[off + 8:off + 24]).rstrip(b"\0").decode()
        vmaddr, vmsize = struct.unpack_from("<QQ", data, off + 24)
        if segname == "__PAGEZERO":
            struct.pack_into("<QQ", data, off + 24, 0, 0x100000000)
        elif segname == "__GUESTRSV":
            guest_vmaddr = vmaddr
            struct.pack_into("<Q", data, off + 32, size)  # segment vmsize
            nsects = struct.unpack_from("<I", data, off + 64)[0]
            for s in range(nsects):  # section_64 header: sectname[16] segname[16] addr size ...
                so = off + 72 + s * 80
                struct.pack_into("<Q", data, so + 40, size)
        elif segname == "__LINKEDIT":
            linkedit_off = off
    off += cmdsize
assert guest_vmaddr is not None, "no __GUESTRSV segment"
struct.pack_into("<Q", data, linkedit_off + 24, guest_vmaddr + size)  # __LINKEDIT follows the segment
open(path, "wb").write(data)
subprocess.run(["codesign", "-f", "-s", "-", path], check=True, stderr=subprocess.DEVNULL)
print(f"fixed {path}: __PAGEZERO restored, __GUESTRSV size 0x{size:X}, re-signed")
