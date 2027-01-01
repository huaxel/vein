#!/usr/bin/env python3
"""Write a minimal ELF64 object carrying an NT_AMDGPU_METADATA note.

The verifier parses real .hsaco files through this same path; these fixtures let
the static resource gate be tested on hosts without a ROCm toolchain.
"""

import struct
import sys

PT_NOTE = 4
NT_AMDGPU_METADATA = 32


def _mp(obj):
    """Encode the msgpack subset the metadata uses (maps, arrays, str, int)."""
    if isinstance(obj, dict):
        out = bytes([0x80 | len(obj)]) if len(obj) < 16 else b"\xde" + struct.pack(">H", len(obj))
        for k, v in obj.items():
            out += _mp(str(k)) + _mp(v)
        return out
    if isinstance(obj, (list, tuple)):
        out = bytes([0x90 | len(obj)]) if len(obj) < 16 else b"\xdc" + struct.pack(">H", len(obj))
        for v in obj:
            out += _mp(v)
        return out
    if isinstance(obj, str):
        data = obj.encode()
        if len(data) < 32:
            return bytes([0xA0 | len(data)]) + data
        return b"\xd9" + struct.pack(">B", len(data)) + data
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int):
        if 0 <= obj < 128:
            return bytes([obj])
        if obj >= 0:
            return b"\xce" + struct.pack(">I", obj)
        return b"\xd2" + struct.pack(">i", obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    raise TypeError(type(obj))


def kernel_metadata(name, vgprs=64, sgprs=32, lds=0, private_bytes=0,
                    vgpr_spills=0, sgpr_spills=0):
    return {
        "amdhsa.version": [1, 0],
        "amdhsa.kernels": [
            {
                ".name": name,
                ".symbol": name + "@kd",
                ".kind": 0,
                ".vgpr_count": vgprs,
                ".sgpr_count": sgprs,
                ".vgpr_spill_count": vgpr_spills,
                ".sgpr_spill_count": sgpr_spills,
                ".group_segment_fixed_size": lds,
                ".private_segment_fixed_size": private_bytes,
            }
        ],
    }


def build(path, meta):
    desc = _mp(meta)
    name = b"AMDGPU\x00"
    name_pad = name + b"\x00" * ((4 - len(name) % 4) % 4)
    desc_pad = desc + b"\x00" * ((4 - len(desc) % 4) % 4)
    note = struct.pack("<III", len(name), len(desc), NT_AMDGPU_METADATA) + name_pad + desc_pad
    phoff = 64
    phentsize = 56
    phnum = 1
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    ehdr = ident + struct.pack(
        "<HHIQQQIHHHHHH",
        1,        # e_type  ET_REL
        224,      # e_machine EM_AMDGPU
        1,        # e_version
        0,        # e_entry
        phoff,    # e_phoff
        0,        # e_shoff
        0,        # e_flags
        64,       # e_ehsize
        phentsize,
        phnum,
        64, 0, 0,
    )
    assert len(ehdr) == 64, len(ehdr)
    note_off = phoff + phentsize * phnum
    phdr = struct.pack(
        "<IIQQQQQQ",
        PT_NOTE,
        4,          # p_flags PF_R
        note_off,   # p_offset
        0, 0,
        len(note),  # p_filesz
        len(note),  # p_memsz
        4,          # p_align
    )
    with open(path, "wb") as f:
        f.write(ehdr + phdr + note)


if __name__ == "__main__":
    import json

    if len(sys.argv) != 3:
        print("usage: make_hsaco.py OUT_PATH KERNEL_NAME", file=sys.stderr)
        sys.exit(2)
    build(sys.argv[1], kernel_metadata(sys.argv[2]))
    print(json.dumps({"wrote": sys.argv[1], "kernel": sys.argv[2]}))
