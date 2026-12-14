"""Opt-in Windows CPU selection for a dedicated ranker process only."""

from __future__ import annotations

import ctypes
import os
import struct


def fast_core_mask(rows, allowed):
    """One available logical processor on each high-performance physical core."""
    if not rows or any(group for group, *_ in rows):
        return 0
    classes = {eff for _, _, _, eff, _ in rows}
    if len(classes) < 2:
        return 0
    cores = {}
    for _, logical, core, eff, flags in rows:
        if eff != max(classes) or not (allowed & (1 << logical)):
            continue
        # A CPU allocated to another process is not ours to select.
        if (flags & 2) and not (flags & 4):
            continue
        cores.setdefault(core, logical)
    if len(cores) < 4:
        return 0
    return sum(1 << logical for logical in cores.values())


def use_fast_cores():
    """Return selected core count, or zero without changing unsupported systems."""
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return 0
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    proc = ctypes.c_void_p(-1)
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not k.GetProcessAffinityMask(proc, ctypes.byref(mask), ctypes.byref(system)):
        return 0
    size = ctypes.c_uint32()
    k.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), proc, 0)
    if not size.value:
        return 0
    buf = ctypes.create_string_buffer(size.value)
    if not k.GetSystemCpuSetInformation(buf, size, ctypes.byref(size), proc, 0):
        return 0
    offset = 0
    rows = []
    while offset < size.value:
        if size.value - offset < 8:
            return 0
        n, kind = struct.unpack_from("<II", buf, offset)
        if n < 8 or offset + n > size.value:
            return 0
        if kind == 0 and n >= 20:
            group, logical, core, _, _, eff, flags = struct.unpack_from(
                "<H6B", buf, offset + 12
            )
            rows.append((group, logical, core, eff, flags))
        offset += n
    chosen = fast_core_mask(rows, mask.value)
    if chosen and k.SetProcessAffinityMask(proc, ctypes.c_size_t(chosen)):
        return chosen.bit_count()
    return 0
