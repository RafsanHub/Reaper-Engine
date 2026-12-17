#!/usr/bin/env python3
"""
Converts reaper.rnue (V2 RNU2: 3,212,324 bytes OR V1 Legacy: 789,506 bytes)
into src/embedded_net.h for standalone Windows EXE & Android OEX APK builds.
"""
import sys
from pathlib import Path

V1_SIZE = (768 * 512 + 512 + 2 * 512 + 1) * 2
V2_SIZE = 20 + (4 * 768 * 512 + 512 + 4 * 768 * 8 + 8 * 2 * 512 + 8) * 2

net_path = Path("reaper.rnue")
out_path = Path("src/embedded_net.h")

if not net_path.exists():
    print("[embed_net] No reaper.rnue in repo root -> building without embedded net.")
    sys.exit(0)

data = net_path.read_bytes()
is_v2 = (len(data) == V2_SIZE and data[:4] == b"RNU2")
is_v1 = (len(data) == V1_SIZE)

if not (is_v2 or is_v1):
    print(f"[embed_net] Warning: reaper.rnue size {len(data):,} != V2({V2_SIZE:,}) or V1({V1_SIZE:,}), skipping embed.")
    sys.exit(0)

ver = "V2 (RNU2 King-Bucket+8OB+PSQT)" if is_v2 else "V1 (Legacy)"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <cstddef>\n#include <cstdint>\n\n")
    f.write(f"static constexpr size_t REAPER_EMBEDDED_NET_SIZE = {len(data)};\n")
    f.write("alignas(64) static const uint8_t REAPER_EMBEDDED_NET_DATA[] = {\n")
    for i in range(0, len(data), 32):
        chunk = ",".join(str(b) for b in data[i:i+32])
        f.write("  " + chunk + ",\n")
    f.write("};\n")

print(f"[embed_net] Embedded {ver} {net_path} ({len(data):,} bytes) -> {out_path}")
