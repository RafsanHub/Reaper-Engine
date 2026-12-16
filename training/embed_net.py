#!/usr/bin/env python3
"""Converts reaper.rnue (789,506 bytes) into src/embedded_net.h if present."""
import sys
from pathlib import Path

EXPECTED_SIZE = (768 * 512 + 512 + 2 * 512 + 1) * 2  # 789,506 bytes
net_path = Path("reaper.rnue")
out_path = Path("src/embedded_net.h")

if not net_path.exists():
    print("[embed_net] No reaper.rnue in repo root -> building without embedded net.")
    sys.exit(0)

data = net_path.read_bytes()
if len(data) != EXPECTED_SIZE:
    print(f"[embed_net] Warning: reaper.rnue size {len(data)} != {EXPECTED_SIZE}, skipping embed.")
    sys.exit(0)

with open(out_path, "w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <cstddef>\n#include <cstdint>\n\n")
    f.write(f"static constexpr size_t REAPER_EMBEDDED_NET_SIZE = {len(data)};\n")
    f.write("alignas(64) static const uint8_t REAPER_EMBEDDED_NET_DATA[] = {\n")
    for i in range(0, len(data), 24):
        chunk = ",".join(str(b) for b in data[i:i+24])
        f.write("  " + chunk + ",\n")
    f.write("};\n")

print(f"[embed_net] Embedded {net_path} ({len(data):,} bytes) -> {out_path}")
