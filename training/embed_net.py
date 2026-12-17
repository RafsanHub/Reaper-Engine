#!/usr/bin/env python3
"""
Reaper 3.0 Fast Net Embedder:
- Validates reaper.rnue (V3 RNU3: 15,869,988 bytes | V2 RNU2: 3,212,324 bytes | V1: 789,506 bytes)
- Generates tiny build helper files (reaper_net.rc for Windows MSVC, and status info for Linux/Android .incbin)
- ZERO huge C++ array generation -> compiles 15.13 MB V3 net in < 0.2 seconds!
"""
import sys
from pathlib import Path

V1_SIZE = (768 * 512 + 512 + 2 * 512 + 1) * 2
V2_SIZE = 20 + (4 * 768 * 512 + 512 + 4 * 768 * 8 + 8 * 2 * 512 + 8) * 2
V3_SIZE = 20 + (10 * 768 * 1024 + 1024 + 10 * 768 * 8 + 8 * 2 * 512 + 8) * 2

net_path = Path("reaper.rnue")
rc_path  = Path("reaper_net.rc")

if not net_path.exists():
    if rc_path.exists():
        rc_path.unlink()
    print("[embed_net] No reaper.rnue in repo root -> building without embedded net.")
    sys.exit(0)

data = net_path.read_bytes()
is_v3 = (len(data) == V3_SIZE and data[:4] == b"RNU3")
is_v2 = (len(data) == V2_SIZE and data[:4] == b"RNU2")
is_v1 = (len(data) == V1_SIZE)

if not (is_v3 or is_v2 or is_v1):
    print(f"[embed_net] Warning: reaper.rnue size {len(data):,} != V3({V3_SIZE:,}) / V2({V2_SIZE:,}) / V1({V1_SIZE:,}), skipping.")
    sys.exit(1)

ver = "V3 (RNU3 10KBx768->1024 Pairwise)" if is_v3 else ("V2 (RNU2 4KBx768->512)" if is_v2 else "V1 (Legacy)")
rc_path.write_text('REAPER_NET RCDATA "reaper.rnue"\n', encoding="utf-8")
print(f"[embed_net] Verified {ver} {net_path} ({len(data):,} bytes) -> ready for instant .incbin / WinRes embed!")
