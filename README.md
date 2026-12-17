# Reaper 2.0 GM-Killer Chess Engine

An original, high-speed C++17 UCI chess engine by **MD Siddique Ali**, built for Windows (AVX2), Linux, and Android (ARM64 NEON OEX APK).

## Key Architecture (v2.0 Complete)
- **V2 NNUE (`RNU2`, 3.21 MB, Included & Auto-Embedded):** `(4 King Buckets x 768 -> 512)x2` SCReLU with horizontal mirroring, **8 Output Buckets**, **Incremental PSQT**, and per-thread **Finny Table Cache** (AVX2 & ARM64 NEON SIMD), trained on **15M+ Depth-22+ Lichess positions + Reaper Attack Polish**.
- **Search 2.0:** 4-slot cache-line Transposition Table with **QSearch TT**, fixed exact **Repetition Draw Detection**, Insufficient Material detection, **Dynamic Contempt**, **Score-Swing Time Management** (extra depth on tactical swings & brilliancies), Threat-Aware Quiet/Capture History, King-Zone Attack Ordering, ProbCut, Double Singular Extensions + Multi-Cut, and Blunder-Safe Pruning.
- **Super-Opening Book:** **90 verified** sound GM & lethal attacking/gambit opening lines (`Invalid: 0`) with `BookVariety` control and external `BookFile` support.
- **Android OEX 2.0 App:** Dark Crimson-Gold UI with live native binary verification, quick-launch GUI button, and protected embedded NNUE loading.

## Build
```bash
python3 training/embed_net.py   # Auto-embeds reaper.rnue into src/embedded_net.h
make avx2                       # x86_64 AVX2
make native                     # Best optimization for local CPU
```
