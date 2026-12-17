# Reaper 3.0 Apex V3 — Final Release (100% Original)

An original, high-speed C++17 UCI chess engine by **MD Siddique Ali**, built for Windows (AVX2), Linux, and Android (ARM64 NEON OEX APK — Chessis, DroidFish, Acid Ape).

## Verified Specs & Benchmarks
- **100% Original 1B-Trained V3 Pairwise NNUE (`reaper.rnue`, `RNU3`, 15.13 MB):** `(10 King Buckets x 768 -> 1024)x2` Pairwise CReLU + 8 Output Buckets + Incremental PSQT + Dual Finny Cache.
- **4x Unrolled SIMD & Instant Embedding:** 4x unrolled ARM64 NEON / AVX2 accumulator updates, fused 1-pass castling SIMD, branchless auto-vectorizable pairwise dot product, and instant `.incbin` (Linux/Android) / `.rc` RCDATA (Windows) binary embedding.
- **Search 3.1 (+191 Elo & 2.46x NPS over initial 3.0):**
  - Lockless XOR-verified 56-bit Atomic Transposition Table (100% tear-free Lazy SMP on 4–8 core Android ARM64 & PC)
  - Isolated 2-slot search workspace (eliminates Singular Extension / NMP Verification ply-buffer clobbering)
  - True 4-Stage MovePicker (TT -> Good Captures -> Killers/Countermove -> Quiets -> Bad Captures) with lazy threat computation
  - TT-refined evaluation for pruning, fractional 1024-scaled LMR with `tt_capture` & capture-history tuning, double-extension cap (Depth 25 hang-proof), Minor/Major Piece Correction History, 4-Ply Continuation History, and Helper-Thread Aspiration Windows
  - Fixed `movetime` full-allocation & per-depth Root Node-Distribution Time Management
  - Zero free sacrifices: default `Aggression = 100`, `Contempt = 0`, `GambitBook = false` (74 solid GM lines; toggle `GambitBook = true` for all 90 lines)
  - Full Chessis / DroidFish compatibility (`Use NNUE` default `true`, embedded `RNU3` auto-active)

## Build
```bash
make avx2      # x86_64 AVX2 (auto-embeds 15.13 MB reaper.rnue via .incbin)
make native    # Best optimization for local CPU
```
