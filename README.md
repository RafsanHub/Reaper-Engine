# Reaper 1.0.0 — UCI Chess Engine & Android OEX Pack

Author: **MD Siddique Ali**

## 3-Phase Playing Style
1. **Opening (Solid Defense):** Built-in solid defensive opening book (`OwnBook`) + castled king pawn shield.
2. **Midgame (Escalating Aggression):** Smooth aggression ramp (`Aggression`, default `135`) targeting the opponent's king zone, open files, outposts, and mobility.
3. **Endgame (Killer Brilliancy):** Non-linear king attack danger scoring + LMR king-zone sacrifice protection + endgame mop-up mate drive.

## Supported UCI Options (OEX GUIs & Custom Apps)
- `Hash` (1 – 4096 MB)
- `Threads` (1 – 64 Lazy SMP cores)
- `MultiPV` (1 – 10 best lines)
- `Move Overhead` (0 – 5000 ms)
- `Aggression` (50 – 200, default 135)
- `Contempt` (-100 – 100, default 20)
- `OwnBook` (true / false)
- `UseNNUE` (true / false — Phase 2 3000+ Elo NNUE switch)
- `EvalFile` (path to trained `reaper.rnue` network)
- `Clear Hash` (button)

## Connecting Reaper to Your Own Custom Android App
Place `libreaper.so` inside your custom app's `app/src/main/jniLibs/arm64-v8a/` (with `extractNativeLibs="true"` and `useLegacyPackaging = true`), then launch it via `ProcessBuilder`:
```java
File bin = new File(context.getApplicationInfo().nativeLibraryDir, "libreaper.so");
Process proc = new ProcessBuilder(bin.getAbsolutePath()).start();
// Send standard UCI commands to proc.getOutputStream():
// uci
// setoption name Hash value 128
// setoption name Threads value 4
// setoption name Aggression value 150
// isready
// position startpos moves e2e4 e7e5
// go movetime 2000
```

## Phase 2: Upgrading Reaper to 3000+ Elo (Bullet NNUE)
`src/nnue.cpp` is pre-configured for the `(768 -> 512)x2 -> 1` SCReLU architecture (`QA=255`, `QB=64`, `SCALE=400`), directly compatible with the **Bullet** Rust GPU trainer.
