# ==============================================================================
# REAPER 3.0 APEX V3 — CREDIT-SAVING BILLION-SCALE COLAB L4 MEGA-TRAINER
# 100% Original Architecture (RNU3: 10 King Buckets x 768 -> 1024 Pairwise, 15.13 MB)
# - Streams CC0 Lichess Depth-22+ Parquet Shards (300M+ Unique Positions!)
# - Compiled C++ Multi-Core Quiet Filter (500k+ FEN/s) + GPU-Native bfloat16 Decoding
# - Zero Disk Bloat (Deletes each shard after training; keeps only checkpoints on Drive)
# - Infinite Multi-Session Scaling (100M -> 300M -> 1B+ exposures) + Auto GPU Disconnect!
# ==============================================================================

import copy, gc, glob, json, math, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

# ===================== USER CONTROLS (EDIT IF NEEDED) =====================
SESSION_MAX_MINUTES = 210     # Safe budget per session (~3.5 hrs on L4 -> ~15-20 CU). Increase anytime!
MIN_DEPTH           = 22      # Pure Grandmaster Depth-22+ positions (zero shallow noise)
MAX_SHARDS_PER_PASS = 25      # Streams up to ALL available Lichess shards (~300M+ unique positions!)
PASSES_PER_SHARD    = 2       # 2 fast epochs per shard (e.g. 20 shards x ~15M x 2 = 600M exposures!)
BATCH_SIZE          = 16384   # Ultra-fast L4 bfloat16 Tensor Core batch size
BASE_LR             = 1.2e-3  # Cosine decays smoothly down to MIN_LR across total target positions
MIN_LR              = 8.0e-5
TARGET_TOTAL_POS    = 1_000_000_000  # 1 BILLION total training exposures across sessions!
RUN_CHAMPION_MATCH  = True    # Auto 40-game V3 vs Old V2 test at end of session
AUTO_DISCONNECT     = True    # Saves your Colab Compute Units immediately when finished!
# ==========================================================================

DRIVE_DIR = Path("/content/drive/MyDrive/Reaper3_Brain")
OLD_V2_DIR = Path("/content/drive/MyDrive/Reaper2_Brain")
WORK_DIR  = Path("/content/reaper3_work")
SHARD_DIR = Path("/content/reaper3_shards")

try:
    from google.colab import drive, runtime
    drive.mount("/content/drive", force_remount=False)
    IN_COLAB = True
except Exception:
    IN_COLAB = False

DRIVE_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
SHARD_DIR.mkdir(parents=True, exist_ok=True)

t_session_start = time.time()
deadline = t_session_start + SESSION_MAX_MINUTES * 60.0

try:
    # 1. Install fast streaming dependencies
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pyarrow", "python-chess"], check=True)
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    assert torch.cuda.is_available(), "ERROR: Please switch Colab Runtime -> Change runtime type -> L4 GPU!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== REAPER 3.0 APEX V3 MEGA-TRAINER | GPU: {gpu_name} | Budget: {SESSION_MAX_MINUTES} min ===", flush=True)

    # 2. Locate & extract Reaper-3.0-Apex-V3-Complete.zip from Google Drive or /content
    zip_candidates = (
        sorted(glob.glob(str(DRIVE_DIR / "*Reaper*3*.zip")))
        + sorted(glob.glob("/content/drive/MyDrive/*Reaper*3*.zip"))
        + sorted(glob.glob("/content/*Reaper*3*.zip"))
    )
    assert zip_candidates, f"Upload Reaper-3.0-Apex-V3-Complete.zip into {DRIVE_DIR} (or /content) first!"
    zip_path = zip_candidates[0]
    print(f"[SETUP] Extracting {zip_path} -> {WORK_DIR}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(WORK_DIR)

    # Backup previous V2 champion for final Championship Match
    v2_ref = DRIVE_DIR / "champion_v2_ref.rnue"
    if not v2_ref.exists():
        for cand in [OLD_V2_DIR / "reaper.rnue", WORK_DIR / "reaper.rnue"]:
            if cand.exists() and cand.stat().st_size == 3212324:
                shutil.copy2(cand, v2_ref)
                print(f"[BACKUP] Saved V2 champion reference -> {v2_ref}", flush=True)
                break

    # 3. Compile Reaper 3.0 engine & C++ Ultra-Fast FEN Packer (-O3 -march=native)
    print("[COMPILE] Building Reaper 3.0 & C++ fen_packer...", flush=True)
    srcs = sorted(glob.glob(str(WORK_DIR / "src/*.cpp")))
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-fno-exceptions", "-fno-rtti"] + srcs + ["-o", str(WORK_DIR / "reaper")], check=True)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", str(WORK_DIR / "training/fen_packer.cpp"), "-o", str(WORK_DIR / "fen_packer")], check=True)
    print("[OK] C++ engine & 500k FEN/s packer compiled!", flush=True)

    sys.path.insert(0, str(WORK_DIR / "training"))
    import train_reaper_v3 as tv3

    device = torch.device("cuda")
    model = tv3.ReaperV3Net().to(device)
    ema_model = copy.deepcopy(model).to(device)
    decoder = tv3.GPUBatchDecoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-5)

    ckpt_path = DRIVE_DIR / "reaper3_state.pt"
    prog_path = DRIVE_DIR / "reaper3_progress.json"
    val_path  = DRIVE_DIR / "val_100k_d22.bin"
    out_v3    = DRIVE_DIR / "reaper3_candidate.rnue"
    champ_out = DRIVE_DIR / "reaper.rnue"

    meta = tv3.load_checkpoint(ckpt_path, model, ema_model, optimizer, device)
    progress = {"done_shards": [], "pass_idx": 0}
    if prog_path.exists():
        progress = json.loads(prog_path.read_text())

    print(f"[RESUME] Seen so far: {meta['total_positions']:,} / {TARGET_TOTAL_POS:,} | Best Val EMA: {meta['best_val_loss']:.5f}", flush=True)

    # 4. Discover ALL Lichess CC0 Parquet shards on Hugging Face (~300M+ positions!)
    api = HfApi()
    all_files = api.list_repo_files("Lichess/chess-position-evaluations", repo_type="dataset")
    parquet_shards = sorted([f for f in all_files if f.endswith(".parquet")])
    print(f"[DATASET] Found {len(parquet_shards)} Lichess CC0 parquet shards on Hugging Face!", flush=True)
    assert len(parquet_shards) > 0, "No parquet shards found!"

    def pack_parquet_shard(pq_local_path, out_bin_path, min_depth=22):
        if Path(out_bin_path).exists():
            Path(out_bin_path).unlink()
        pf = pq.ParquetFile(pq_local_path)
        proc = subprocess.Popen(
            [str(WORK_DIR / "fen_packer"), str(out_bin_path), "3500"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024
        )
        cols = [c for c in ["fen", "cp", "depth", "line"] if c in pf.schema.names]
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            fens   = tbl["fen"].to_pylist()
            cps    = tbl["cp"].to_pylist()
            depths = tbl["depth"].to_pylist() if "depth" in cols else [30] * len(fens)
            lines  = tbl["line"].to_pylist()  if "line"  in cols else [""] * len(fens)
            chunk = []
            for fen, cp, d, ln in zip(fens, cps, depths, lines):
                if cp is None or d is None or d < min_depth:
                    continue
                if abs(cp) > 3500:
                    continue
                mv0 = ""
                if ln:
                    sp = ln.find(" ")
                    mv0 = ln[:sp] if sp > 0 else ln
                chunk.append(f"{fen}\t{int(cp)}\t{mv0}\n")
                if len(chunk) >= 32768:
                    proc.stdin.write("".join(chunk))
                    chunk.clear()
            if chunk:
                proc.stdin.write("".join(chunk))
        proc.stdin.close()
        out_msg = proc.stdout.read().strip()
        proc.wait()
        n_pos = Path(out_bin_path).stat().st_size // tv3.SAMPLE_BYTES if Path(out_bin_path).exists() else 0
        return n_pos, out_msg

    # 5. Infinite Streaming Superbatch Training Loop (Credit-Protected!)
    shards_trained_this_session = 0
    while time.time() < deadline - 1200:  # Leave 20 min margin for final match + sync
        if meta["total_positions"] >= TARGET_TOTAL_POS:
            print(f"[GOAL REACHED!] Trained {meta['total_positions']:,} >= {TARGET_TOTAL_POS:,} exposures!", flush=True)
            break

        pending = [s for s in parquet_shards[:MAX_SHARDS_PER_PASS] if s not in progress["done_shards"]]
        if not pending:
            progress["pass_idx"] += 1
            progress["done_shards"] = []
            pending = parquet_shards[:MAX_SHARDS_PER_PASS]
            print(f"\n[NEW FULL DATASET PASS #{progress['pass_idx'] + 1}] Cycling all {len(pending)} shards with lower cosine LR!", flush=True)

        shard_rel = pending[0]
        rem_min = (deadline - time.time()) / 60.0
        print(f"\n================ SHARD {len(progress['done_shards'])+1}/{min(len(parquet_shards), MAX_SHARDS_PER_PASS)} (Pass {progress['pass_idx']+1}) | {rem_min:.1f}m left ================", flush=True)
        print(f"[DOWNLOAD] Streaming {shard_rel}...", flush=True)
        t_dl = time.time()
        local_pq = hf_hub_download("Lichess/chess-position-evaluations", filename=shard_rel, repo_type="dataset", local_dir=str(SHARD_DIR))
        print(f"[PACK C++] Filtering Depth>={MIN_DEPTH} pure quiet positions...", flush=True)
        shard_bin = SHARD_DIR / "current_shard.bin"
        n_pos, pack_msg = pack_parquet_shard(local_pq, shard_bin, min_depth=MIN_DEPTH)
        print(f"[PACKED] {n_pos:,} quiet positions in {time.time()-t_dl:.1f}s ({pack_msg})", flush=True)

        # Delete downloaded parquet immediately to keep Colab SSD clean!
        try:
            Path(local_pq).unlink(missing_ok=True)
        except Exception:
            pass

        if n_pos < 50000:
            progress["done_shards"].append(shard_rel)
            continue

        # Carve fixed 100k validation set once (excluded from training!)
        if not val_path.exists() and n_pos > 200000:
            raw = shard_bin.read_bytes()
            val_bytes = 100_000 * tv3.SAMPLE_BYTES
            val_path.write_bytes(raw[:val_bytes])
            shard_bin.write_bytes(raw[val_bytes:])
            del raw
            n_pos -= 100_000
            print(f"[VAL SET] Saved fixed 100,000 Depth-{MIN_DEPTH}+ validation set -> {val_path}", flush=True)

        # Smooth Cosine LR across TARGET_TOTAL_POS (1 Billion exposures!)
        frac = min(1.0, meta["total_positions"] / float(TARGET_TOTAL_POS))
        cur_lr = MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1.0 + math.cos(math.pi * frac))

        # Train GPU-Native bfloat16 with wdl_lambda=1.0 (ZERO draw bias on Lichess deep evals!)
        tv3.train_on_memmap(
            model, ema_model, decoder, optimizer, str(shard_bin), device,
            epochs=PASSES_PER_SHARD, batch_size=BATCH_SIZE, lr=cur_lr,
            wdl_lambda=1.0, use_bf16=True, meta=meta, deadline=deadline - 900
        )

        # Evaluate EMA on fixed 100k validation set & Save to Drive!
        vl = tv3.eval_val_loss(ema_model, decoder, str(val_path), device, BATCH_SIZE, wdl_lambda=1.0)
        tag = ""
        if vl < meta["best_val_loss"]:
            meta["best_val_loss"] = vl
            ema_model.export_rnue(out_v3)
            tag = "  ★ NEW BEST V3 SAVED!"
        print(f"[CHECKPOINT] Seen: {meta['total_positions']:,} | Val(EMA): {vl:.5f} | Best: {meta['best_val_loss']:.5f}{tag}", flush=True)

        progress["done_shards"].append(shard_rel)
        tv3.save_checkpoint(ckpt_path, model, ema_model, optimizer, meta)
        prog_path.write_text(json.dumps(progress, indent=2))

        shard_bin.unlink(missing_ok=True)
        shards_trained_this_session += 1
        gc.collect()
        torch.cuda.empty_cache()

    # Always export latest EMA if candidate not yet written
    if not out_v3.exists():
        ema_model.export_rnue(out_v3)

    # 6. Automatic Championship Match: New V3 (15.13 MB) vs Old V2 Champion (3.21 MB)
    if RUN_CHAMPION_MATCH and out_v3.exists() and v2_ref.exists():
        print("\n================ CHAMPIONSHIP MATCH: REAPER 3.0 V3 (15MB) vs OLD V2 (3.2MB) ================", flush=True)
        import chess, concurrent.futures

        OPENINGS = [
            "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7",
            "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
            "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8",
            "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8",
            "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5 a2a3 b4c3",
            "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6",
            "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5",
            "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6",
            "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5",
            "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5",
            "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 e2e3 b8d7",
            "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5",
            "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7 g1f3 e8g8",
            "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6 b1c3 d8c7",
            "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6",
            "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6",
            "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6 b1d2 e7e6",
            "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6",
            "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6 g2g3 d7d5 c4d5 f6d5",
            "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d4 e8g8",
        ]

        def run_pair(idx):
            def mk(net_p):
                p = subprocess.Popen([str(WORK_DIR / "reaper")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
                for cmd in ["uci", "setoption name Hash value 32", "setoption name Threads value 1",
                            "setoption name OwnBook value false", "setoption name Aggression value 100",
                            "setoption name Contempt value 0", "setoption name Use NNUE value true",
                            f"setoption name EvalFile value {net_p}", "isready"]:
                    p.stdin.write(cmd + "\n")
                p.stdin.flush()
                while "readyok" not in p.stdout.readline(): pass
                return p
            e_new, e_old = mk(out_v3), mk(v2_ref)
            w = d = l = 0
            try:
                line = OPENINGS[idx % len(OPENINGS)].split()
                for swap in (0, 1):
                    we, be = (e_new, e_old) if swap == 0 else (e_old, e_new)
                    for e in (we, be):
                        e.stdin.write("ucinewgame\nisready\n"); e.stdin.flush()
                        while "readyok" not in e.stdout.readline(): pass
                    b = chess.Board()
                    for u in line: b.push(chess.Move.from_uci(u))
                    lw = lb = None; adj = 0; res = 0.5
                    for _ in range(220):
                        if b.is_game_over(claim_draw=True):
                            r = b.result(claim_draw=True)
                            res = 1.0 if r == "1-0" else (0.0 if r == "0-1" else 0.5); break
                        cur = we if b.turn == chess.WHITE else be
                        cur.stdin.write(f"position fen {b.fen()}\ngo movetime 120\n"); cur.stdin.flush()
                        bm = sc = None
                        while True:
                            ln = cur.stdout.readline()
                            if not ln: break
                            if " score cp " in ln: pts = ln.split(); sc = int(pts[pts.index("cp")+1])
                            elif " score mate " in ln: pts = ln.split(); sc = 20000 if int(pts[pts.index("mate")+1]) > 0 else -20000
                            elif ln.startswith("bestmove "): bm = ln.split()[1]; break
                        if not bm or bm in ("0000", "(none)"): res = 0.0 if b.turn == chess.WHITE else 1.0; break
                        mv = chess.Move.from_uci(bm)
                        if mv not in b.legal_moves: res = 0.0 if b.turn == chess.WHITE else 1.0; break
                        if sc is not None:
                            if b.turn == chess.WHITE: lw = sc
                            else: lb = -sc
                            if lw is not None and lb is not None:
                                if lw >= 800 and lb >= 800: adj = adj + 1 if adj >= 0 else 1
                                elif lw <= -800 and lb <= -800: adj = adj - 1 if adj <= 0 else -1
                                else: adj = 0
                                if abs(adj) >= 5: res = 1.0 if adj > 0 else 0.0; break
                        b.push(mv)
                    asc = res if swap == 0 else (1.0 - res)
                    if asc == 1.0: w += 1
                    elif asc == 0.0: l += 1
                    else: d += 1
            finally:
                for e in (e_new, e_old):
                    try: e.stdin.write("quit\n"); e.stdin.flush(); e.wait(timeout=2)
                    except Exception: e.kill()
            return w, d, l

        tw = td = tl = 0
        workers = max(2, min(8, os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (w, d, l) in enumerate(ex.map(run_pair, range(20)), 1):
                tw += w; td += d; tl += l
                if i % 5 == 0:
                    print(f"[V3 vs V2] {i}/20 pairs | +{tw} ={td} -{tl}", flush=True)
        tot = tw + td + tl
        sc = tw + 0.5 * td
        wr = max(0.005, min(0.995, sc / max(1, tot)))
        elo = -400.0 * math.log10(1.0 / wr - 1.0)
        print(f"[CHAMPIONSHIP RESULT] Reaper 3.0 V3 vs Old V2: +{tw} ={td} -{tl} ({sc}/{tot}) | Est Elo Gain: {elo:+.0f}", flush=True)
        if sc > tot * 0.5:
            shutil.copy2(out_v3, champ_out)
            print(f"[CHAMPION PROMOTED!] {champ_out} ({champ_out.stat().st_size:,} bytes) is now your new Reaper 3.0 V3 brain!", flush=True)
        else:
            print("[NOTE] V3 needs more shards/sessions to beat V2; checkpoint saved to Drive to resume seamlessly!", flush=True)
    else:
        shutil.copy2(out_v3, champ_out)
        print(f"[SAVED] Latest V3 brain -> {champ_out}", flush=True)

finally:
    print("[FINAL SYNC] Flushing Google Drive backup (15s)...", flush=True)
    time.sleep(15)
    if AUTO_DISCONNECT and IN_COLAB:
        print("[AUTO-DISCONNECT] Releasing L4 GPU to protect your Compute Units!", flush=True)
        try:
            runtime.unassign()
        except Exception as e:
            print(f"[NOTE] Auto-disconnect notice: {e}", flush=True)
