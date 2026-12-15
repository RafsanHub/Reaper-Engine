#!/usr/bin/env python3
"""
Reaper 1.0.0 Portable NNUE Trainer (PC GTX 1650 <-> Kaggle <-> Google Colab)
- Exact match for Reaper 1.0.0 src/nnue.cpp: (768 -> 512)x2 -> 1 SCReLU (QA=255, QB=64, SCALE=400)
- Exports `reaper.rnue` (789,506 bytes) directly compatible with PC reaper.exe, Linux & Android OEX APK!
- Uses Stockfish-inspired WDL Power-Law (2.43) + Asymmetry (0.22) Loss
- Auto-detects Windows PC vs Linux/Kaggle/Colab & GPU VRAM
- Atomic auto-save every cycle -> press Ctrl+C anytime to stop safely & resume anywhere!
"""

import argparse
import glob
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ============================================================
# Constants (Exact match with Reaper 1.0.0 src/nnue.h & nnue.cpp)
# ============================================================
NNUE_INPUTS  = 768
NNUE_HIDDEN  = 512
NNUE_QA      = 255
NNUE_QB      = 64
NNUE_SCALE   = 400
SAMPLE_BYTES = 40

SAMPLE_DTYPE = np.dtype([
    ("board32", np.uint8, (32,)),
    ("score",   "<i2"),
    ("stm",     np.uint8),
    ("result",  np.uint8),
    ("ply",     "<u2"),
    ("res",     "<u2"),
])
assert SAMPLE_DTYPE.itemsize == SAMPLE_BYTES

STOP_REQUESTED = False

def _handle_sigint(signum, frame):
    global STOP_REQUESTED
    if not STOP_REQUESTED:
        STOP_REQUESTED = True
        print("\n[SAFE STOP] Bondho korar request pawa geche! Ei step-ta save kore safely bondho hobe...", flush=True)
    else:
        print("\n[FORCE EXIT] Immediately exiting...", flush=True)
        sys.exit(0)

signal.signal(signal.SIGINT, _handle_sigint)


# ============================================================
# Reaper 1.0.0 Perspective NNUE: (768 -> 512)x2 -> 1 SCReLU
# ============================================================
class ReaperNNUE(nn.Module):
    def __init__(self, hidden: int = NNUE_HIDDEN):
        super().__init__()
        self.hidden = hidden
        self.ft = nn.EmbeddingBag(NNUE_INPUTS + 1, hidden, mode="sum", padding_idx=NNUE_INPUTS)
        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        self.out = nn.Linear(hidden * 2, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.ft.weight[NNUE_INPUTS].zero_()
            self.ft_bias.zero_()
            nn.init.normal_(self.out.weight, mean=0.0, std=0.04)
            self.out.bias.zero_()

    def forward(self, us_idx: torch.Tensor, them_idx: torch.Tensor) -> torch.Tensor:
        us_acc   = self.ft(us_idx) + self.ft_bias
        them_acc = self.ft(them_idx) + self.ft_bias
        us_act   = torch.clamp(us_acc, 0.0, 1.0).square()
        them_act = torch.clamp(them_acc, 0.0, 1.0).square()
        h = torch.cat([us_act, them_act], dim=1)
        return self.out(h).squeeze(-1) * NNUE_SCALE

    @torch.no_grad()
    def clamp_weights(self):
        self.ft.weight[:NNUE_INPUTS].clamp_(-1.98, 1.98)
        self.ft.weight[NNUE_INPUTS].zero_()
        self.ft_bias.clamp_(-1.98, 1.98)
        self.out.weight.clamp_(-1.98, 1.98)
        self.out.bias.clamp_(-1.98, 1.98)

    @torch.no_grad()
    def export_rnue(self, path: Path):
        """
        Writes exact 789,506-byte binary layout for Reaper 1.0.0 src/nnue.cpp:
          1. ft_weights[768 * 512] (int16)
          2. ft_bias[512]          (int16)
          3. out_weights[2 * 512]  (int16)
          4. out_bias              (int16)
        """
        self.clamp_weights()
        ft_w  = torch.round(self.ft.weight[:NNUE_INPUTS].detach().cpu() * NNUE_QA).clamp(-32767, 32767).to(torch.int16).numpy()
        ft_b  = torch.round(self.ft_bias.detach().cpu() * NNUE_QA).clamp(-32767, 32767).to(torch.int16).numpy()
        out_w = torch.round(self.out.weight.detach().cpu().squeeze(0) * NNUE_QB).clamp(-32767, 32767).to(torch.int16).numpy()
        out_b = int(torch.round(self.out.bias.detach().cpu().squeeze(0) * (NNUE_QA * NNUE_QB)).clamp(-32767, 32767).item())

        tmp_path = path.with_suffix(".rnue.tmp")
        with open(tmp_path, "wb") as f:
            f.write(ft_w.astype("<i2").tobytes())
            f.write(ft_b.astype("<i2").tobytes())
            f.write(out_w.astype("<i2").tobytes())
            f.write(struct.pack("<h", out_b))
        os.replace(tmp_path, path)


# ============================================================
# Stockfish-inspired WDL Power-Law + Asymmetry Loss
# ============================================================
def stockfish_wdl_loss(pred_cp: torch.Tensor, target_cp: torch.Tensor,
                       outcome: torch.Tensor, wdl_lambda: float = 0.75) -> torch.Tensor:
    scale = 400.0
    qf = torch.sigmoid(pred_cp / scale)
    pf = torch.sigmoid(target_cp / scale)
    pt = wdl_lambda * pf + (1.0 - wdl_lambda) * outcome

    diff = torch.abs(pt - qf) + 1e-7
    loss = torch.pow(diff, 2.43)
    loss = loss * (1.0 + 0.22 * (qf > pt).float())
    return loss.mean()


# ============================================================
# Vectorized 40-Byte Binary Unpacker
# ============================================================
def unpack_batch_to_features(raw_samples: np.ndarray):
    n = len(raw_samples)
    b32 = raw_samples["board32"]

    sq_vals = np.empty((n, 64), dtype=np.int16)
    sq_vals[:, 0::2] = b32 & 0x0F
    sq_vals[:, 1::2] = (b32 >> 4) & 0x0F

    stm = raw_samples["stm"].astype(np.int16)
    w_score = raw_samples["score"].astype(np.float32)
    w_res = raw_samples["result"].astype(np.float32) * 0.5

    stm_score = np.where(stm == 0, w_score, -w_score)
    stm_res   = np.where(stm == 0, w_res, 1.0 - w_res)

    piece_id = sq_vals - 1
    is_piece = sq_vals > 0

    p_color = (piece_id >= 6).astype(np.int16)
    p_type  = np.where(p_color == 1, piece_id - 6, piece_id)
    sq_idx  = np.arange(64, dtype=np.int16)[None, :]

    # Exact match with Reaper src/nnue.cpp: rel_color * 384 + pt * 64 + rel_sq
    w_feat = p_color * 384 + p_type * 64 + sq_idx
    b_feat = (1 - p_color) * 384 + p_type * 64 + (sq_idx ^ 56)

    stm_col = stm[:, None]
    us_all   = np.where(stm_col == 0, w_feat, b_feat)
    them_all = np.where(stm_col == 0, b_feat, w_feat)

    us_all   = np.where(is_piece, us_all, NNUE_INPUTS)
    them_all = np.where(is_piece, them_all, NNUE_INPUTS)

    order = np.argsort(~is_piece, axis=1, kind="mergesort")[:, :32]
    row_idx = np.arange(n)[:, None]
    us_idx   = us_all[row_idx, order].astype(np.int64)
    them_idx = them_all[row_idx, order].astype(np.int64)

    return us_idx, them_idx, stm_score, stm_res


# ============================================================
# Engine Discovery / Auto-Compile (Windows .exe & Linux/Kaggle)
# ============================================================
def get_engine_binary(work_dir: Path) -> Path:
    if platform.system() == "Windows":
        exe = work_dir / "reaper.exe"
        if exe.exists():
            return exe
        raise FileNotFoundError(
            f"[ERROR] '{exe}' khuje pawa jayni! GitHub Actions theke 'Reaper-1.0.0-Windows-EXE' download kore {work_dir} folder-e rakho."
        )
    else:
        bin_path = work_dir / "reaper"
        if bin_path.exists():
            os.chmod(bin_path, 0o755)
            return bin_path
        src_dir = work_dir / "src"
        cpp_files = sorted(glob.glob(str(src_dir / "*.cpp")))
        if not cpp_files:
            raise FileNotFoundError(f"[ERROR] '{src_dir}/*.cpp' khuje pawa jayni!")
        print("[Auto-Build] Linux/Kaggle detected! Compiling Reaper 1.0.0 C++ engine...", flush=True)
        cmd = ["g++", "-O3", "-std=c++17", "-pthread", "-fno-exceptions"] + cpp_files + ["-o", str(bin_path)]
        subprocess.run(cmd, check=True)
        os.chmod(bin_path, 0o755)
        return bin_path


def trim_data_file(data_path: Path, max_positions: int):
    if not data_path.exists():
        return 0
    fsize = data_path.stat().st_size
    n_pos = fsize // SAMPLE_BYTES
    if n_pos <= max_positions:
        return n_pos
    keep_bytes = max_positions * SAMPLE_BYTES
    tmp = data_path.with_suffix(".bin.tmp")
    with open(data_path, "rb") as src, open(tmp, "wb") as dst:
        src.seek(fsize - keep_bytes)
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    os.replace(tmp, data_path)
    return max_positions


def save_checkpoint(ckpt_path: Path, model: ReaperNNUE, optimizer: torch.optim.Optimizer, meta: dict):
    tmp = ckpt_path.with_suffix(".pt.tmp")
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optim_state": optimizer.state_dict(),
        "meta": meta,
    }
    torch.save(payload, tmp)
    os.replace(tmp, ckpt_path)


def main():
    parser = argparse.ArgumentParser(description="Reaper 1.0.0 Portable NNUE Trainer")
    parser.add_argument("--dir", type=str, default=".", help="Reaper root directory")
    parser.add_argument("--games", type=int, default=0, help="Self-play games per cycle (0=auto)")
    parser.add_argument("--nodes", type=int, default=5000, help="Search nodes per move")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for self-play (0=auto)")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs per cycle")
    parser.add_argument("--batch-size", type=int, default=0, help="Batch size (0=auto by VRAM)")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Learning rate")
    parser.add_argument("--max-positions", type=int, default=1500000, help="Rolling data cap (1.5M = 60 MB)")
    parser.add_argument("--max-cycles", type=int, default=0, help="Stop after N cycles (0=infinite)")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Auto-stop timer in minutes (great for Kaggle)")
    parser.add_argument("--train-only", action="store_true", help="Skip self-play and only train on existing data")
    args = parser.parse_args()

    work_dir = Path(args.dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    vram_gb = 0.0
    gpu_name = "CPU"
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        gpu_name = props.name

    cpu_count = os.cpu_count() or 4
    is_cloud = ("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or ("COLAB_GPU" in os.environ)

    batch_size = args.batch_size if args.batch_size > 0 else (16384 if vram_gb >= 10.0 else (4096 if has_cuda else 1024))
    threads = args.threads if args.threads > 0 else max(1, min(cpu_count, 4 if not is_cloud else cpu_count))
    games_per_cycle = args.games if args.games > 0 else (400 if is_cloud else 80)

    print("=" * 64)
    print("   REAPER 1.0.0 - PORTABLE NNUE TRAINER (PC <-> KAGGLE <-> APK)")
    print("=" * 64)
    print(f"  Platform   : {platform.system()} ({'Cloud/Kaggle' if is_cloud else 'Local PC'})")
    print(f"  Accelerator: {gpu_name} ({vram_gb:.1f} GB VRAM)" if has_cuda else "  Accelerator: CPU")
    print(f"  Network    : (768 -> 512)x2 -> 1 SCReLU  [reaper.rnue]")
    print(f"  Settings   : {games_per_cycle} games/cycle | {args.nodes} nodes/move | {threads} threads | batch {batch_size}")
    print(f"  Folder     : {work_dir}")
    print("  Safe Stop  : Jekono somoy Ctrl+C chaple save hoye bondho hobe!")
    print("=" * 64, flush=True)

    engine_bin = None if args.train_only else get_engine_binary(work_dir)
    ckpt_path = work_dir / "reaper_state.pt"
    rnue_path = work_dir / "reaper.rnue"
    data_path = work_dir / "reaper_data.bin"

    model = ReaperNNUE(NNUE_HIDDEN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    meta = {"cycle": 0, "total_games": 0, "total_steps": 0, "best_loss": float("inf")}

    if ckpt_path.exists():
        print(f"[Resume] Purono checkpoint pawa geche: {ckpt_path.name}", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        try:
            optimizer.load_state_dict(ckpt["optim_state"])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
        except Exception:
            print("[Resume] Optimizer fresh start korchi (weights intact).", flush=True)
        meta.update(ckpt.get("meta", {}))
        print(f"[Resume] Cycle #{meta['cycle']} | Total Games: {meta['total_games']:,} | Best Loss: {meta['best_loss']:.5f}", flush=True)
    else:
        print("[Fresh Start] Notun Reaper 1.0.0 NNUE training shuru hocche!", flush=True)

    start_wall = time.time()
    cycles_this_run = 0

    while not STOP_REQUESTED:
        if args.max_cycles > 0 and cycles_this_run >= args.max_cycles:
            print(f"\n[Done] {args.max_cycles} cycle complete!", flush=True)
            break
        if args.max_minutes > 0 and (time.time() - start_wall) / 60.0 >= args.max_minutes:
            print(f"\n[Timer] {args.max_minutes} minute timer shesh! Safely saved.", flush=True)
            break

        meta["cycle"] += 1
        cycles_this_run += 1
        c = meta["cycle"]
        print(f"\n-------------------- CYCLE #{c} --------------------", flush=True)

        # 1. Self-play Data Generation in Reaper 1.0.0 C++
        if not args.train_only:
            existing_pos = (data_path.stat().st_size // SAMPLE_BYTES) if data_path.exists() else 0
            use_nnue = rnue_path.exists() and (existing_pos >= 25000 or meta["total_games"] >= 300)
            rnue_arg = str(rnue_path) if use_nnue else "none"
            seed = int(time.time() * 1000) ^ (c * 2654435761)
            cmd = [
                str(engine_bin), "datagen",
                str(games_per_cycle),
                str(args.nodes),
                str(threads),
                str(data_path),
                rnue_arg,
                str(seed),
            ]
            mode_label = "NNUE Self-Play" if use_nnue else "Phase-1 Attacking HCE Bootstrap"
            print(f"[1/2] Self-play cholche ({games_per_cycle} games | {mode_label})...", flush=True)
            t_gen = time.time()
            proc = subprocess.Popen(cmd)
            while proc.poll() is None:
                if STOP_REQUESTED:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                time.sleep(0.25)
            if STOP_REQUESTED:
                print("[Safe Stop] Self-play thamiye save kora hocche...", flush=True)
                save_checkpoint(ckpt_path, model, optimizer, meta)
                if rnue_path.exists() or meta["total_steps"] > 0:
                    model.export_rnue(rnue_path)
                break
            meta["total_games"] += games_per_cycle
            print(f"[1/2] Self-play shesh ({time.time() - t_gen:.1f}s)", flush=True)

        # 2. Load & Train on GPU
        n_pos = trim_data_file(data_path, args.max_positions)
        if n_pos < 256:
            print("[Warn] Khub kom position ache, porer cycle-e abar try korbo.", flush=True)
            continue

        raw = np.fromfile(data_path, dtype=SAMPLE_DTYPE)
        n_pos = len(raw)
        print(f"[2/2] GPU Training shuru ({n_pos:,} positions | {args.epochs} epochs | batch {batch_size})...", flush=True)

        wdl_lambda = max(0.70, 0.85 - 0.005 * c)
        model.train()
        t_tr = time.time()
        last_epoch_loss = 0.0

        chunk_size = 131072
        for ep in range(1, args.epochs + 1):
            if STOP_REQUESTED:
                break
            perm = np.random.permutation(n_pos)
            ep_loss_sum = 0.0
            ep_batches = 0

            for cs in range(0, n_pos, chunk_size):
                if STOP_REQUESTED:
                    break
                idx_chunk = perm[cs : cs + chunk_size]
                us_np, them_np, sc_np, res_np = unpack_batch_to_features(raw[idx_chunk])

                us_t   = torch.from_numpy(us_np)
                them_t = torch.from_numpy(them_np)
                sc_t   = torch.from_numpy(sc_np)
                res_t  = torch.from_numpy(res_np)

                m_len = len(idx_chunk)
                for bs in range(0, m_len, batch_size):
                    be = min(bs + batch_size, m_len)
                    if be - bs < 16:
                        continue
                    bu   = us_t[bs:be].to(device, non_blocking=True)
                    bt   = them_t[bs:be].to(device, non_blocking=True)
                    bsc  = sc_t[bs:be].to(device, non_blocking=True)
                    bres = res_t[bs:be].to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    pred = model(bu, bt)
                    loss = stockfish_wdl_loss(pred, bsc, bres, wdl_lambda=wdl_lambda)
                    loss.backward()
                    optimizer.step()
                    model.clamp_weights()

                    ep_loss_sum += float(loss.item())
                    ep_batches += 1
                    meta["total_steps"] += 1

            last_epoch_loss = ep_loss_sum / max(1, ep_batches)
            print(f"      Epoch {ep}/{args.epochs} | WDL Loss: {last_epoch_loss:.5f}", flush=True)

        if last_epoch_loss > 0 and last_epoch_loss < meta["best_loss"]:
            meta["best_loss"] = last_epoch_loss

        # 3. Atomic Save Checkpoint + Export reaper.rnue
        save_checkpoint(ckpt_path, model, optimizer, meta)
        model.export_rnue(rnue_path)

        dt_tr = time.time() - t_tr
        print(f"[SAVED] Cycle #{c} OK! | Total Games: {meta['total_games']:,} | Data: {n_pos:,} pos ({data_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        print(f"        Files Updated: reaper_state.pt & reaper.rnue ({rnue_path.stat().st_size:,} bytes, {dt_tr:.1f}s)", flush=True)

        if args.train_only:
            break

    print("\n================================================================")
    print("  SAFE STOP COMPLETE! Sob progress safely save hoyeche.")
    print("  Pore abar Start_Training.bat double-click korlei continue hobe!")
    print("================================================================", flush=True)


if __name__ == "__main__":
    main()
