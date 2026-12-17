#!/usr/bin/env python3
"""
Reaper 2.0 GM-Killer — V2 NNUE Trainer ("RNU2")
Architecture: (4 King Buckets x 768 -> 512)x2 SCReLU -> 8 Output Buckets + Incremental PSQT
- Ultra-fast sparse nn.EmbeddingBag GPU training (Kaggle T4/P100 & PC CUDA)
- Clean calibrated Sigmoid WDL Loss + Exponential Moving Average (EMA) export
- Supports both Teacher-Distillation data (`reaper_v2_data.bin`) and Self-Play (`./reaper datagen`)
- Built-in Safe Timer (default 600 min) for Kaggle 12h sessions
"""

import argparse
import copy
import math
import os
import signal
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

KING_BUCKETS = 4
V2_INPUTS    = KING_BUCKETS * 768  # 3072
NNUE_HIDDEN  = 512
OUT_BUCKETS  = 8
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

STOP_REQUESTED = False

def _handle_sigint(signum, frame):
    global STOP_REQUESTED
    if not STOP_REQUESTED:
        STOP_REQUESTED = True
        print("\n[SAFE STOP] Saving checkpoint after current step...", flush=True)

signal.signal(signal.SIGINT, _handle_sigint)


def _build_king_tables():
    k_bucket = np.zeros((2, 64), dtype=np.int32)
    k_hm_xor = np.zeros((2, 64), dtype=np.int32)
    for persp in (0, 1):
        for ksq in range(64):
            pksq = ksq if persp == 0 else (ksq ^ 56)
            hm = 1 if (pksq & 7) >= 4 else 0
            msq = pksq ^ (7 if hm else 0)
            f = msq & 7
            r = msq >> 3
            if r <= 1:
                b = 0 if f <= 1 else 1
            elif r <= 3:
                b = 2
            else:
                b = 3
            k_bucket[persp, ksq] = b
            k_hm_xor[persp, ksq] = 7 if hm else 0
    return k_bucket, k_hm_xor

K_BUCKET_LUT, K_HM_LUT = _build_king_tables()


def decode_batch_sparse(samples_np):
    """Vectorized 40-byte TrainSample -> sparse EmbeddingBag inputs (STM & OPP) + targets."""
    B = len(samples_np)
    b32 = samples_np["board32"]
    sq_codes = np.empty((B, 64), dtype=np.uint8)
    sq_codes[:, 0::2] = b32 & 0x0F
    sq_codes[:, 1::2] = (b32 >> 4) & 0x0F

    stm = samples_np["stm"].astype(np.int64)
    opp = 1 - stm

    wk_sq = np.argmax(sq_codes == 6, axis=1)
    bk_sq = np.argmax(sq_codes == 12, axis=1)
    stm_ksq = np.where(stm == 0, wk_sq, bk_sq)
    opp_ksq = np.where(opp == 0, wk_sq, bk_sq)

    stm_kb = K_BUCKET_LUT[stm, stm_ksq]
    stm_hm = K_HM_LUT[stm, stm_ksq]
    opp_kb = K_BUCKET_LUT[opp, opp_ksq]
    opp_hm = K_HM_LUT[opp, opp_ksq]

    row_idx, sq_idx = np.nonzero(sq_codes)
    piece_id = sq_codes[row_idx, sq_idx].astype(np.int32) - 1
    pt = piece_id % 6
    p_color = (piece_id >= 6).astype(np.int32)

    counts = np.bincount(row_idx, minlength=B)
    offsets = np.zeros(B, dtype=np.int64)
    if B > 1:
        offsets[1:] = np.cumsum(counts[:-1])
    out_buckets = np.clip((counts - 2) // 4, 0, OUT_BUCKETS - 1).astype(np.int64)

    r_stm = stm[row_idx]
    rel_c_stm = (p_color != r_stm).astype(np.int32)
    rel_sq_stm = np.where(r_stm == 0, sq_idx, sq_idx ^ 56) ^ stm_hm[row_idx]
    stm_feat = (stm_kb[row_idx] * 768 + rel_c_stm * 384 + pt * 64 + rel_sq_stm).astype(np.int64)

    r_opp = opp[row_idx]
    rel_c_opp = (p_color != r_opp).astype(np.int32)
    rel_sq_opp = np.where(r_opp == 0, sq_idx, sq_idx ^ 56) ^ opp_hm[row_idx]
    opp_feat = (opp_kb[row_idx] * 768 + rel_c_opp * 384 + pt * 64 + rel_sq_opp).astype(np.int64)

    white_score = samples_np["score"].astype(np.float32)
    stm_score = np.where(stm == 0, white_score, -white_score)

    white_res = samples_np["result"].astype(np.float32) * 0.5
    stm_res = np.where(stm == 0, white_res, 1.0 - white_res)

    return stm_feat, opp_feat, offsets, out_buckets, stm_score, stm_res


class ReaperV2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.ft = nn.EmbeddingBag(V2_INPUTS, NNUE_HIDDEN, mode="sum", sparse=False)
        self.ft_bias = nn.Parameter(torch.zeros(NNUE_HIDDEN))
        self.psqt = nn.EmbeddingBag(V2_INPUTS, OUT_BUCKETS, mode="sum", sparse=False)
        self.out_w = nn.Parameter(torch.empty(OUT_BUCKETS, 2 * NNUE_HIDDEN))
        self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

        nn.init.normal_(self.ft.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.out_w, mean=0.0, std=0.04)
        nn.init.zeros_(self.psqt.weight)
        with torch.no_grad():
            prior = [0.22, 0.80, 0.85, 1.25, 2.40, 0.0]
            for kb in range(KING_BUCKETS):
                for pt in range(6):
                    for sq in range(64):
                        self.psqt.weight[kb * 768 + pt * 64 + sq, :] = prior[pt]
                        self.psqt.weight[kb * 768 + 384 + pt * 64 + sq, :] = -prior[pt]

    def forward(self, stm_feat, opp_feat, offsets, out_buckets):
        acc_stm = self.ft(stm_feat, offsets) + self.ft_bias
        acc_opp = self.ft(opp_feat, offsets) + self.ft_bias

        h_stm = torch.clamp(acc_stm, 0.0, 1.0)
        h_opp = torch.clamp(acc_opp, 0.0, 1.0)
        h = torch.cat([h_stm * h_stm, h_opp * h_opp], dim=1)

        ow = self.out_w[out_buckets]
        ob = self.out_b[out_buckets]
        nn_out = (h * ow).sum(dim=1) + ob

        ps_stm = self.psqt(stm_feat, offsets)
        ps_opp = self.psqt(opp_feat, offsets)
        b_idx = torch.arange(len(out_buckets), device=out_buckets.device)
        psqt_out = 0.5 * (ps_stm[b_idx, out_buckets] - ps_opp[b_idx, out_buckets])

        return (nn_out + psqt_out) * NNUE_SCALE

    @torch.no_grad()
    def clamp_weights(self):
        self.ft.weight.clamp_(-1.98, 1.98)
        self.ft_bias.clamp_(-1.98, 1.98)
        self.psqt.weight.clamp_(-16.0, 16.0)
        self.out_w.clamp_(-1.95, 1.95)
        self.out_b.clamp_(-1.95, 1.95)

    @torch.no_grad()
    def export_rnue(self, out_path):
        ft_w  = torch.round(self.ft.weight.detach().cpu() * NNUE_QA).clamp(-32767, 32767).to(torch.int16).numpy()
        ft_b  = torch.round(self.ft_bias.detach().cpu() * NNUE_QA).clamp(-32767, 32767).to(torch.int16).numpy()
        ps_w  = torch.round(self.psqt.weight.detach().cpu() * NNUE_QB).clamp(-32767, 32767).to(torch.int16).numpy()
        out_w = torch.round(self.out_w.detach().cpu() * NNUE_QB).clamp(-32767, 32767).to(torch.int16).numpy()
        out_b = torch.round(self.out_b.detach().cpu() * (NNUE_QA * NNUE_QB)).clamp(-32767, 32767).to(torch.int16).numpy()

        tmp = Path(str(out_path) + ".tmp")
        with open(tmp, "wb") as f:
            f.write(b"RNU2")
            f.write(struct.pack("<4I", 2, KING_BUCKETS, NNUE_HIDDEN, OUT_BUCKETS))
            f.write(ft_w.astype("<i2").tobytes())
            f.write(ft_b.astype("<i2").tobytes())
            f.write(ps_w.astype("<i2").tobytes())
            f.write(out_w.astype("<i2").tobytes())
            f.write(out_b.astype("<i2").tobytes())
        os.replace(tmp, out_path)


def reaper_wdl_loss(pred_cp, target_cp, target_res, wdl_lambda=0.80, k_scale=360.0):
    pred_w = torch.sigmoid(pred_cp / k_scale)
    eval_w = torch.sigmoid(target_cp / k_scale)
    target_w = wdl_lambda * eval_w + (1.0 - wdl_lambda) * target_res
    return torch.mean((pred_w - target_w) ** 2)


@torch.no_grad()
def update_ema(ema_model, model, decay=0.992):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.mul_(decay).add_(p, alpha=1.0 - decay)


def save_checkpoint(ckpt_path, model, ema_model, optimizer, meta):
    tmp = Path(str(ckpt_path) + ".tmp")
    torch.save({
        "arch": "RNU2",
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "meta": meta,
    }, tmp)
    os.replace(tmp, ckpt_path)


def load_checkpoint(ckpt_path, model, ema_model, optimizer, device):
    if not Path(ckpt_path).exists():
        return {"cycle": 0, "total_steps": 0, "best_loss": 999.0}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ckpt.get("arch") != "RNU2":
        print("[WARN] Legacy V1 checkpoint ignored; initializing fresh V2 (RNU2) network.", flush=True)
        return {"cycle": 0, "total_steps": 0, "best_loss": 999.0}
    model.load_state_dict(ckpt["model"])
    ema_model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
    except Exception:
        pass
    return ckpt.get("meta", {"cycle": 0, "total_steps": 0, "best_loss": 999.0})


def train_epochs(model, ema_model, optimizer, data_path, device, epochs, batch_size,
                 max_positions, wdl_lambda, lr, meta, deadline=None):
    file_sz = Path(data_path).stat().st_size
    n_total = file_sz // SAMPLE_BYTES
    if n_total < 64:
        print(f"[SKIP] Too few positions ({n_total}) in {data_path}", flush=True)
        return 999.0

    mm = np.memmap(data_path, dtype=SAMPLE_DTYPE, mode="r", shape=(n_total,))
    use_n = min(n_total, max_positions)
    start_idx = n_total - use_n

    for g in optimizer.param_groups:
        g["lr"] = lr

    model.train()
    last_loss = 999.0
    for ep in range(1, epochs + 1):
        if STOP_REQUESTED or (deadline and time.time() >= deadline):
            break
        perm = np.random.permutation(use_n) + start_idx
        ep_loss = 0.0
        batches = 0
        t0 = time.time()

        for i in range(0, use_n, batch_size):
            if STOP_REQUESTED or (deadline and time.time() >= deadline):
                break
            idx = perm[i:i + batch_size]
            if len(idx) < 32:
                continue
            batch_np = np.array(mm[idx])
            stm_f, opp_f, offs, obs, sc, res = decode_batch_sparse(batch_np)

            t_stm = torch.from_numpy(stm_f).to(device, non_blocking=True)
            t_opp = torch.from_numpy(opp_f).to(device, non_blocking=True)
            t_off = torch.from_numpy(offs).to(device, non_blocking=True)
            t_obs = torch.from_numpy(obs).to(device, non_blocking=True)
            t_sc  = torch.from_numpy(sc).to(device, non_blocking=True)
            t_res = torch.from_numpy(res).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(t_stm, t_opp, t_off, t_obs)
            loss = reaper_wdl_loss(pred, t_sc, t_res, wdl_lambda=wdl_lambda)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.clamp_weights()
            update_ema(ema_model, model, decay=0.992)

            ep_loss += float(loss.item())
            batches += 1
            meta["total_steps"] += 1

        if batches > 0:
            last_loss = ep_loss / batches
            dt = max(time.time() - t0, 1e-3)
            print(f"      Epoch {ep:02d}/{epochs:02d} | WDL Loss: {last_loss:.5f} | LR: {lr:.2e} | {use_n / dt:,.0f} pos/s", flush=True)

    del mm
    return last_loss


def main():
    p = argparse.ArgumentParser(description="Reaper 2.0 GM-Killer V2 NNUE Trainer")
    p.add_argument("--data", type=str, default="reaper_v2_data.bin")
    p.add_argument("--ckpt", type=str, default="reaper_v2_state.pt")
    p.add_argument("--out",  type=str, default="reaper.rnue")
    p.add_argument("--engine", type=str, default="./reaper")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--max-positions", type=int, default=6_000_000)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr", type=float, default=1.5e-4)
    p.add_argument("--wdl-lambda", type=float, default=0.82)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--games", type=int, default=80)
    p.add_argument("--nodes", type=int, default=12000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-minutes", type=float, default=600.0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Reaper 2.0 V2 NNUE Trainer | Device: {device} ===", flush=True)

    model = ReaperV2Net().to(device)
    ema_model = copy.deepcopy(model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    meta = load_checkpoint(args.ckpt, model, ema_model, optimizer, device)

    deadline = (time.time() + args.max_minutes * 60.0) if args.max_minutes > 0 else None

    for c in range(1, args.cycles + 1):
        if STOP_REQUESTED or (deadline and time.time() >= deadline):
            break
        meta["cycle"] += 1

        if not args.train_only:
            if not Path(args.out).exists():
                ema_model.export_rnue(args.out)
            cmd = [args.engine, "datagen", str(args.games), str(args.nodes),
                   str(args.threads), args.data, args.out]
            print(f"[Cycle {meta['cycle']}] Self-Play Datagen: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

        progress = min(1.0, (c - 1) / max(1, args.cycles - 1)) if args.cycles > 1 else 0.0
        cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

        loss = train_epochs(
            model, ema_model, optimizer, args.data, device,
            epochs=args.epochs, batch_size=args.batch_size,
            max_positions=args.max_positions, wdl_lambda=args.wdl_lambda,
            lr=cur_lr, meta=meta, deadline=deadline
        )
        if loss < meta["best_loss"]:
            meta["best_loss"] = loss

        save_checkpoint(args.ckpt, model, ema_model, optimizer, meta)
        ema_model.export_rnue(args.out)
        sz = Path(args.out).stat().st_size
        print(f"[SAVED] Cycle #{meta['cycle']} | Best Loss: {meta['best_loss']:.5f} | Exported {args.out} ({sz:,} bytes)", flush=True)

        if args.train_only:
            break

if __name__ == "__main__":
    main()
