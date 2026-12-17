#!/usr/bin/env python3
"""
Reaper 2.0 — Multi-Core GM Teacher Data Generator (Kaggle / Linux / PC)
- Runs persistent multi-core UCI teacher workers (e.g. Stockfish on Kaggle)
- Starts games from sound GM & sharp attacking openings (+2..3 exploratory plies)
- Filters out in-check & tactical-capture positions so V2 NNUE learns zero-blunder static eval
- Appends exact 40-byte Reaper TrainSample records to `reaper_v2_data.bin`
"""

import argparse
import multiprocessing as mp
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

try:
    import chess
except ImportError:
    print("ERROR: python-chess not installed. Run: pip install -q python-chess", file=sys.stderr)
    sys.exit(1)

GM_OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8",
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 e8g8 c2c3 d7d5",
    "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 f8e7 d1e2 e4d6",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 b2b4 c5b4 c2c3 b4a5 d2d4 e5d4",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d4 e5d4 e1g1 f6e4 f1e1 d7d5",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6 e4e5 d8e7",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 f8c5 c1e3 d8f6 c2c3 g8e7",
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5 f1d3",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1g5 e7e6 f2f4",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6 c1e3 f8g7 f2f3 e8g8 d1d2",
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6 c1g5",
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6 b1c3 d8c7 c1e3 a7a6",
    "e2e4 c7c5 g1f3 b8c6 f1b5 g7g6 e1g1 f8g7 c2c3 g8f6",
    "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4 g1f3 b8c6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5 a2a3 b4c3 b2c3 g8e7",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 e4e5 f6d7 f2f4 c7c5 g1f3",
    "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6 e4e5 f6d7 f1d3 c7c5",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6",
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 f2f4 f8g7 g1f3 e8g8",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 f8e7 e2e3 c7c6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 g1f3 f8b4 c1g5 h7h6",
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 c1g5 h7h6 g5h4 d5c4 e2e4",
    "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7 g1f3 e8g8 e1g1 d5c4",
    "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6 b1d2 e7e6",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 d1c2 e8g8 a2a3 b4c3 c2c3",
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8a6 b2b3 f8b4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 f2f3 e8g8 c1e3 e7e5",
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7",
    "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6 e2e4 g7g6",
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5 c4b5 a7a6 b5a6 g7g6 b1c3 c8a6",
    "d2d4 f7f5 g2g3 g8f6 f1g2 g7g6 g1f3 f8g7 e1g1 e8g8 c2c4 d7d6",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2",
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d4 e8g8 c2c4",
]

PIECE_CODE = {
    (chess.PAWN,   chess.WHITE): 1, (chess.KNIGHT, chess.WHITE): 2,
    (chess.BISHOP, chess.WHITE): 3, (chess.ROOK,   chess.WHITE): 4,
    (chess.QUEEN,  chess.WHITE): 5, (chess.KING,   chess.WHITE): 6,
    (chess.PAWN,   chess.BLACK): 7, (chess.KNIGHT, chess.BLACK): 8,
    (chess.BISHOP, chess.BLACK): 9, (chess.ROOK,   chess.BLACK): 10,
    (chess.QUEEN,  chess.BLACK): 11, (chess.KING,  chess.BLACK): 12,
}


def pack_chess_board(board: chess.Board, white_score: int, result: int, ply: int) -> bytes:
    b32 = bytearray(32)
    for sq in range(0, 64, 2):
        p0 = board.piece_at(sq)
        p1 = board.piece_at(sq + 1)
        lo = PIECE_CODE[(p0.piece_type, p0.color)] if p0 else 0
        hi = PIECE_CODE[(p1.piece_type, p1.color)] if p1 else 0
        b32[sq >> 1] = lo | (hi << 4)
    sc = max(-30000, min(30000, int(white_score)))
    stm = 0 if board.turn == chess.WHITE else 1
    return bytes(b32) + struct.pack("<hBBHH", sc, stm, result, min(65535, ply), 0)


class PersistentUCI:
    def __init__(self, engine_path: str, hash_mb: int = 32):
        self.proc = subprocess.Popen(
            [engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("setoption name Threads value 1")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Teacher engine terminated unexpectedly")
            if token in line:
                return

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def analyze(self, fen: str, nodes: int = 0, depth: int = 0):
        self._send(f"position fen {fen}")
        if nodes > 0:
            self._send(f"go nodes {nodes}")
        else:
            self._send(f"go depth {depth}")
        last_score = 0
        best_move = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            if " score cp " in line:
                parts = line.split()
                idx = parts.index("cp")
                last_score = int(parts[idx + 1])
            elif " score mate " in line:
                parts = line.split()
                idx = parts.index("mate")
                m = int(parts[idx + 1])
                last_score = 20000 if m > 0 else -20000
            elif line.startswith("bestmove "):
                best_move = line.split()[1]
                break
        return best_move, last_score

    def close(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def _worker_generate(args_tuple):
    wid, engine_path, num_games, nodes, depth, seed, tmp_out, deadline = args_tuple
    rng = random.Random(seed + wid * 99991)
    eng = PersistentUCI(engine_path, hash_mb=32)
    total_pos = 0
    games_done = 0

    with open(tmp_out, "ab") as f:
        for _ in range(num_games):
            if deadline and time.time() >= deadline:
                break
            eng.new_game()
            board = chess.Board()

            if rng.random() < 0.80:
                line = rng.choice(GM_OPENINGS).split()
                k = rng.randint(4, min(len(line), 12))
                for u in line[:k]:
                    mv = chess.Move.from_uci(u)
                    if mv in board.legal_moves:
                        board.push(mv)
                extra = rng.randint(2, 3)
            else:
                extra = rng.randint(7, 8)

            aborted = False
            for _ in range(extra):
                legals = list(board.legal_moves)
                if not legals or board.is_game_over():
                    aborted = True
                    break
                board.push(rng.choice(legals))
            if aborted or board.is_game_over():
                continue

            game_samples = []
            win_streak = 0
            draw_streak = 0
            result = 1

            for ply in range(220):
                if board.is_game_over(claim_draw=True):
                    res_str = board.result(claim_draw=True)
                    result = 2 if res_str == "1-0" else (0 if res_str == "0-1" else 1)
                    break

                bm_uci, stm_score = eng.analyze(board.fen(), nodes=nodes, depth=depth)
                if not bm_uci or bm_uci == "(none)" or bm_uci == "0000":
                    result = 0 if board.turn == chess.WHITE else 2
                    break
                mv = chess.Move.from_uci(bm_uci)
                if mv not in board.legal_moves:
                    break

                white_score = stm_score if board.turn == chess.WHITE else -stm_score

                if (ply >= 2 and not board.is_check()
                        and not board.is_capture(mv) and mv.promotion is None
                        and abs(white_score) < 3500):
                    game_samples.append((board.copy(stack=False), white_score, board.ply()))

                if abs(white_score) >= 1200:
                    win_streak += 1
                    draw_streak = 0
                    if win_streak >= 4:
                        result = 2 if white_score > 0 else 0
                        break
                elif abs(white_score) <= 15 and ply >= 45:
                    draw_streak += 1
                    win_streak = 0
                    if draw_streak >= 8:
                        result = 1
                        break
                else:
                    win_streak = 0
                    draw_streak = 0

                board.push(mv)

            if game_samples:
                buf = bytearray()
                for b_copy, wsc, b_ply in game_samples:
                    buf.extend(pack_chess_board(b_copy, wsc, result, b_ply))
                f.write(buf)
                total_pos += len(game_samples)
            games_done += 1

    eng.close()
    return games_done, total_pos


def find_teacher_engine(explicit_path: str = "") -> str:
    candidates = [explicit_path, shutil.which("stockfish"), "/usr/games/stockfish",
                  "/usr/bin/stockfish", "./stockfish", "./stockfish_teacher"]
    for c in candidates:
        if c and Path(c).exists() and os.access(c, os.X_OK):
            return str(c)
    raise FileNotFoundError("Teacher UCI engine not found! Install via: apt-get install -y stockfish")


def main():
    p = argparse.ArgumentParser(description="Reaper 2.0 Multi-Core GM Teacher Data Generator")
    p.add_argument("--engine", type=str, default="")
    p.add_argument("--out", type=str, default="reaper_v2_data.bin")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--nodes", type=int, default=8000)
    p.add_argument("--depth", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument("--max-minutes", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=int(time.time()) & 0xFFFFFF)
    args = p.parse_args()

    engine_path = find_teacher_engine(args.engine)
    deadline = (time.time() + args.max_minutes * 60.0) if args.max_minutes > 0 else None
    n_workers = max(1, min(args.workers, args.games))
    per_w = [args.games // n_workers + (1 if i < args.games % n_workers else 0) for i in range(n_workers)]

    t0 = time.time()
    tmp_files = [f"{args.out}.w{i}.tmp" for i in range(n_workers)]
    for tf in tmp_files:
        if Path(tf).exists():
            Path(tf).unlink()

    tasks = [(i, engine_path, per_w[i], args.nodes, args.depth, args.seed, tmp_files[i], deadline)
             for i in range(n_workers)]

    print(f"[TeacherGen] Engine: {engine_path} | Workers: {n_workers} | Games: {args.games} | Nodes: {args.nodes}", flush=True)
    with mp.Pool(n_workers) as pool:
        results = pool.map(_worker_generate, tasks)

    tot_g = sum(r[0] for r in results)
    tot_p = sum(r[1] for r in results)

    with open(args.out, "ab") as master:
        for tf in tmp_files:
            if Path(tf).exists():
                with open(tf, "rb") as sf:
                    shutil.copyfileobj(sf, master)
                Path(tf).unlink()

    dt = max(time.time() - t0, 1e-3)
    tot_mb = Path(args.out).stat().st_size / (1024 * 1024)
    print(f"[TeacherGen] Done! +{tot_g} games, +{tot_p:,} quiet GM pos ({tot_p/dt:.0f} pos/s) | Total file: {tot_mb:.1f} MB", flush=True)

if __name__ == "__main__":
    main()
