#!/usr/bin/env python3
"""Quick Head-to-Head Verification Match (Reaper 2.0 V2 NNUE vs HCE fallback)."""
import argparse
import subprocess

OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4"],
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"],
]

def start_eng(path, use_nnue, eval_file):
    p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    p.stdin.write("uci\n")
    p.stdin.write("setoption name OwnBook value false\n")
    p.stdin.write(f"setoption name Use NNUE value {'true' if use_nnue else 'false'}\n")
    if use_nnue and eval_file:
        p.stdin.write(f"setoption name EvalFile value {eval_file}\n")
    p.stdin.write("isready\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line or "readyok" in line:
            break
    return p

def get_move(p, moves, movetime_ms):
    pos = "position startpos" + ((" moves " + " ".join(moves)) if moves else "")
    p.stdin.write(pos + "\n")
    p.stdin.write(f"go movetime {movetime_ms}\n")
    p.stdin.flush()
    last_cp = 0
    while True:
        line = p.stdout.readline()
        if not line:
            return "0000", 0
        if " score cp " in line:
            pts = line.split()
            last_cp = int(pts[pts.index("cp") + 1])
        elif " score mate " in line:
            pts = line.split()
            m = int(pts[pts.index("mate") + 1])
            last_cp = 20000 if m > 0 else -20000
        elif line.startswith("bestmove "):
            return line.split()[1], last_cp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./reaper")
    ap.add_argument("--eval-file", default="reaper.rnue")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--movetime", type=int, default=80)
    args = ap.parse_args()

    eng_nn = start_eng(args.engine, True, args.eval_file)
    eng_hc = start_eng(args.engine, False, "")

    w_nn, d_cnt, l_nn = 0, 0, 0
    for g in range(args.games):
        nn_is_white = (g % 2 == 0)
        moves = list(OPENINGS[(g // 2) % len(OPENINGS)])
        for e in (eng_nn, eng_hc):
            e.stdin.write("ucinewgame\nisready\n")
            e.stdin.flush()
            while "readyok" not in e.stdout.readline():
                pass

        res = 0.5
        win_streak = 0
        for ply in range(180):
            white_turn = (len(moves) % 2 == 0)
            mover_is_nn = (white_turn == nn_is_white)
            bm, sc = get_move(eng_nn if mover_is_nn else eng_hc, moves, args.movetime)
            if bm == "0000":
                res = 0.0 if mover_is_nn else 1.0
                break
            moves.append(bm)
            nn_sc = sc if mover_is_nn else -sc
            if abs(nn_sc) >= 900:
                win_streak += 1
                if win_streak >= 4:
                    res = 1.0 if nn_sc > 0 else 0.0
                    break
            else:
                win_streak = 0
        if res == 1.0: w_nn += 1
        elif res == 0.0: l_nn += 1
        else: d_cnt += 1
        print(f"Game {g+1:2d}/{args.games} | NNUE={'W' if nn_is_white else 'B'} | Score: +{w_nn} ={d_cnt} -{l_nn}", flush=True)

    for e in (eng_nn, eng_hc):
        e.stdin.write("quit\n")
        e.stdin.flush()
        e.wait(timeout=3)
    pct = 100.0 * (w_nn + 0.5 * d_cnt) / max(1, args.games)
    print(f"\nFINAL MATCH: Reaper 2.0 V2 NNUE vs HCE => +{w_nn} ={d_cnt} -{l_nn} ({pct:.1f}%)")

if __name__ == "__main__":
    main()
