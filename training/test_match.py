#!/usr/bin/env python3
"""1-Click Arena: Tests Trained reaper.rnue (NNUE) vs Phase-1 HCE (Old Reaper) right on your PC!"""
import math
import platform
import random
import sys
from pathlib import Path

import chess
import chess.engine

def play_match(work_dir: Path, games: int = 16, movetime: float = 0.08):
    exe = work_dir / ("reaper.exe" if platform.system() == "Windows" else "reaper")
    rnue = work_dir / "reaper.rnue"
    if not exe.exists():
        print(f"[ERROR] Engine not found: {exe}")
        return
    if not rnue.exists():
        print(f"[ERROR] Trained brain not found: {rnue}")
        return

    print("=" * 64)
    print("   REAPER 1.1.0 PRO ARENA: NEW NNUE vs OLD PHASE-1 HCE")
    print("=" * 64)
    print(f"  Games: {games} | Time/move: {int(movetime*1000)} ms | Brain: {rnue.name}\n")

    eng_nnue = chess.engine.SimpleEngine.popen_uci(str(exe))
    eng_hce  = chess.engine.SimpleEngine.popen_uci(str(exe))

    eng_nnue.configure({"OwnBook": False, "UseNNUE": True,  "EvalFile": str(rnue), "Aggression": 135})
    eng_hce.configure( {"OwnBook": False, "UseNNUE": False, "Aggression": 135})

    wins = draws = losses = 0
    rng = random.Random(2026)

    try:
        for g in range(games):
            board = chess.Board()
            # 6 random opening plies for varied games
            for _ in range(6):
                legal = list(board.legal_moves)
                if not legal:
                    break
                board.push(rng.choice(legal))

            nnue_is_white = (g % 2 == 0)
            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
                eng = eng_nnue if (board.turn == chess.WHITE) == nnue_is_white else eng_hce
                res = eng.play(board, chess.engine.Limit(time=movetime))
                if res.move is None:
                    break
                board.push(res.move)

            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                draws += 1
                tag = "DRAW"
            elif (outcome.winner == chess.WHITE) == nnue_is_white:
                wins += 1
                tag = "NNUE WIN!"
            else:
                losses += 1
                tag = "HCE Win"

            print(f"  Game {g+1:2d}/{games} ({'NNUE=White' if nnue_is_white else 'NNUE=Black'}) -> {tag:10s} | Score: +{wins} ={draws} -{losses}", flush=True)
    finally:
        eng_nnue.quit()
        eng_hce.quit()

    score_pct = (wins + 0.5 * draws) / max(1, games)
    if 0.01 < score_pct < 0.99:
        elo = -400.0 * math.log10(1.0 / score_pct - 1.0)
        elo_str = f"{elo:+.0f} Elo"
    else:
        elo_str = "+400+ Elo" if score_pct >= 0.99 else "-400- Elo"

    print("\n" + "=" * 64)
    print(f"  FINAL RESULT: NNUE +{wins} ={draws} -{losses} ({score_pct*100:.1f}%) | Est: {elo_str}")
    print("=" * 64)

if __name__ == "__main__":
    play_match(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(".").resolve())
