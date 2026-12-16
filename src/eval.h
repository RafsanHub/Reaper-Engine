#pragma once
// Reaper 1.1.0 Pro Evaluation: Fast Incremental NNUE + Stockfish Scaling + Dynamic Aggression Hybrid.

#include "board.h"
#include "nnue.h"

int evaluate(const Board& b, const NNUE::Accumulator* acc = nullptr);
