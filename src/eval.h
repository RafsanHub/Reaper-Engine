#pragma once
// Reaper 2.0 GM-Killer Evaluation: Incremental V2 NNUE + Dynamic Scaling + Original HCE Fallback.

#include "board.h"
#include "nnue.h"

int evaluate(const Board& b, const NNUE::Accumulator* acc = nullptr, int optimism = 0);
