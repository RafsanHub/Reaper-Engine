#pragma once
// Phase 2 Ready: (768 -> 512)x2 -> 1 SCReLU NNUE Evaluator (Bullet Trainer Compatible).
// Train with Bullet on GPU/supercomputer, export reaper.rnue, set UseNNUE=true -> 3000+ Elo.

#include "board.h"
#include <string>

namespace NNUE {
constexpr int INPUT_SIZE  = 768;
constexpr int HIDDEN_SIZE = 512;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

extern bool loaded;
bool load_network(const std::string& path);
int evaluate(const Board& b);
} // namespace NNUE
