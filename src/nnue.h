#pragma once
// Reaper 1.1.0 Pro NNUE: (768 -> 512)x2 -> 1 SCReLU with Incremental Accumulator + AVX2/NEON SIMD.
// 100% binary compatible with Reaper 1.0.0 `reaper.rnue` (789,506 bytes).

#include "board.h"
#include <cstdint>
#include <string>

namespace NNUE {

constexpr int INPUT_SIZE  = 768;
constexpr int HIDDEN_SIZE = 512;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

struct alignas(64) Accumulator {
    int16_t v[2][HIDDEN_SIZE];
};

extern bool loaded;

bool load_network(const std::string& path);
bool load_embedded();

void refresh(Accumulator& acc, const Board& b);
void apply_move(const Accumulator& prev, Accumulator& next, const Board& before, Move m);
int  evaluate_acc(const Accumulator& acc, int side);
int  evaluate(const Board& b);

} // namespace NNUE
