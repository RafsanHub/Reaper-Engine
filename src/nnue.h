#pragma once
// Reaper 2.0 GM-Killer NNUE:
// - V2 ("RNU2", 3.06 MB): (4 King Buckets x 768 -> 512)x2 SCReLU + 8 Output Buckets + Incremental PSQT
// - Per-thread Finny Accumulator Cache for fast king-bucket & mirror transitions
// - Automatic backward-compatible fallback for V1 legacy reaper.rnue (789,506 bytes)

#include "board.h"
#include <cstdint>
#include <string>

namespace NNUE {

constexpr int V1_INPUT_SIZE = 768;
constexpr int KING_BUCKETS  = 4;
constexpr int V2_INPUT_SIZE = KING_BUCKETS * 768; // 3072
constexpr int HIDDEN_SIZE   = 512;
constexpr int OUT_BUCKETS   = 8;

constexpr int QA    = 255;
constexpr int QB    = 64;
constexpr int SCALE = 400;

struct alignas(64) Accumulator {
    int16_t v[2][HIDDEN_SIZE];
    int32_t psqt[2][OUT_BUCKETS];
    uint8_t kstate[2]; // (king_bucket << 1) | hmirror
};

struct alignas(64) FinnyEntry {
    int16_t v[HIDDEN_SIZE];
    int32_t psqt[OUT_BUCKETS];
    U64     bitboards[12];
};

struct FinnyCache {
    FinnyEntry entries[2][KING_BUCKETS * 2];
    uint64_t   epoch = 0;
    void reset();
};

extern bool     loaded;
extern int      net_version; // 0=none, 1=V1 legacy, 2=V2 King-Bucket+8OB+PSQT
extern uint64_t net_epoch;

bool load_network(const std::string& path);
bool load_embedded();

void refresh(Accumulator& acc, const Board& b, FinnyCache* cache = nullptr);
void apply_move(const Accumulator& prev, Accumulator& next,
                const Board& before, const Board& after, Move m,
                FinnyCache* cache = nullptr);
int  evaluate_acc(const Accumulator& acc, const Board& b);
int  evaluate(const Board& b);

} // namespace NNUE
