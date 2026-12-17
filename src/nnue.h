#pragma once
// Reaper 3.0 Apex V3 NNUE (100% Original Architecture):
// - V3 ("RNU3", 15.13 MB): (10 King Buckets x 768 -> 1024)x2 Pairwise CReLU + 8 Output Buckets + Incremental PSQT
// - V2 ("RNU2",  3.06 MB): ( 4 King Buckets x 768 ->  512)x2 SCReLU + 8 Output Buckets + Incremental PSQT
// - V1 (Legacy,  789  KB): (768 -> 512)x2 SCReLU
// - Per-thread Finny Accumulator Cache (AVX2 & 4-way unrolled ARM64 NEON SIMD)

#include "board.h"
#include <cstdint>
#include <string>

namespace NNUE {

constexpr int V1_INPUT_SIZE    = 768;
constexpr int V2_KING_BUCKETS  = 4;
constexpr int V2_INPUT_SIZE    = V2_KING_BUCKETS * 768;  // 3072
constexpr int V2_HIDDEN_SIZE   = 512;

constexpr int V3_KING_BUCKETS  = 10;
constexpr int V3_INPUT_SIZE    = V3_KING_BUCKETS * 768;  // 7680
constexpr int V3_HIDDEN_SIZE   = 1024;
constexpr int V3_PAIR_SIZE     = V3_HIDDEN_SIZE / 2;     // 512

constexpr int MAX_KING_BUCKETS = V3_KING_BUCKETS;
constexpr int MAX_HIDDEN_SIZE  = V3_HIDDEN_SIZE;
constexpr int OUT_BUCKETS      = 8;

constexpr int QA    = 255;
constexpr int QB    = 64;
constexpr int SCALE = 400;

struct alignas(64) Accumulator {
    int16_t v[2][MAX_HIDDEN_SIZE];
    int32_t psqt[2][OUT_BUCKETS];
    uint8_t kstate[2]; // (king_bucket << 1) | hmirror
};

struct alignas(64) FinnyEntry {
    int16_t v[MAX_HIDDEN_SIZE];
    int32_t psqt[OUT_BUCKETS];
    U64     bitboards[12];
};

struct FinnyCache {
    FinnyEntry entries[2][MAX_KING_BUCKETS * 2];
    uint64_t   epoch = 0;
    void reset();
};

extern bool     loaded;
extern int      net_version; // 0=none, 1=V1 legacy, 2=V2 RNU2, 3=V3 RNU3 Pairwise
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
