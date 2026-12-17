#pragma once
// Reaper 3.0 Apex V3 — Lockless XOR-Protected 64-byte Cluster Transposition Table
// 100% tear-free under multi-threaded Lazy SMP on ARM64 (Android) and x86_64 (Windows/Linux).

#include "types.h"
#include <atomic>
#include <vector>

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };

struct TTEntry {
    Move     best_move   = 0;
    int16_t  score       = 0;
    int16_t  static_eval = 0;
    int8_t   depth       = 0;
    uint8_t  meta        = 0; // bits 0..1: flag, bit 2: tt_pv, bits 3..7: generation (5 bits)
};

// 16-byte lockless atomic slot with 56-bit Zobrist hash verification:
//   payload       = best_move(24) | score(16) | static_eval(16) | meta(8)
//   key_depth_xor = ((key & ~0xFFULL) | depth_u8) ^ payload
struct TTSlot {
    std::atomic<uint64_t> key_depth_xor{0};
    std::atomic<uint64_t> payload{0};
};

struct alignas(64) TTCluster {
    TTSlot slots[4];
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must fit one 64-byte cache line");

class TranspositionTable {
public:
    void resize(int mb);
    void clear();
    void new_search() { generation = (generation + 1) & 31; }

    inline void prefetch(U64 key) const {
#if defined(__GNUC__) || defined(__clang__)
        if (!clusters.empty()) __builtin_prefetch(&clusters[key & mask]);
#else
        (void)key;
#endif
    }

    bool probe(U64 key, TTEntry& out) const;
    void store(U64 key, Move best_move, int score, int static_eval, int depth,
               uint8_t flag, bool tt_pv, int ply);
    int  hashfull() const;

    static inline uint8_t entry_flag(const TTEntry& e) { return e.meta & 3; }
    static inline bool    entry_pv(const TTEntry& e)   { return (e.meta & 4) != 0; }
    static inline uint8_t entry_age(const TTEntry& e)  { return e.meta >> 3; }

    static inline int score_to_tt(int score, int ply) {
        if (score >  MATE_BOUND) return score + ply;
        if (score < -MATE_BOUND) return score - ply;
        return score;
    }

    static inline int score_from_tt(int score, int ply) {
        if (score >  MATE_BOUND) return score - ply;
        if (score < -MATE_BOUND) return score + ply;
        return score;
    }

private:
    std::vector<TTCluster> clusters;
    size_t mask = 0;
    uint8_t generation = 0;
};

extern TranspositionTable tt;
