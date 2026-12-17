#pragma once
// Reaper 2.0 — 4-Slot Cache-Line Bucketed Transposition Table with Static Eval & PV flags.

#include "types.h"
#include <vector>
#include <cstddef>

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };

struct TTEntry {
    uint32_t key32;       // Upper 32 bits of Zobrist hash
    Move     best_move;   // 32-bit encoded move
    int16_t  score;       // Mate-normalized search score
    int16_t  static_eval; // Raw static evaluation cache (or INF if unavailable)
    int8_t   depth;       // Search depth
    uint8_t  meta;        // bits 0..1: flag, bit 2: tt_pv, bits 3..7: generation (0..31)
    uint16_t pad;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

struct alignas(64) TTCluster {
    TTEntry entries[4];
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must fit one 64-byte cache line");

class TranspositionTable {
public:
    void resize(int mb);
    void clear();
    void new_search() { generation = (generation + 1) & 31; }
    bool probe(U64 key, TTEntry& out) const;
    void store(U64 key, Move best_move, int score, int static_eval, int depth,
               uint8_t flag, bool tt_pv, int ply);
    int hashfull() const;

    static inline uint8_t entry_flag(const TTEntry& e) { return e.meta & 3; }
    static inline bool    entry_pv(const TTEntry& e)   { return (e.meta & 4) != 0; }
    static inline uint8_t entry_age(const TTEntry& e)  { return e.meta >> 3; }
    static inline int score_to_tt(int s, int ply)   { return (s > MATE_BOUND) ? (s + ply) : (s < -MATE_BOUND ? (s - ply) : s); }
    static inline int score_from_tt(int s, int ply) { return (s > MATE_BOUND) ? (s - ply) : (s < -MATE_BOUND ? (s + ply) : s); }

private:
    std::vector<TTCluster> clusters;
    size_t mask = 0;
    uint8_t generation = 0;
};

extern TranspositionTable tt;
