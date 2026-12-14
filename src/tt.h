#pragma once
// Hash Transposition Table with mate-distance normalization and generation aging.

#include "types.h"
#include <vector>
#include <cstddef>

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };

struct TTEntry {
    U64 key;
    Move best_move;
    int16_t score;
    int8_t depth;
    uint8_t flag_age; // low 2 bits = flag, high 6 bits = age
};

class TranspositionTable {
public:
    void resize(int mb);
    void clear();
    void new_search() { generation = (generation + 1) & 63; }
    bool probe(U64 key, TTEntry& out) const;
    void store(U64 key, Move best_move, int score, int depth, uint8_t flag, int ply);
    int hashfull() const;

    static inline uint8_t entry_flag(const TTEntry& e) { return e.flag_age & 3; }
    static inline int score_to_tt(int s, int ply)   { return (s > MATE_BOUND) ? (s + ply) : (s < -MATE_BOUND ? (s - ply) : s); }
    static inline int score_from_tt(int s, int ply) { return (s > MATE_BOUND) ? (s - ply) : (s < -MATE_BOUND ? (s + ply) : s); }

private:
    std::vector<TTEntry> table;
    size_t mask = 0;
    uint8_t generation = 0;
};

extern TranspositionTable tt;
