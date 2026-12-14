#include "tt.h"
#include <algorithm>

TranspositionTable tt;

void TranspositionTable::resize(int mb) {
    size_t bytes = (size_t)std::clamp(mb, 1, 4096) * 1024ULL * 1024ULL;
    size_t count = bytes / sizeof(TTEntry), pow2 = 1;
    while ((pow2 << 1) <= count) pow2 <<= 1;
    table.assign(pow2, {0, 0, 0, 0, 0});
    mask = pow2 - 1;
    generation = 0;
}

void TranspositionTable::clear() {
    std::fill(table.begin(), table.end(), TTEntry{0, 0, 0, 0, 0});
    generation = 0;
}

bool TranspositionTable::probe(U64 key, TTEntry& out) const {
    if (table.empty()) return false;
    const TTEntry& e = table[key & mask];
    if (e.key == key && (e.flag_age & 3) != TT_NONE) { out = e; return true; }
    return false;
}

void TranspositionTable::store(U64 key, Move best_move, int score, int depth, uint8_t flag, int ply) {
    if (table.empty()) return;
    TTEntry& e = table[key & mask];
    uint8_t old_age = e.flag_age >> 2;
    if (e.key != key || old_age != generation || depth >= e.depth - 2 || flag == TT_EXACT) {
        if (best_move != 0 || e.key != key) e.best_move = best_move;
        e.key = key;
        e.score = (int16_t)score_to_tt(score, ply);
        e.depth = (int8_t)depth;
        e.flag_age = (uint8_t)((generation << 2) | (flag & 3));
    }
}

int TranspositionTable::hashfull() const {
    if (table.size() < 1000) return 0;
    int used = 0;
    for (int i = 0; i < 1000; i++)
        if ((table[i].flag_age & 3) != TT_NONE && (table[i].flag_age >> 2) == generation) used++;
    return used;
}
