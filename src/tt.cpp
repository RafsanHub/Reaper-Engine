#include "tt.h"
#include <algorithm>
#include <cstring>

TranspositionTable tt;

void TranspositionTable::resize(int mb) {
    size_t bytes = (size_t)std::clamp(mb, 1, 4096) * 1024ULL * 1024ULL;
    size_t count = std::max<size_t>(1, bytes / sizeof(TTCluster));
    size_t pow2  = 1;
    while ((pow2 << 1) <= count) pow2 <<= 1;
    clusters.assign(pow2, TTCluster{});
    mask = pow2 - 1;
    generation = 0;
}

void TranspositionTable::clear() {
    if (!clusters.empty())
        std::memset(clusters.data(), 0, clusters.size() * sizeof(TTCluster));
    generation = 0;
}

bool TranspositionTable::probe(U64 key, TTEntry& out) const {
    if (clusters.empty()) return false;
    const TTCluster& cl = clusters[key & mask];
    uint32_t k32 = (uint32_t)(key >> 32);
    for (int i = 0; i < 4; i++) {
        const TTEntry& e = cl.entries[i];
        if (e.key32 == k32 && (e.meta & 3) != TT_NONE) {
            out = e;
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(U64 key, Move best_move, int score, int static_eval, int depth,
                               uint8_t flag, bool tt_pv, int ply) {
    if (clusters.empty()) return;
    TTCluster& cl = clusters[key & mask];
    uint32_t k32  = (uint32_t)(key >> 32);

    int replace_idx = 0;
    int lowest_prio = 1000000;

    for (int i = 0; i < 4; i++) {
        TTEntry& e = cl.entries[i];
        if (e.key32 == k32 || (e.meta & 3) == TT_NONE) {
            replace_idx = i;
            break;
        }
        int age_diff = (int)((generation - entry_age(e)) & 31);
        int prio = (int)e.depth - age_diff * 4;
        if (prio < lowest_prio) {
            lowest_prio = prio;
            replace_idx = i;
        }
    }

    TTEntry& target = cl.entries[replace_idx];
    bool same_pos = (target.key32 == k32 && (target.meta & 3) != TT_NONE);
    bool allow_replace = !same_pos
                      || entry_age(target) != generation
                      || (depth > 0 && (flag == TT_EXACT || depth + 3 >= target.depth))
                      || (depth <= 0 && target.depth <= depth);
    if (allow_replace) {
        if (best_move != 0 || !same_pos) target.best_move = best_move;
        target.key32       = k32;
        target.score       = (int16_t)score_to_tt(score, ply);
        target.static_eval = (int16_t)std::clamp(static_eval, -INF, INF);
        target.depth       = (int8_t)std::clamp(depth, -1, 127);
        target.meta        = (uint8_t)((generation << 3) | (tt_pv ? 4 : 0) | (flag & 3));
    }
}

int TranspositionTable::hashfull() const {
    if (clusters.size() < 250) return 0;
    int used = 0;
    for (int i = 0; i < 250; i++) {
        for (int j = 0; j < 4; j++) {
            const TTEntry& e = clusters[i].entries[j];
            if ((e.meta & 3) != TT_NONE && entry_age(e) == generation) used++;
        }
    }
    return used;
}
