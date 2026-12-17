#include "tt.h"
#include <algorithm>

TranspositionTable tt;

static inline uint64_t pack_payload(Move best_move, int16_t score, int16_t static_eval, uint8_t meta) {
    return (uint64_t)(best_move & 0xFFFFFFU)
         | ((uint64_t)(uint16_t)score << 24)
         | ((uint64_t)(uint16_t)static_eval << 40)
         | ((uint64_t)meta << 56);
}

static inline void unpack_payload(uint64_t p, TTEntry& out) {
    out.best_move   = (Move)(p & 0xFFFFFFU);
    out.score       = (int16_t)(uint16_t)((p >> 24) & 0xFFFFU);
    out.static_eval = (int16_t)(uint16_t)((p >> 40) & 0xFFFFU);
    out.meta        = (uint8_t)((p >> 56) & 0xFFU);
}

static inline uint64_t key_tag(U64 key) {
    return key & 0xFFFFFFFFFFFFFF00ULL;
}

void TranspositionTable::resize(int mb) {
    size_t bytes = (size_t)std::clamp(mb, 1, 4096) * 1024ULL * 1024ULL;
    size_t count = std::max<size_t>(1, bytes / sizeof(TTCluster));
    size_t pow2  = 1;
    while ((pow2 << 1) <= count) pow2 <<= 1;
    clusters = std::vector<TTCluster>(pow2);
    mask = pow2 - 1;
    generation = 0;
}

void TranspositionTable::clear() {
    for (auto& cl : clusters) {
        for (int i = 0; i < 4; i++) {
            cl.slots[i].key_depth_xor.store(0, std::memory_order_relaxed);
            cl.slots[i].payload.store(0, std::memory_order_relaxed);
        }
    }
    generation = 0;
}

bool TranspositionTable::probe(U64 key, TTEntry& out) const {
    if (clusters.empty()) return false;
    const TTCluster& cl = clusters[key & mask];
    const uint64_t ktag = key_tag(key);

    for (int i = 0; i < 4; i++) {
        uint64_t p  = cl.slots[i].payload.load(std::memory_order_relaxed);
        uint64_t kd = cl.slots[i].key_depth_xor.load(std::memory_order_relaxed) ^ p;
        if ((kd & 0xFFFFFFFFFFFFFF00ULL) == ktag) {
            uint8_t meta = (uint8_t)(p >> 56);
            if ((meta & 3) != TT_NONE) {
                unpack_payload(p, out);
                out.depth = (int8_t)(uint8_t)(kd & 0xFFU);
                return true;
            }
        }
    }
    return false;
}

void TranspositionTable::store(U64 key, Move best_move, int score, int static_eval, int depth,
                               uint8_t flag, bool tt_pv, int ply) {
    if (clusters.empty()) return;
    TTCluster& cl = clusters[key & mask];
    const uint64_t ktag = key_tag(key);

    int replace_idx = 0;
    int lowest_prio = 1000000;
    bool same_pos   = false;
    TTEntry old_e{};

    for (int i = 0; i < 4; i++) {
        uint64_t p  = cl.slots[i].payload.load(std::memory_order_relaxed);
        uint64_t kd = cl.slots[i].key_depth_xor.load(std::memory_order_relaxed) ^ p;
        uint8_t meta = (uint8_t)(p >> 56);
        bool empty = ((meta & 3) == TT_NONE);
        if (empty || (kd & 0xFFFFFFFFFFFFFF00ULL) == ktag) {
            replace_idx = i;
            same_pos = !empty;
            if (same_pos) {
                unpack_payload(p, old_e);
                old_e.depth = (int8_t)(uint8_t)(kd & 0xFFU);
            }
            break;
        }
        int8_t edepth = (int8_t)(uint8_t)(kd & 0xFFU);
        int age_diff  = (int)((generation - (meta >> 3)) & 31);
        int prio      = (int)edepth - age_diff * 4;
        if (prio < lowest_prio) {
            lowest_prio = prio;
            replace_idx = i;
        }
    }

    bool allow_replace = !same_pos
                      || entry_age(old_e) != generation
                      || (depth > 0 && (flag == TT_EXACT || depth + 3 >= old_e.depth))
                      || (depth <= 0 && old_e.depth <= depth);

    if (allow_replace) {
        Move keep_move = (best_move != 0 || !same_pos) ? best_move : old_e.best_move;
        int16_t s16    = (int16_t)score_to_tt(score, ply);
        int16_t ev16   = (int16_t)std::clamp(static_eval, -INF, INF);
        uint8_t d8     = (uint8_t)(int8_t)std::clamp(depth, -1, 127);
        uint8_t meta   = (uint8_t)((generation << 3) | (tt_pv ? 4 : 0) | (flag & 3));

        uint64_t new_p  = pack_payload(keep_move, s16, ev16, meta);
        uint64_t new_kd = (ktag | (uint64_t)d8) ^ new_p;
        cl.slots[replace_idx].key_depth_xor.store(new_kd, std::memory_order_relaxed);
        cl.slots[replace_idx].payload.store(new_p, std::memory_order_relaxed);
    }
}

int TranspositionTable::hashfull() const {
    if (clusters.size() < 250) return 0;
    int used = 0;
    for (int i = 0; i < 250; i++) {
        for (int j = 0; j < 4; j++) {
            uint64_t p = clusters[i].slots[j].payload.load(std::memory_order_relaxed);
            uint8_t meta = (uint8_t)(p >> 56);
            if ((meta & 3) != TT_NONE && (meta >> 3) == generation) used++;
        }
    }
    return used;
}
