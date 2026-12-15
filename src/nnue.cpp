#include "nnue.h"
#include <fstream>
#include <algorithm>

namespace NNUE {

bool loaded = false;

struct alignas(64) Network {
    int16_t ft_weights[INPUT_SIZE * HIDDEN_SIZE];
    int16_t ft_bias[HIDDEN_SIZE];
    int16_t out_weights[2 * HIDDEN_SIZE];
    int16_t out_bias;
};

static Network net;

static inline int feature_index(int piece, int sq, int perspective) {
    int pt = piece % 6, color = (piece < 6) ? WHITE : BLACK;
    int rel_color = (color == perspective) ? 0 : 1;
    int rel_sq = (perspective == WHITE) ? sq : (sq ^ 56);
    return rel_color * 384 + pt * 64 + rel_sq;
}

bool load_network(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) { loaded = false; return false; }
    ifs.read(reinterpret_cast<char*>(net.ft_weights),  sizeof(net.ft_weights));
    ifs.read(reinterpret_cast<char*>(net.ft_bias),     sizeof(net.ft_bias));
    ifs.read(reinterpret_cast<char*>(net.out_weights), sizeof(net.out_weights));
    ifs.read(reinterpret_cast<char*>(&net.out_bias),   sizeof(net.out_bias));
    loaded = ifs.good();
    return loaded;
}

int evaluate(const Board& b) {
    alignas(64) int16_t acc_us[HIDDEN_SIZE];
    alignas(64) int16_t acc_them[HIDDEN_SIZE];
    for (int i = 0; i < HIDDEN_SIZE; i++) acc_us[i] = acc_them[i] = net.ft_bias[i];

    int us = b.side, them = us ^ 1;
    for (int p = 0; p < 12; p++) {
        U64 bb = b.bitboards[p];
        while (bb) {
            int sq = pop_lsb(bb);
            const int16_t* w_us   = &net.ft_weights[feature_index(p, sq, us) * HIDDEN_SIZE];
            const int16_t* w_them = &net.ft_weights[feature_index(p, sq, them) * HIDDEN_SIZE];
            for (int i = 0; i < HIDDEN_SIZE; i++) {
                acc_us[i]   += w_us[i];
                acc_them[i] += w_them[i];
            }
        }
    }

    int64_t sum = 0;
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        int32_t vu = std::clamp<int32_t>(acc_us[i], 0, QA);
        int32_t vt = std::clamp<int32_t>(acc_them[i], 0, QA);
        sum += (int64_t)(vu * vu) * net.out_weights[i];
        sum += (int64_t)(vt * vt) * net.out_weights[HIDDEN_SIZE + i];
    }

    int64_t eval = (sum / QA + net.out_bias) * SCALE / (QA * QB);
    return (int)std::clamp<int64_t>(eval, -MATE_BOUND + 500, MATE_BOUND - 500);
}

} // namespace NNUE
