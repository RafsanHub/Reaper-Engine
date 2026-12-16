#include "nnue.h"
#include <algorithm>
#include <cstring>
#include <fstream>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(REAPER_EMBEDDED_NET)
#include "embedded_net.h"
#endif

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
    int pt = piece % 6;
    int color = (piece < 6) ? WHITE : BLACK;
    int rel_color = (color == perspective) ? 0 : 1;
    int rel_sq = (perspective == WHITE) ? sq : (sq ^ 56);
    return rel_color * 384 + pt * 64 + rel_sq;
}

static inline void vec_add16(int16_t* dst, const int16_t* src) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t a = vld1q_s16(dst + i);
        int16x8_t b = vld1q_s16(src + i);
        vst1q_s16(dst + i, vaddq_s16(a, b));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; i++) dst[i] = (int16_t)(dst[i] + src[i]);
#endif
}

static inline void vec_sub16(int16_t* dst, const int16_t* src) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a, b));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t a = vld1q_s16(dst + i);
        int16x8_t b = vld1q_s16(src + i);
        vst1q_s16(dst + i, vsubq_s16(a, b));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; i++) dst[i] = (int16_t)(dst[i] - src[i]);
#endif
}

static inline void vec_sub_add16(int16_t* dst, const int16_t* prev,
                                 const int16_t* sub_w, const int16_t* add_w) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev + i));
        __m256i s = _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_w + i));
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(add_w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i),
                           _mm256_add_epi16(_mm256_sub_epi16(p, s), a));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t p = vld1q_s16(prev + i);
        int16x8_t s = vld1q_s16(sub_w + i);
        int16x8_t a = vld1q_s16(add_w + i);
        vst1q_s16(dst + i, vaddq_s16(vsubq_s16(p, s), a));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; i++)
        dst[i] = (int16_t)(prev[i] - sub_w[i] + add_w[i]);
#endif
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

bool load_embedded() {
#if defined(REAPER_EMBEDDED_NET)
    constexpr size_t expected = sizeof(net.ft_weights) + sizeof(net.ft_bias)
                              + sizeof(net.out_weights) + sizeof(net.out_bias);
    if (REAPER_EMBEDDED_NET_SIZE == expected) {
        const uint8_t* ptr = REAPER_EMBEDDED_NET_DATA;
        std::memcpy(net.ft_weights,  ptr, sizeof(net.ft_weights));  ptr += sizeof(net.ft_weights);
        std::memcpy(net.ft_bias,     ptr, sizeof(net.ft_bias));     ptr += sizeof(net.ft_bias);
        std::memcpy(net.out_weights, ptr, sizeof(net.out_weights)); ptr += sizeof(net.out_weights);
        std::memcpy(&net.out_bias,   ptr, sizeof(net.out_bias));
        loaded = true;
        return true;
    }
#endif
    return false;
}

void refresh(Accumulator& acc, const Board& b) {
    std::memcpy(acc.v[WHITE], net.ft_bias, sizeof(net.ft_bias));
    std::memcpy(acc.v[BLACK], net.ft_bias, sizeof(net.ft_bias));
    for (int p = 0; p < 12; p++) {
        U64 bb = b.bitboards[p];
        while (bb) {
            int sq = pop_lsb(bb);
            vec_add16(acc.v[WHITE], &net.ft_weights[feature_index(p, sq, WHITE) * HIDDEN_SIZE]);
            vec_add16(acc.v[BLACK], &net.ft_weights[feature_index(p, sq, BLACK) * HIDDEN_SIZE]);
        }
    }
}

void apply_move(const Accumulator& prev, Accumulator& next, const Board& before, Move m) {
    int from  = move_from(m);
    int to    = move_to(m);
    int piece = move_piece(m);
    int promo = move_promo(m);
    int placed = (promo != NO_PIECE) ? promo : piece;

    // Fast path: move piece from -> to (fused sub + add in 1 pass!)
    vec_sub_add16(next.v[WHITE], prev.v[WHITE],
                  &net.ft_weights[feature_index(piece,  from, WHITE) * HIDDEN_SIZE],
                  &net.ft_weights[feature_index(placed, to,   WHITE) * HIDDEN_SIZE]);
    vec_sub_add16(next.v[BLACK], prev.v[BLACK],
                  &net.ft_weights[feature_index(piece,  from, BLACK) * HIDDEN_SIZE],
                  &net.ft_weights[feature_index(placed, to,   BLACK) * HIDDEN_SIZE]);

    // Capture
    if (move_is_cap(m)) {
        int cap_sq = to;
        int cap_p  = NO_PIECE;
        if (move_is_ep(m)) {
            cap_sq = (before.side == WHITE) ? (to - 8) : (to + 8);
            cap_p  = (before.side == WHITE) ? BP : WP;
        } else {
            cap_p = before.piece_on(to);
        }
        if (cap_p != NO_PIECE) {
            vec_sub16(next.v[WHITE], &net.ft_weights[feature_index(cap_p, cap_sq, WHITE) * HIDDEN_SIZE]);
            vec_sub16(next.v[BLACK], &net.ft_weights[feature_index(cap_p, cap_sq, BLACK) * HIDDEN_SIZE]);
        }
    }

    // Castling rook move
    if (move_is_cas(m)) {
        int r_from = 0, r_to = 0, r_piece = (before.side == WHITE) ? WR : BR;
        if      (to == G1) { r_from = H1; r_to = F1; }
        else if (to == C1) { r_from = A1; r_to = D1; }
        else if (to == G8) { r_from = H8; r_to = F8; }
        else               { r_from = A8; r_to = D8; }
        vec_sub16(next.v[WHITE], &net.ft_weights[feature_index(r_piece, r_from, WHITE) * HIDDEN_SIZE]);
        vec_add16(next.v[WHITE], &net.ft_weights[feature_index(r_piece, r_to,   WHITE) * HIDDEN_SIZE]);
        vec_sub16(next.v[BLACK], &net.ft_weights[feature_index(r_piece, r_from, BLACK) * HIDDEN_SIZE]);
        vec_add16(next.v[BLACK], &net.ft_weights[feature_index(r_piece, r_to,   BLACK) * HIDDEN_SIZE]);
    }
}

static inline int64_t screlu_dot(const int16_t* acc_ptr, const int16_t* w_ptr) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(QA);
    __m256i sum32 = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_ptr + i));
        __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + i));
        v = _mm256_max_epi16(zero, _mm256_min_epi16(qa_v, v));
        // v in [0..255], w in [-127..127] => v*w fits safely in signed int16 (max 32385 < 32767)!
        __m256i vw = _mm256_mullo_epi16(v, w);
        __m256i prod = _mm256_madd_epi16(vw, v); // int32 sum of adjacent (v*w)*v pairs
        sum32 = _mm256_add_epi32(sum32, prod);
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum32);
    int64_t total = 0;
    for (int k = 0; k < 8; k++) total += lanes[k];
    return total;
#else
    int64_t sum = 0;
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        int32_t v = acc_ptr[i];
        if (v > 0) {
            if (v > QA) v = QA;
            sum += (int64_t)(v * w_ptr[i]) * v;
        }
    }
    return sum;
#endif
}

int evaluate_acc(const Accumulator& acc, int side) {
    int64_t sum = screlu_dot(acc.v[side],     net.out_weights)
                + screlu_dot(acc.v[side ^ 1], net.out_weights + HIDDEN_SIZE);
    int64_t eval = (sum / QA + net.out_bias) * SCALE / (QA * QB);
    return (int)std::clamp<int64_t>(eval, -MATE_BOUND + 500, MATE_BOUND - 500);
}

int evaluate(const Board& b) {
    Accumulator acc;
    refresh(acc, b);
    return evaluate_acc(acc, b.side);
}

} // namespace NNUE
