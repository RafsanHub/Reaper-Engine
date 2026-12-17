#include "nnue.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(REAPER_EMBEDDED_NET)
#include "embedded_net.h"
#endif

namespace NNUE {

bool     loaded      = false;
int      net_version = 0;
uint64_t net_epoch   = 1;

struct alignas(64) NetworkV2 {
    int16_t ft_weights[V2_INPUT_SIZE * HIDDEN_SIZE];
    int16_t ft_bias[HIDDEN_SIZE];
    int16_t psqt_weights[V2_INPUT_SIZE * OUT_BUCKETS];
    int16_t out_weights[OUT_BUCKETS * 2 * HIDDEN_SIZE];
    int16_t out_bias[OUT_BUCKETS];
};

static NetworkV2 net;

void FinnyCache::reset() {
    for (int persp = 0; persp < 2; persp++) {
        for (int ks = 0; ks < KING_BUCKETS * 2; ks++) {
            std::memcpy(entries[persp][ks].v, net.ft_bias, sizeof(net.ft_bias));
            std::memset(entries[persp][ks].psqt, 0, sizeof(entries[persp][ks].psqt));
            std::memset(entries[persp][ks].bitboards, 0, sizeof(entries[persp][ks].bitboards));
        }
    }
    epoch = net_epoch;
}

static inline uint8_t calc_kstate(int ksq, int persp) {
    int pksq = (persp == WHITE) ? ksq : (ksq ^ 56);
    uint8_t hm = ((pksq & 7) >= 4) ? 1 : 0;
    int msq = pksq ^ (hm ? 7 : 0);
    int f = msq & 7;   // 0..3
    int r = msq >> 3;  // 0..7
    uint8_t bucket;
    if (r <= 1)      bucket = (f <= 1) ? 0 : 1; // 0: castled corner, 1: central back ranks
    else if (r <= 3) bucket = 2;                // 2: lifted/attacked middlegame king
    else             bucket = 3;                // 3: active endgame king
    return (uint8_t)((bucket << 1) | hm);
}

static inline int feature_index_v1(int piece, int sq, int persp) {
    int pt = piece % 6;
    int color = (piece < 6) ? WHITE : BLACK;
    int rel_color = (color == persp) ? 0 : 1;
    int rel_sq = (persp == WHITE) ? sq : (sq ^ 56);
    return rel_color * 384 + pt * 64 + rel_sq;
}

static inline int feature_index_v2(int piece, int sq, int persp, uint8_t kstate) {
    int pt = piece % 6;
    int color = (piece < 6) ? WHITE : BLACK;
    int rel_color = (color == persp) ? 0 : 1;
    int bucket = kstate >> 1;
    int hm_xor = (kstate & 1) ? 7 : 0;
    int rel_sq = ((persp == WHITE) ? sq : (sq ^ 56)) ^ hm_xor;
    return bucket * 768 + rel_color * 384 + pt * 64 + rel_sq;
}

static inline int feature_index(int piece, int sq, int persp, uint8_t kstate) {
    return (net_version == 2) ? feature_index_v2(piece, sq, persp, kstate)
                              : feature_index_v1(piece, sq, persp);
}

static inline void vec_add16(int16_t* dst, const int16_t* src) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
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
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a, b));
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
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + i));
        __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub_w + i));
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add_w + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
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

static inline void psqt_add(int32_t* dst, const int16_t* src) {
    for (int b = 0; b < OUT_BUCKETS; b++) dst[b] += src[b];
}
static inline void psqt_sub(int32_t* dst, const int16_t* src) {
    for (int b = 0; b < OUT_BUCKETS; b++) dst[b] -= src[b];
}
static inline void psqt_sub_add(int32_t* dst, const int32_t* prev,
                                const int16_t* sub_p, const int16_t* add_p) {
    for (int b = 0; b < OUT_BUCKETS; b++) dst[b] = prev[b] - sub_p[b] + add_p[b];
}

static constexpr size_t V1_BYTES = (V1_INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + 2 * HIDDEN_SIZE + 1) * 2;
static constexpr size_t V2_HEADER_BYTES = 20;
static constexpr size_t V2_BODY_BYTES =
    (V2_INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + V2_INPUT_SIZE * OUT_BUCKETS +
     OUT_BUCKETS * 2 * HIDDEN_SIZE + OUT_BUCKETS) * 2;
static constexpr size_t V2_BYTES = V2_HEADER_BYTES + V2_BODY_BYTES;

static bool load_from_buffer(const uint8_t* data, size_t sz) {
    if (sz == V2_BYTES && std::memcmp(data, "RNU2", 4) == 0) {
        const uint8_t* ptr = data + V2_HEADER_BYTES;
        std::memcpy(net.ft_weights,   ptr, sizeof(net.ft_weights));   ptr += sizeof(net.ft_weights);
        std::memcpy(net.ft_bias,      ptr, sizeof(net.ft_bias));      ptr += sizeof(net.ft_bias);
        std::memcpy(net.psqt_weights, ptr, sizeof(net.psqt_weights)); ptr += sizeof(net.psqt_weights);
        std::memcpy(net.out_weights,  ptr, sizeof(net.out_weights));  ptr += sizeof(net.out_weights);
        std::memcpy(net.out_bias,     ptr, sizeof(net.out_bias));
        net_version = 2;
        loaded = true;
        net_epoch++;
        return true;
    }
    if (sz == V1_BYTES) {
        std::memset(&net, 0, sizeof(net));
        const uint8_t* ptr = data;
        constexpr size_t v1_ft_sz = V1_INPUT_SIZE * HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t v1_ow_sz = 2 * HIDDEN_SIZE * sizeof(int16_t);
        std::memcpy(net.ft_weights,  ptr, v1_ft_sz);            ptr += v1_ft_sz;
        std::memcpy(net.ft_bias,     ptr, sizeof(net.ft_bias)); ptr += sizeof(net.ft_bias);
        std::memcpy(net.out_weights, ptr, v1_ow_sz);            ptr += v1_ow_sz;
        std::memcpy(&net.out_bias[0], ptr, sizeof(int16_t));
        net_version = 1;
        loaded = true;
        net_epoch++;
        return true;
    }
    return false;
}

bool load_network(const std::string& path) {
    if (path.empty() || path == "embedded" || path == "<embedded>") {
        return load_embedded();
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        // Keep embedded NNUE alive on Android OEX / standalone EXE when GUI sends default EvalFile
        if (!loaded && path == "reaper.rnue") return load_embedded();
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t)sz);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    return load_from_buffer(buf.data(), buf.size());
}

bool load_embedded() {
#if defined(REAPER_EMBEDDED_NET)
    return load_from_buffer(REAPER_EMBEDDED_NET_DATA, REAPER_EMBEDDED_NET_SIZE);
#else
    return false;
#endif
}

static inline void refresh_side(Accumulator& acc, const Board& b, int persp, FinnyCache* cache) {
    int ksq = lsb(b.bitboards[persp == WHITE ? WK : BK]);
    uint8_t ks = (net_version == 2) ? calc_kstate(ksq, persp) : 0;
    acc.kstate[persp] = ks;

    if (cache && net_version == 2) {
        if (cache->epoch != net_epoch) cache->reset();
        FinnyEntry& ce = cache->entries[persp][ks];
        for (int p = 0; p < 12; p++) {
            U64 cur  = b.bitboards[p];
            U64 prev = ce.bitboards[p];
            U64 add_bb = cur & ~prev;
            U64 sub_bb = prev & ~cur;
            while (add_bb) {
                int sq  = pop_lsb(add_bb);
                int idx = feature_index_v2(p, sq, persp, ks);
                vec_add16(ce.v, &net.ft_weights[idx * HIDDEN_SIZE]);
                psqt_add(ce.psqt, &net.psqt_weights[idx * OUT_BUCKETS]);
            }
            while (sub_bb) {
                int sq  = pop_lsb(sub_bb);
                int idx = feature_index_v2(p, sq, persp, ks);
                vec_sub16(ce.v, &net.ft_weights[idx * HIDDEN_SIZE]);
                psqt_sub(ce.psqt, &net.psqt_weights[idx * OUT_BUCKETS]);
            }
            ce.bitboards[p] = cur;
        }
        std::memcpy(acc.v[persp], ce.v, sizeof(ce.v));
        std::memcpy(acc.psqt[persp], ce.psqt, sizeof(ce.psqt));
        return;
    }

    std::memcpy(acc.v[persp], net.ft_bias, sizeof(net.ft_bias));
    std::memset(acc.psqt[persp], 0, sizeof(acc.psqt[persp]));
    for (int p = 0; p < 12; p++) {
        U64 bb = b.bitboards[p];
        while (bb) {
            int sq  = pop_lsb(bb);
            int idx = feature_index(p, sq, persp, ks);
            vec_add16(acc.v[persp], &net.ft_weights[idx * HIDDEN_SIZE]);
            if (net_version == 2) psqt_add(acc.psqt[persp], &net.psqt_weights[idx * OUT_BUCKETS]);
        }
    }
}

void refresh(Accumulator& acc, const Board& b, FinnyCache* cache) {
    refresh_side(acc, b, WHITE, cache);
    refresh_side(acc, b, BLACK, cache);
}

static inline void apply_move_side(const Accumulator& prev, Accumulator& next,
                                   const Board& before, const Board& after, Move m,
                                   int persp, FinnyCache* cache) {
    int ksq_after  = lsb(after.bitboards[persp == WHITE ? WK : BK]);
    uint8_t new_ks = (net_version == 2) ? calc_kstate(ksq_after, persp) : 0;

    if (net_version == 2 && new_ks != prev.kstate[persp]) {
        refresh_side(next, after, persp, cache);
        return;
    }

    next.kstate[persp] = new_ks;
    int from   = move_from(m);
    int to     = move_to(m);
    int piece  = move_piece(m);
    int promo  = move_promo(m);
    int placed = (promo != NO_PIECE) ? promo : piece;

    int sub_i = feature_index(piece,  from, persp, new_ks);
    int add_i = feature_index(placed, to,   persp, new_ks);
    vec_sub_add16(next.v[persp], prev.v[persp],
                  &net.ft_weights[sub_i * HIDDEN_SIZE],
                  &net.ft_weights[add_i * HIDDEN_SIZE]);
    if (net_version == 2) {
        psqt_sub_add(next.psqt[persp], prev.psqt[persp],
                     &net.psqt_weights[sub_i * OUT_BUCKETS],
                     &net.psqt_weights[add_i * OUT_BUCKETS]);
    }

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
            int ci = feature_index(cap_p, cap_sq, persp, new_ks);
            vec_sub16(next.v[persp], &net.ft_weights[ci * HIDDEN_SIZE]);
            if (net_version == 2) psqt_sub(next.psqt[persp], &net.psqt_weights[ci * OUT_BUCKETS]);
        }
    }

    if (move_is_cas(m)) {
        int r_from = 0, r_to = 0, r_piece = (before.side == WHITE) ? WR : BR;
        if      (to == G1) { r_from = H1; r_to = F1; }
        else if (to == C1) { r_from = A1; r_to = D1; }
        else if (to == G8) { r_from = H8; r_to = F8; }
        else               { r_from = A8; r_to = D8; }
        int rsub = feature_index(r_piece, r_from, persp, new_ks);
        int radd = feature_index(r_piece, r_to,   persp, new_ks);
        vec_sub16(next.v[persp], &net.ft_weights[rsub * HIDDEN_SIZE]);
        vec_add16(next.v[persp], &net.ft_weights[radd * HIDDEN_SIZE]);
        if (net_version == 2) {
            psqt_sub(next.psqt[persp], &net.psqt_weights[rsub * OUT_BUCKETS]);
            psqt_add(next.psqt[persp], &net.psqt_weights[radd * OUT_BUCKETS]);
        }
    }
}

void apply_move(const Accumulator& prev, Accumulator& next,
                const Board& before, const Board& after, Move m, FinnyCache* cache) {
    apply_move_side(prev, next, before, after, m, WHITE, cache);
    apply_move_side(prev, next, before, after, m, BLACK, cache);
}

static inline int64_t screlu_dot(const int16_t* acc_ptr, const int16_t* w_ptr) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(QA);
    __m256i sum32 = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_ptr + i));
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr + i));
        v = _mm256_max_epi16(zero, _mm256_min_epi16(qa_v, v));
        __m256i vw   = _mm256_mullo_epi16(v, w);
        __m256i prod = _mm256_madd_epi16(vw, v);
        sum32 = _mm256_add_epi32(sum32, prod);
    }
    alignas(32) int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), sum32);
    int64_t total = 0;
    for (int k = 0; k < 8; k++) total += lanes[k];
    return total;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t qa_v = vdupq_n_s16(QA);
    int32x4_t sum_lo = vdupq_n_s32(0);
    int32x4_t sum_hi = vdupq_n_s32(0);
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t v  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(acc_ptr + i)));
        int16x8_t w  = vld1q_s16(w_ptr + i);
        int16x8_t vw = vmulq_s16(v, w);
        sum_lo = vmlal_s16(sum_lo, vget_low_s16(vw),  vget_low_s16(v));
        sum_hi = vmlal_s16(sum_hi, vget_high_s16(vw), vget_high_s16(v));
    }
    int32x4_t sum = vaddq_s32(sum_lo, sum_hi);
    int32_t lanes[4];
    vst1q_s32(lanes, sum);
    return (int64_t)lanes[0] + lanes[1] + lanes[2] + lanes[3];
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

int evaluate_acc(const Accumulator& acc, const Board& b) {
    int ob = 0;
    if (net_version == 2) {
        int pcs = popcount(b.occupancies[BOTH]);
        ob = std::clamp((pcs - 2) / 4, 0, OUT_BUCKETS - 1);
    }
    const int16_t* ow = &net.out_weights[ob * (2 * HIDDEN_SIZE)];
    int64_t sum = screlu_dot(acc.v[b.side],     ow)
                + screlu_dot(acc.v[b.side ^ 1], ow + HIDDEN_SIZE);
    int64_t nn_eval = (sum / QA + net.out_bias[ob]) * SCALE / (QA * QB);

    int64_t psqt_eval = 0;
    if (net_version == 2) {
        psqt_eval = (int64_t)(acc.psqt[b.side][ob] - acc.psqt[b.side ^ 1][ob]) * SCALE / (2 * QB);
    }
    return (int)std::clamp<int64_t>(nn_eval + psqt_eval, -MATE_BOUND + 500, MATE_BOUND - 500);
}

int evaluate(const Board& b) {
    Accumulator acc{};
    refresh(acc, b, nullptr);
    return evaluate_acc(acc, b);
}

} // namespace NNUE
