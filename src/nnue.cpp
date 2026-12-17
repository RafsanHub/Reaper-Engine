#include "nnue.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(REAPER_EMBEDDED_INCBIN)
extern "C" {
    extern const uint8_t reaper_embedded_net_start[];
    extern const uint8_t reaper_embedded_net_end[];
}
#elif defined(REAPER_EMBEDDED_WINRES) && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(REAPER_EMBEDDED_NET)
#include "embedded_net.h"
#endif

namespace NNUE {

bool     loaded      = false;
int      net_version = 0;
uint64_t net_epoch   = 1;

static int active_hidden  = V2_HIDDEN_SIZE;
static int active_kbuckets = V2_KING_BUCKETS;

struct alignas(64) NetworkStorage {
    int16_t ft_weights[V3_INPUT_SIZE * V3_HIDDEN_SIZE];
    int16_t ft_bias[V3_HIDDEN_SIZE];
    int16_t psqt_weights[V3_INPUT_SIZE * OUT_BUCKETS];
    int16_t out_weights[OUT_BUCKETS * 2 * V3_PAIR_SIZE]; // 8 * 1024 works for V1, V2 (2*512), and V3 Pairwise (2*512)!
    int16_t out_bias[OUT_BUCKETS];
};

static std::unique_ptr<NetworkStorage> net_ptr;

static inline NetworkStorage& net() {
    if (!net_ptr) net_ptr = std::make_unique<NetworkStorage>();
    return *net_ptr;
}

void FinnyCache::reset() {
    if (!net_ptr) return;
    const int H = active_hidden;
    const int KSTATES = active_kbuckets * 2;
    for (int persp = 0; persp < 2; persp++) {
        for (int ks = 0; ks < KSTATES; ks++) {
            std::memcpy(entries[persp][ks].v, net_ptr->ft_bias, (size_t)H * sizeof(int16_t));
            std::memset(entries[persp][ks].psqt, 0, sizeof(entries[persp][ks].psqt));
            std::memset(entries[persp][ks].bitboards, 0, sizeof(entries[persp][ks].bitboards));
        }
    }
    epoch = net_epoch;
}

static inline uint8_t calc_kstate_v2(int ksq, int persp) {
    int pksq = (persp == WHITE) ? ksq : (ksq ^ 56);
    uint8_t hm = ((pksq & 7) >= 4) ? 1 : 0;
    int msq = pksq ^ (hm ? 7 : 0);
    int f = msq & 7;
    int r = msq >> 3;
    uint8_t bucket;
    if (r <= 1)      bucket = (f <= 1) ? 0 : 1;
    else if (r <= 3) bucket = 2;
    else             bucket = 3;
    return (uint8_t)((bucket << 1) | hm);
}

// 10-Bucket strategic king map (horizontal mirrored to a..d files)
static inline uint8_t calc_kstate_v3(int ksq, int persp) {
    int pksq = (persp == WHITE) ? ksq : (ksq ^ 56);
    uint8_t hm = ((pksq & 7) >= 4) ? 1 : 0;
    int msq = pksq ^ (hm ? 7 : 0);
    int f = msq & 7;   // 0..3
    int r = msq >> 3;  // 0..7
    uint8_t bucket;
    if (r == 0)      bucket = (f <= 1) ? 0 : (f == 2 ? 1 : 2);
    else if (r == 1) bucket = (f <= 1) ? 3 : (f == 2 ? 4 : 5);
    else if (r <= 3) bucket = (f <= 1) ? 6 : 7;
    else if (r <= 5) bucket = 8;
    else             bucket = 9;
    return (uint8_t)((bucket << 1) | hm);
}

static inline uint8_t calc_kstate(int ksq, int persp) {
    if (net_version == 3) return calc_kstate_v3(ksq, persp);
    if (net_version == 2) return calc_kstate_v2(ksq, persp);
    return 0;
}

static inline int feature_index_v1(int piece, int sq, int persp) {
    int pt = piece % 6;
    int color = (piece < 6) ? WHITE : BLACK;
    int rel_color = (color == persp) ? 0 : 1;
    int rel_sq = (persp == WHITE) ? sq : (sq ^ 56);
    return rel_color * 384 + pt * 64 + rel_sq;
}

static inline int feature_index_kb(int piece, int sq, int persp, uint8_t kstate) {
    int pt = piece % 6;
    int color = (piece < 6) ? WHITE : BLACK;
    int rel_color = (color == persp) ? 0 : 1;
    int bucket = kstate >> 1;
    int hm_xor = (kstate & 1) ? 7 : 0;
    int rel_sq = ((persp == WHITE) ? sq : (sq ^ 56)) ^ hm_xor;
    return bucket * 768 + rel_color * 384 + pt * 64 + rel_sq;
}

static inline int feature_index(int piece, int sq, int persp, uint8_t kstate) {
    return (net_version >= 2) ? feature_index_kb(piece, sq, persp, kstate)
                              : feature_index_v1(piece, sq, persp);
}

static inline void vec_add16(int16_t* __restrict dst, const int16_t* __restrict src, int H) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        for (int k = 0; k < 64; k += 16) {
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + k));
            __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + k), _mm256_add_epi16(a, b));
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < H; i += 32) {
        for (int k = 0; k < 32; k += 8)
            vst1q_s16(dst + i + k, vaddq_s16(vld1q_s16(dst + i + k), vld1q_s16(src + i + k)));
    }
#else
    for (int i = 0; i < H; i++) dst[i] = (int16_t)(dst[i] + src[i]);
#endif
}

static inline void vec_sub16(int16_t* __restrict dst, const int16_t* __restrict src, int H) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        for (int k = 0; k < 64; k += 16) {
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + k));
            __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + k), _mm256_sub_epi16(a, b));
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < H; i += 32) {
        for (int k = 0; k < 32; k += 8)
            vst1q_s16(dst + i + k, vsubq_s16(vld1q_s16(dst + i + k), vld1q_s16(src + i + k)));
    }
#else
    for (int i = 0; i < H; i++) dst[i] = (int16_t)(dst[i] - src[i]);
#endif
}

static inline void vec_sub_add16(int16_t* __restrict dst, const int16_t* __restrict prev,
                                 const int16_t* __restrict sub_w, const int16_t* __restrict add_w, int H) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        for (int k = 0; k < 64; k += 16) {
            __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + i + k));
            __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub_w + i + k));
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add_w + i + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + k), _mm256_add_epi16(_mm256_sub_epi16(p, s), a));
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < H; i += 32) {
        for (int k = 0; k < 32; k += 8)
            vst1q_s16(dst + i + k, vaddq_s16(vsubq_s16(vld1q_s16(prev + i + k), vld1q_s16(sub_w + i + k)), vld1q_s16(add_w + i + k)));
    }
#else
    for (int i = 0; i < H; i++)
        dst[i] = (int16_t)(prev[i] - sub_w[i] + add_w[i]);
#endif
}

static inline void vec_sub_sub_add16(int16_t* __restrict dst, const int16_t* __restrict prev,
                                     const int16_t* __restrict sub1, const int16_t* __restrict sub2,
                                     const int16_t* __restrict add_w, int H) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 64) {
        for (int k = 0; k < 64; k += 16) {
            __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + i + k));
            __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i + k));
            __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub2 + i + k));
            __m256i a  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add_w + i + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + k),
                                _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, s1), s2), a));
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < H; i += 32) {
        for (int k = 0; k < 32; k += 8)
            vst1q_s16(dst + i + k, vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(prev + i + k), vld1q_s16(sub1 + i + k)), vld1q_s16(sub2 + i + k)), vld1q_s16(add_w + i + k)));
    }
#else
    for (int i = 0; i < H; i++)
        dst[i] = (int16_t)(prev[i] - sub1[i] - sub2[i] + add_w[i]);
#endif
}

static inline void vec_sub_sub_add_add16(int16_t* __restrict dst, const int16_t* __restrict prev,
                                         const int16_t* __restrict sub1, const int16_t* __restrict sub2,
                                         const int16_t* __restrict add1, const int16_t* __restrict add2, int H) {
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 32) {
        for (int k = 0; k < 32; k += 16) {
            __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + i + k));
            __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i + k));
            __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub2 + i + k));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add1 + i + k));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add2 + i + k));
            __m256i r  = _mm256_add_epi16(_mm256_sub_epi16(p, _mm256_add_epi16(s1, s2)), _mm256_add_epi16(a1, a2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + k), r);
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < H; i += 16) {
        for (int k = 0; k < 16; k += 8) {
            int16x8_t p = vld1q_s16(prev + i + k);
            int16x8_t s = vaddq_s16(vld1q_s16(sub1 + i + k), vld1q_s16(sub2 + i + k));
            int16x8_t a = vaddq_s16(vld1q_s16(add1 + i + k), vld1q_s16(add2 + i + k));
            vst1q_s16(dst + i + k, vaddq_s16(vsubq_s16(p, s), a));
        }
    }
#else
    for (int i = 0; i < H; i++)
        dst[i] = (int16_t)(prev[i] - sub1[i] - sub2[i] + add1[i] + add2[i]);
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

static constexpr size_t V1_BYTES =
    (V1_INPUT_SIZE * V2_HIDDEN_SIZE + V2_HIDDEN_SIZE + 2 * V2_HIDDEN_SIZE + 1) * 2;
static constexpr size_t HEADER_BYTES = 20;
static constexpr size_t V2_BYTES = HEADER_BYTES +
    (V2_INPUT_SIZE * V2_HIDDEN_SIZE + V2_HIDDEN_SIZE + V2_INPUT_SIZE * OUT_BUCKETS +
     OUT_BUCKETS * 2 * V2_HIDDEN_SIZE + OUT_BUCKETS) * 2;
static constexpr size_t V3_BYTES = HEADER_BYTES +
    (V3_INPUT_SIZE * V3_HIDDEN_SIZE + V3_HIDDEN_SIZE + V3_INPUT_SIZE * OUT_BUCKETS +
     OUT_BUCKETS * 2 * V3_PAIR_SIZE + OUT_BUCKETS) * 2;

static bool load_from_buffer(const uint8_t* data, size_t sz) {
    if (sz == V3_BYTES && std::memcmp(data, "RNU3", 4) == 0) {
        NetworkStorage& n = net();
        const uint8_t* ptr = data + HEADER_BYTES;
        constexpr size_t ft_sz = V3_INPUT_SIZE * V3_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t fb_sz = V3_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t ps_sz = V3_INPUT_SIZE * OUT_BUCKETS * sizeof(int16_t);
        constexpr size_t ow_sz = OUT_BUCKETS * 2 * V3_PAIR_SIZE * sizeof(int16_t);
        constexpr size_t ob_sz = OUT_BUCKETS * sizeof(int16_t);
        std::memcpy(n.ft_weights,   ptr, ft_sz); ptr += ft_sz;
        std::memcpy(n.ft_bias,      ptr, fb_sz); ptr += fb_sz;
        std::memcpy(n.psqt_weights, ptr, ps_sz); ptr += ps_sz;
        std::memcpy(n.out_weights,  ptr, ow_sz); ptr += ow_sz;
        std::memcpy(n.out_bias,     ptr, ob_sz);
        active_hidden   = V3_HIDDEN_SIZE;
        active_kbuckets = V3_KING_BUCKETS;
        net_version     = 3;
        loaded          = true;
        net_epoch++;
        return true;
    }
    if (sz == V2_BYTES && std::memcmp(data, "RNU2", 4) == 0) {
        NetworkStorage& n = net();
        const uint8_t* ptr = data + HEADER_BYTES;
        constexpr size_t ft_sz = V2_INPUT_SIZE * V2_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t fb_sz = V2_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t ps_sz = V2_INPUT_SIZE * OUT_BUCKETS * sizeof(int16_t);
        constexpr size_t ow_sz = OUT_BUCKETS * 2 * V2_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t ob_sz = OUT_BUCKETS * sizeof(int16_t);
        std::memcpy(n.ft_weights,   ptr, ft_sz); ptr += ft_sz;
        std::memcpy(n.ft_bias,      ptr, fb_sz); ptr += fb_sz;
        std::memcpy(n.psqt_weights, ptr, ps_sz); ptr += ps_sz;
        std::memcpy(n.out_weights,  ptr, ow_sz); ptr += ow_sz;
        std::memcpy(n.out_bias,     ptr, ob_sz);
        active_hidden   = V2_HIDDEN_SIZE;
        active_kbuckets = V2_KING_BUCKETS;
        net_version     = 2;
        loaded          = true;
        net_epoch++;
        return true;
    }
    if (sz == V1_BYTES) {
        NetworkStorage& n = net();
        std::memset(&n, 0, sizeof(n));
        const uint8_t* ptr = data;
        constexpr size_t v1_ft_sz = V1_INPUT_SIZE * V2_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t v1_fb_sz = V2_HIDDEN_SIZE * sizeof(int16_t);
        constexpr size_t v1_ow_sz = 2 * V2_HIDDEN_SIZE * sizeof(int16_t);
        std::memcpy(n.ft_weights,   ptr, v1_ft_sz); ptr += v1_ft_sz;
        std::memcpy(n.ft_bias,      ptr, v1_fb_sz); ptr += v1_fb_sz;
        std::memcpy(n.out_weights,  ptr, v1_ow_sz); ptr += v1_ow_sz;
        std::memcpy(&n.out_bias[0], ptr, sizeof(int16_t));
        active_hidden   = V2_HIDDEN_SIZE;
        active_kbuckets = 1;
        net_version     = 1;
        loaded          = true;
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
        if (!loaded && (path == "reaper.rnue" || path == "reaper3.rnue")) return load_embedded();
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
#if defined(REAPER_EMBEDDED_INCBIN)
    const size_t sz = (size_t)(reaper_embedded_net_end - reaper_embedded_net_start);
    return load_from_buffer(reaper_embedded_net_start, sz);
#elif defined(REAPER_EMBEDDED_WINRES) && defined(_WIN32)
    HRSRC res = FindResourceA(nullptr, "REAPER_NET", RT_RCDATA);
    if (!res) return false;
    HGLOBAL hmem = LoadResource(nullptr, res);
    if (!hmem) return false;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(LockResource(hmem));
    size_t sz = (size_t)SizeofResource(nullptr, res);
    if (!ptr || sz == 0) return false;
    return load_from_buffer(ptr, sz);
#elif defined(REAPER_EMBEDDED_NET)
    return load_from_buffer(REAPER_EMBEDDED_NET_DATA, REAPER_EMBEDDED_NET_SIZE);
#else
    return false;
#endif
}

static inline void refresh_side(Accumulator& acc, const Board& b, int persp, FinnyCache* cache) {
    const NetworkStorage& n = *net_ptr;
    const int H = active_hidden;
    int ksq = lsb(b.bitboards[persp == WHITE ? WK : BK]);
    uint8_t ks = calc_kstate(ksq, persp);
    acc.kstate[persp] = ks;

    if (cache && net_version >= 2) {
        if (cache->epoch != net_epoch) cache->reset();
        FinnyEntry& ce = cache->entries[persp][ks];
        for (int p = 0; p < 12; p++) {
            U64 cur    = b.bitboards[p];
            U64 prev   = ce.bitboards[p];
            U64 add_bb = cur & ~prev;
            U64 sub_bb = prev & ~cur;
            while (add_bb) {
                int sq  = pop_lsb(add_bb);
                int idx = feature_index_kb(p, sq, persp, ks);
                vec_add16(ce.v, &n.ft_weights[(size_t)idx * H], H);
                psqt_add(ce.psqt, &n.psqt_weights[idx * OUT_BUCKETS]);
            }
            while (sub_bb) {
                int sq  = pop_lsb(sub_bb);
                int idx = feature_index_kb(p, sq, persp, ks);
                vec_sub16(ce.v, &n.ft_weights[(size_t)idx * H], H);
                psqt_sub(ce.psqt, &n.psqt_weights[idx * OUT_BUCKETS]);
            }
            ce.bitboards[p] = cur;
        }
        std::memcpy(acc.v[persp], ce.v, (size_t)H * sizeof(int16_t));
        std::memcpy(acc.psqt[persp], ce.psqt, sizeof(ce.psqt));
        return;
    }

    std::memcpy(acc.v[persp], n.ft_bias, (size_t)H * sizeof(int16_t));
    std::memset(acc.psqt[persp], 0, sizeof(acc.psqt[persp]));
    for (int p = 0; p < 12; p++) {
        U64 bb = b.bitboards[p];
        while (bb) {
            int sq  = pop_lsb(bb);
            int idx = feature_index(p, sq, persp, ks);
            vec_add16(acc.v[persp], &n.ft_weights[(size_t)idx * H], H);
            if (net_version >= 2) psqt_add(acc.psqt[persp], &n.psqt_weights[idx * OUT_BUCKETS]);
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
    const NetworkStorage& n = *net_ptr;
    const int H = active_hidden;
    int ksq_after  = lsb(after.bitboards[persp == WHITE ? WK : BK]);
    uint8_t new_ks = calc_kstate(ksq_after, persp);

    if (net_version >= 2 && new_ks != prev.kstate[persp]) {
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
            vec_sub_sub_add16(next.v[persp], prev.v[persp],
                              &n.ft_weights[(size_t)sub_i * H],
                              &n.ft_weights[(size_t)ci * H],
                              &n.ft_weights[(size_t)add_i * H], H);
            if (net_version >= 2) {
                const int16_t* sp1 = &n.psqt_weights[sub_i * OUT_BUCKETS];
                const int16_t* sp2 = &n.psqt_weights[ci * OUT_BUCKETS];
                const int16_t* ap  = &n.psqt_weights[add_i * OUT_BUCKETS];
                for (int b = 0; b < OUT_BUCKETS; b++)
                    next.psqt[persp][b] = prev.psqt[persp][b] - sp1[b] - sp2[b] + ap[b];
            }
        } else {
            vec_sub_add16(next.v[persp], prev.v[persp],
                          &n.ft_weights[(size_t)sub_i * H],
                          &n.ft_weights[(size_t)add_i * H], H);
            if (net_version >= 2)
                psqt_sub_add(next.psqt[persp], prev.psqt[persp],
                             &n.psqt_weights[sub_i * OUT_BUCKETS],
                             &n.psqt_weights[add_i * OUT_BUCKETS]);
        }
    } else if (move_is_cas(m)) {
        int r_from = 0, r_to = 0, r_piece = (before.side == WHITE) ? WR : BR;
        if      (to == G1) { r_from = H1; r_to = F1; }
        else if (to == C1) { r_from = A1; r_to = D1; }
        else if (to == G8) { r_from = H8; r_to = F8; }
        else               { r_from = A8; r_to = D8; }
        int rsub = feature_index(r_piece, r_from, persp, new_ks);
        int radd = feature_index(r_piece, r_to,   persp, new_ks);
        vec_sub_sub_add_add16(next.v[persp], prev.v[persp],
                              &n.ft_weights[(size_t)sub_i * H],
                              &n.ft_weights[(size_t)rsub * H],
                              &n.ft_weights[(size_t)add_i * H],
                              &n.ft_weights[(size_t)radd * H], H);
        if (net_version >= 2) {
            const int16_t* sp1 = &n.psqt_weights[sub_i * OUT_BUCKETS];
            const int16_t* sp2 = &n.psqt_weights[rsub * OUT_BUCKETS];
            const int16_t* ap1 = &n.psqt_weights[add_i * OUT_BUCKETS];
            const int16_t* ap2 = &n.psqt_weights[radd * OUT_BUCKETS];
            for (int b = 0; b < OUT_BUCKETS; b++)
                next.psqt[persp][b] = prev.psqt[persp][b] - sp1[b] - sp2[b] + ap1[b] + ap2[b];
        }
    } else {
        vec_sub_add16(next.v[persp], prev.v[persp],
                      &n.ft_weights[(size_t)sub_i * H],
                      &n.ft_weights[(size_t)add_i * H], H);
        if (net_version >= 2) {
            psqt_sub_add(next.psqt[persp], prev.psqt[persp],
                         &n.psqt_weights[sub_i * OUT_BUCKETS],
                         &n.psqt_weights[add_i * OUT_BUCKETS]);
        }
    }
}

void apply_move(const Accumulator& prev, Accumulator& next,
                const Board& before, const Board& after, Move m, FinnyCache* cache) {
    apply_move_side(prev, next, before, after, m, WHITE, cache);
    apply_move_side(prev, next, before, after, m, BLACK, cache);
}

// V1/V2 SCReLU dot product (512 neurons)
static inline int64_t screlu_dot_512(const int16_t* acc_ptr, const int16_t* w_ptr) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(QA);
    __m256i sum32 = _mm256_setzero_si256();
    for (int i = 0; i < V2_HIDDEN_SIZE; i += 16) {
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
    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
    int32x4_t s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
    for (int i = 0; i < V2_HIDDEN_SIZE; i += 16) {
        int16x8_t v0  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(acc_ptr + i)));
        int16x8_t v1  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(acc_ptr + i + 8)));
        int16x8_t vw0 = vmulq_s16(v0, vld1q_s16(w_ptr + i));
        int16x8_t vw1 = vmulq_s16(v1, vld1q_s16(w_ptr + i + 8));
        s0 = vmlal_s16(s0, vget_low_s16(vw0),  vget_low_s16(v0));
        s1 = vmlal_s16(s1, vget_high_s16(vw0), vget_high_s16(v0));
        s2 = vmlal_s16(s2, vget_low_s16(vw1),  vget_low_s16(v1));
        s3 = vmlal_s16(s3, vget_high_s16(vw1), vget_high_s16(v1));
    }
    int32x4_t sum = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
    int32_t lanes[4];
    vst1q_s32(lanes, sum);
    return (int64_t)lanes[0] + lanes[1] + lanes[2] + lanes[3];
#else
    int64_t sum = 0;
    for (int i = 0; i < V2_HIDDEN_SIZE; i++) {
        int32_t v = acc_ptr[i];
        if (v > 0) {
            if (v > QA) v = QA;
            sum += (int64_t)(v * w_ptr[i]) * v;
        }
    }
    return sum;
#endif
}

// V3 Pairwise CReLU dot product: sum_{i=0..511} clamp(v[i],0,QA) * clamp(v[i+512],0,QA) * w[i]
// Overflow-proof on both AVX2 (max lane ~520M < 2.14B) and ARM64 NEON (max lane ~260M < 2.14B)
static inline int64_t pairwise_dot_1024(const int16_t* __restrict acc_ptr, const int16_t* __restrict w_ptr) {
    const int16_t* __restrict lo_ptr = acc_ptr;
    const int16_t* __restrict hi_ptr = acc_ptr + V3_PAIR_SIZE;
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(QA);
    __m256i s0 = _mm256_setzero_si256();
    __m256i s1 = _mm256_setzero_si256();
    for (int i = 0; i < V3_PAIR_SIZE; i += 32) {
        __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(qa_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo_ptr + i))));
        __m256i b0 = _mm256_max_epi16(zero, _mm256_min_epi16(qa_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi_ptr + i))));
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr + i));
        __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(qa_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo_ptr + i + 16))));
        __m256i b1 = _mm256_max_epi16(zero, _mm256_min_epi16(qa_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi_ptr + i + 16))));
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr + i + 16));
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), b0));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, w1), b1));
    }
    alignas(32) int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), _mm256_add_epi32(s0, s1));
    int64_t total = 0;
    for (int k = 0; k < 8; k++) total += lanes[k];
    return total;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t qa_v = vdupq_n_s16(QA);
    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
    int32x4_t s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
    for (int i = 0; i < V3_PAIR_SIZE; i += 16) {
        int16x8_t a0  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(lo_ptr + i)));
        int16x8_t b0  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(hi_ptr + i)));
        int16x8_t a1  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(lo_ptr + i + 8)));
        int16x8_t b1  = vmaxq_s16(zero, vminq_s16(qa_v, vld1q_s16(hi_ptr + i + 8)));
        int16x8_t aw0 = vmulq_s16(a0, vld1q_s16(w_ptr + i));
        int16x8_t aw1 = vmulq_s16(a1, vld1q_s16(w_ptr + i + 8));
        s0 = vmlal_s16(s0, vget_low_s16(aw0),  vget_low_s16(b0));
        s1 = vmlal_s16(s1, vget_high_s16(aw0), vget_high_s16(b0));
        s2 = vmlal_s16(s2, vget_low_s16(aw1),  vget_low_s16(b1));
        s3 = vmlal_s16(s3, vget_high_s16(aw1), vget_high_s16(b1));
    }
    int32x4_t sum = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
    int32_t lanes[4];
    vst1q_s32(lanes, sum);
    return (int64_t)lanes[0] + lanes[1] + lanes[2] + lanes[3];
#else
    int32_t sum = 0;
    for (int i = 0; i < V3_PAIR_SIZE; i++) {
        int16_t a = lo_ptr[i];
        int16_t b = hi_ptr[i];
        a = (a < 0) ? 0 : ((a > QA) ? QA : a);
        b = (b < 0) ? 0 : ((b > QA) ? QA : b);
        int32_t aw = (int32_t)a * (int32_t)w_ptr[i];
        sum += aw * (int32_t)b;
    }
    return (int64_t)sum;
#endif
}

int evaluate_acc(const Accumulator& acc, const Board& b) {
    const NetworkStorage& n = *net_ptr;
    int ob = 0;
    if (net_version >= 2) {
        int pcs = popcount(b.occupancies[BOTH]);
        ob = std::clamp((pcs - 2) / 4, 0, OUT_BUCKETS - 1);
    }
    const int16_t* ow = &n.out_weights[ob * (2 * V3_PAIR_SIZE)];
    int64_t sum;
    if (net_version == 3) {
        sum = pairwise_dot_1024(acc.v[b.side],     ow)
            + pairwise_dot_1024(acc.v[b.side ^ 1], ow + V3_PAIR_SIZE);
    } else {
        sum = screlu_dot_512(acc.v[b.side],     ow)
            + screlu_dot_512(acc.v[b.side ^ 1], ow + V2_HIDDEN_SIZE);
    }
    int64_t nn_eval = (sum / QA + n.out_bias[ob]) * SCALE / (QA * QB);

    int64_t psqt_eval = 0;
    if (net_version >= 2) {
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
