#pragma once
// Reaper 2.5 Apex — Core types, move encoding, bitboard helpers, and UCI options.

#include <cstdint>
#include <string>
#include <algorithm>
#include <atomic>

using U64  = uint64_t;
using Move = uint32_t;

enum Color : int { WHITE = 0, BLACK = 1, BOTH = 2 };
enum Piece : int { WP = 0, WN, WB, WR, WQ, WK, BP = 6, BN, BB, BR, BQ, BK, NO_PIECE = 12 };
enum CastleRights : int { WK_CASTLE = 1, WQ_CASTLE = 2, BK_CASTLE = 4, BQ_CASTLE = 8 };

enum Square : int {
    A1, B1, C1, D1, E1, F1, G1, H1, A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3, A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5, A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7, A8, B8, C8, D8, E8, F8, G8, H8, NO_SQ = 64
};

constexpr int MAX_PLY    = 128;
constexpr int INF        = 32000;
constexpr int MATE_SCORE = 31000;
constexpr int MATE_BOUND = 30000;

constexpr U64 NOT_A_FILE  = 0xfefefefefefefefeULL;
constexpr U64 NOT_H_FILE  = 0x7f7f7f7f7f7f7f7fULL;
constexpr U64 NOT_AB_FILE = 0xfcfcfcfcfcfcfcfcULL;
constexpr U64 NOT_GH_FILE = 0x3f3f3f3f3f3f3f3fULL;

#if defined(_MSC_VER)
#include <intrin.h>
inline int lsb(U64 b) {
    unsigned long idx;
    _BitScanForward64(&idx, b);
    return (int)idx;
}
inline int popcount(U64 b) { return (int)__popcnt64(b); }
#else
inline int lsb(U64 b)      { return __builtin_ctzll(b); }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
#endif
inline int pop_lsb(U64& b) { int sq = lsb(b); b &= b - 1; return sq; }
inline U64 bit(int sq)     { return 1ULL << sq; }

// 32-bit Move layout: from(6) | to(6) | piece(4) | promo(4) | cap(1) | dp(1) | ep(1) | cas(1)
inline Move encode_move(int from, int to, int piece, int promo, int cap, int dp, int ep, int cas) {
    return (Move)(from | (to << 6) | (piece << 12) | (promo << 16) |
                  (cap << 20) | (dp << 21) | (ep << 22) | (cas << 23));
}

inline int  move_from(Move m)   { return (int)(m & 0x3F); }
inline int  move_to(Move m)     { return (int)((m >> 6) & 0x3F); }
inline int  move_piece(Move m)  { return (int)((m >> 12) & 0xF); }
inline int  move_promo(Move m)  { return (int)((m >> 16) & 0xF); }
inline bool move_is_cap(Move m) { return ((m >> 20) & 1) != 0; }
inline bool move_is_dp(Move m)  { return ((m >> 21) & 1) != 0; }
inline bool move_is_ep(Move m)  { return ((m >> 22) & 1) != 0; }
inline bool move_is_cas(Move m) { return ((m >> 23) & 1) != 0; }

struct MoveList {
    Move moves[256];
    int scores[256];
    int count = 0;
    inline void add(Move m) { moves[count++] = m; }
};

inline std::string sq_to_str(int sq) {
    return std::string{char('a' + (sq & 7)), char('1' + (sq >> 3))};
}

inline std::string move_to_uci(Move m) {
    if (!m) return "0000";
    std::string s = sq_to_str(move_from(m)) + sq_to_str(move_to(m));
    int promo = move_promo(m);
    if (promo != NO_PIECE) {
        constexpr char pchars[6] = {'p', 'n', 'b', 'r', 'q', 'k'};
        s += pchars[promo % 6];
    }
    return s;
}

struct EngineOptions {
    int hash_mb       = 64;     // Transposition table size in MB
    int threads       = 1;      // Lazy SMP search threads
    int multi_pv      = 1;      // Number of lines to analyze
    int move_overhead = 20;     // Safety time buffer in ms
    int aggression    = 100;    // 100=objective peak Elo, 130+=sharp attack mode
    int contempt      = 0;      // 0=objective vs top engines, 20+=fight for wins vs weaker
    int book_variety  = 70;     // 0=most solid main line, 100=max opening diversity
    bool own_book     = true;   // Built-in Sound GM Opening Book (zero free pawns)
    bool gambit_book  = false;  // Optional sharp gambit lines (King's/Evans/Benko/Smith-Morra)
    bool use_nnue     = false;  // Auto-enabled when reaper.rnue or embedded net loads
    std::string eval_file = "reaper.rnue";
    std::string book_file = "reaper_book.txt";
};

extern EngineOptions options;
