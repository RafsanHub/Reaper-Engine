#include "attacks.h"
#include <cstring>

U64 pawn_attacks[2][64], knight_attacks[64], king_attacks[64], king_zone_masks[64];
U64 bishop_masks[64], rook_masks[64], bishop_magics[64], rook_magics[64];
int bishop_shifts[64], rook_shifts[64];
U64 bishop_attacks[64][512], rook_attacks[64][4096];

U64 file_masks[64], adjacent_file_masks[64], passed_pawn_masks[2][64];
U64 outpost_masks[2][64], rank_masks[8];

U64 zobrist_pieces[12][64], zobrist_enpassant[65], zobrist_castle[16], zobrist_side;

namespace {

U64 rng_state = 1804289383ULL;
U64 rand64() {
    U64 x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
U64 rand_magic() { return rand64() & rand64() & rand64(); }

// Ray generator for bishop/rook masks and on-the-fly attack calculation
U64 sliding_attacks(int sq, U64 block, bool bishop, bool edge_stop) {
    static constexpr int b_dr[4] = {1, -1, 1, -1}, b_df[4] = {1, 1, -1, -1};
    static constexpr int r_dr[4] = {1, -1, 0,  0}, r_df[4] = {0, 0,  1, -1};
    const int* dr = bishop ? b_dr : r_dr;
    const int* df = bishop ? b_df : r_df;
    int tr = sq >> 3, tf = sq & 7;
    U64 attacks = 0ULL;

    for (int d = 0; d < 4; d++) {
        int r = tr + dr[d], f = tf + df[d];
        while (r >= 0 && r <= 7 && f >= 0 && f <= 7) {
            int nr = r + dr[d], nf = f + df[d];
            if (edge_stop && (nr < 0 || nr > 7 || nf < 0 || nf > 7)) break;
            U64 sq_bit = bit(r * 8 + f);
            attacks |= sq_bit;
            if (!edge_stop && (block & sq_bit)) break;
            r = nr; f = nf;
        }
    }
    return attacks;
}

U64 set_occupancy(int index, int bits_count, U64 mask) {
    U64 occ = 0ULL;
    for (int i = 0; i < bits_count; i++) {
        int sq = pop_lsb(mask);
        if (index & (1 << i)) occ |= bit(sq);
    }
    return occ;
}

void init_magic_sq(int sq, bool is_bishop) {
    U64 mask = sliding_attacks(sq, 0ULL, is_bishop, true);
    int rel_bits = popcount(mask), occ_count = 1 << rel_bits, shift = 64 - rel_bits;
    U64 occs[4096], atks[4096], used[4096];

    for (int i = 0; i < occ_count; i++) {
        occs[i] = set_occupancy(i, rel_bits, mask);
        atks[i] = sliding_attacks(sq, occs[i], is_bishop, false);
    }

    while (true) {
        U64 magic = rand_magic();
        if (popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
        std::memset(used, 0, sizeof(U64) * occ_count);
        bool fail = false;
        for (int i = 0; i < occ_count; i++) {
            int idx = (int)((occs[i] * magic) >> shift);
            if (!used[idx]) used[idx] = atks[i];
            else if (used[idx] != atks[i]) { fail = true; break; }
        }
        if (!fail) {
            if (is_bishop) {
                bishop_masks[sq] = mask; bishop_magics[sq] = magic; bishop_shifts[sq] = shift;
                for (int i = 0; i < occ_count; i++) bishop_attacks[sq][(occs[i] * magic) >> shift] = atks[i];
            } else {
                rook_masks[sq] = mask; rook_magics[sq] = magic; rook_shifts[sq] = shift;
                for (int i = 0; i < occ_count; i++) rook_attacks[sq][(occs[i] * magic) >> shift] = atks[i];
            }
            return;
        }
    }
}

} // namespace

void init_attacks() {
    for (int r = 0; r < 8; r++) rank_masks[r] = 0xFFULL << (r * 8);

    for (int sq = 0; sq < 64; sq++) {
        U64 b = bit(sq);
        pawn_attacks[WHITE][sq] = ((b << 7) & NOT_H_FILE) | ((b << 9) & NOT_A_FILE);
        pawn_attacks[BLACK][sq] = ((b >> 7) & NOT_A_FILE) | ((b >> 9) & NOT_H_FILE);

        knight_attacks[sq] =
            ((b << 17) & NOT_A_FILE)  | ((b << 15) & NOT_H_FILE) |
            ((b << 10) & NOT_AB_FILE) | ((b << 6)  & NOT_GH_FILE) |
            ((b >> 17) & NOT_H_FILE)  | ((b >> 15) & NOT_A_FILE) |
            ((b >> 10) & NOT_GH_FILE) | ((b >> 6)  & NOT_AB_FILE);

        king_attacks[sq] = (b << 8) | (b >> 8) |
            ((b << 1) & NOT_A_FILE) | ((b >> 1) & NOT_H_FILE) |
            ((b << 9) & NOT_A_FILE) | ((b << 7) & NOT_H_FILE) |
            ((b >> 7) & NOT_A_FILE) | ((b >> 9) & NOT_H_FILE);

        // Extended king danger zone (3x3 + forward/back ring for attack evaluation)
        king_zone_masks[sq] = king_attacks[sq] | b | (king_attacks[sq] << 8) | (king_attacks[sq] >> 8);

        init_magic_sq(sq, true);
        init_magic_sq(sq, false);

        int r = sq >> 3, f = sq & 7;
        file_masks[sq] = adjacent_file_masks[sq] = 0ULL;
        for (int rr = 0; rr < 8; rr++) {
            file_masks[sq] |= bit(rr * 8 + f);
            if (f > 0) adjacent_file_masks[sq] |= bit(rr * 8 + (f - 1));
            if (f < 7) adjacent_file_masks[sq] |= bit(rr * 8 + (f + 1));
        }

        // Passed pawn & outpost masks (outpost = no enemy pawn on adjacent files ahead)
        passed_pawn_masks[WHITE][sq] = outpost_masks[WHITE][sq] = 0ULL;
        for (int rr = r + 1; rr < 8; rr++) {
            for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ff++) {
                passed_pawn_masks[WHITE][sq] |= bit(rr * 8 + ff);
                if (ff != f) outpost_masks[WHITE][sq] |= bit(rr * 8 + ff);
            }
        }
        passed_pawn_masks[BLACK][sq] = outpost_masks[BLACK][sq] = 0ULL;
        for (int rr = r - 1; rr >= 0; rr--) {
            for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ff++) {
                passed_pawn_masks[BLACK][sq] |= bit(rr * 8 + ff);
                if (ff != f) outpost_masks[BLACK][sq] |= bit(rr * 8 + ff);
            }
        }
    }

    for (int p = 0; p < 12; p++)
        for (int sq = 0; sq < 64; sq++) zobrist_pieces[p][sq] = rand64();
    for (int sq = 0; sq < 65; sq++) zobrist_enpassant[sq] = rand64();
    for (int c = 0; c < 16; c++) zobrist_castle[c] = rand64();
    zobrist_side = rand64();
}
