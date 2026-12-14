#pragma once
// Precomputed attack tables, Magic Bitboards, positional masks, and Zobrist keys.

#include "types.h"

extern U64 pawn_attacks[2][64], knight_attacks[64], king_attacks[64], king_zone_masks[64];
extern U64 bishop_masks[64], rook_masks[64], bishop_magics[64], rook_magics[64];
extern int bishop_shifts[64], rook_shifts[64];
extern U64 bishop_attacks[64][512], rook_attacks[64][4096];

extern U64 file_masks[64], adjacent_file_masks[64], passed_pawn_masks[2][64];
extern U64 outpost_masks[2][64], rank_masks[8];

extern U64 zobrist_pieces[12][64], zobrist_enpassant[65], zobrist_castle[16], zobrist_side;

void init_attacks();

inline U64 get_bishop_attacks(int sq, U64 occ) {
    return bishop_attacks[sq][((occ & bishop_masks[sq]) * bishop_magics[sq]) >> bishop_shifts[sq]];
}
inline U64 get_rook_attacks(int sq, U64 occ) {
    return rook_attacks[sq][((occ & rook_masks[sq]) * rook_magics[sq]) >> rook_shifts[sq]];
}
inline U64 get_queen_attacks(int sq, U64 occ) {
    return get_bishop_attacks(sq, occ) | get_rook_attacks(sq, occ);
}
