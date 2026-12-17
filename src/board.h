#pragma once
// Reaper 3.0 Apex V3 — Bitboard + O(1) Mailbox state, FEN, Zobrist & Piece-Corr keys, Threat maps, SEE.

#include "types.h"
#include "attacks.h"

struct Board {
    U64 bitboards[12];
    U64 occupancies[3];
    uint8_t mailbox[64];
    int side = WHITE, enpassant = NO_SQ, castle = 0, halfmove = 0, fullmove = 1;
    U64 hash_key = 0ULL;
    U64 pawn_key = 0ULL;
    U64 non_pawn_key[2] = {0ULL, 0ULL};
    U64 minor_key = 0ULL;
    U64 major_key = 0ULL;

    void clear();
    U64 compute_hash() const;
    void recompute_corr_keys();
    inline int piece_on(int sq) const { return (int)mailbox[sq]; }
    bool is_square_attacked(int sq, int by_side) const;
    bool in_check() const;
    bool has_non_pawn_material(int c) const;
    int non_pawn_material_total() const;
    int total_material() const;
    U64 compute_threats(int by_side) const;
    U64 attackers_to(int sq, U64 occ) const;
    bool see_ge(Move m, int threshold) const;
    bool is_pseudo_legal(Move m) const;

    void parse_fen(const std::string& fen);
    std::string to_fen() const;
    bool make_move(Move m);
    void make_null_move();
    void print_board() const;
};
