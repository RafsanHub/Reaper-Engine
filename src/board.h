#pragma once
// Bitboard state, FEN parsing, legal move execution, and Static Exchange Evaluation (SEE).

#include "types.h"
#include "attacks.h"

struct Board {
    U64 bitboards[12];
    U64 occupancies[3];
    int side = WHITE, enpassant = NO_SQ, castle = 0, halfmove = 0, fullmove = 1;
    U64 hash_key = 0ULL;

    void clear();
    U64 compute_hash() const;
    int piece_on(int sq) const;
    bool is_square_attacked(int sq, int by_side) const;
    bool in_check() const;
    bool has_non_pawn_material(int c) const;
    U64 attackers_to(int sq, U64 occ) const;
    bool see_ge(Move m, int threshold) const;

    void parse_fen(const std::string& fen);
    bool make_move(Move m);
    void make_null_move();
    void print_board() const;
};
