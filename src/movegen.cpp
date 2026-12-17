#include "movegen.h"

namespace {
inline void add_promotions(MoveList& list, int from, int to, int pawn, int base_promo, int cap) {
    list.add(encode_move(from, to, pawn, base_promo + 4, cap, 0, 0, 0)); // Queen
    list.add(encode_move(from, to, pawn, base_promo + 3, cap, 0, 0, 0)); // Rook
    list.add(encode_move(from, to, pawn, base_promo + 2, cap, 0, 0, 0)); // Bishop
    list.add(encode_move(from, to, pawn, base_promo + 1, cap, 0, 0, 0)); // Knight
}
} // namespace

void generate_moves(const Board& b, MoveList& list, bool captures_only) {
    list.count = 0;
    int side = b.side, opp = side ^ 1, offset = (side == WHITE) ? 0 : 6;
    U64 us = b.occupancies[side], them = b.occupancies[opp], both = b.occupancies[BOTH];

    // 1. Pawns (pushes, double pushes, promotions, captures, en passant)
    int pawn = offset;
    int push_dir = (side == WHITE) ? 8 : -8;
    int promo_rank = (side == WHITE) ? 6 : 1;
    int start_rank = (side == WHITE) ? 1 : 6;

    U64 pawns = b.bitboards[pawn];
    while (pawns) {
        int from = pop_lsb(pawns);
        int to = from + push_dir;
        int rank = from >> 3;

        if (!(both & bit(to))) {
            if (rank == promo_rank) {
                if (captures_only) list.add(encode_move(from, to, pawn, offset + 4, 0, 0, 0, 0));
                else add_promotions(list, from, to, pawn, offset, 0);
            } else if (!captures_only) {
                list.add(encode_move(from, to, pawn, NO_PIECE, 0, 0, 0, 0));
                if (rank == start_rank && !(both & bit(to + push_dir)))
                    list.add(encode_move(from, to + push_dir, pawn, NO_PIECE, 0, 1, 0, 0));
            }
        }

        U64 atks = pawn_attacks[side][from] & them;
        while (atks) {
            int cap_sq = pop_lsb(atks);
            if (rank == promo_rank) add_promotions(list, from, cap_sq, pawn, offset, 1);
            else list.add(encode_move(from, cap_sq, pawn, NO_PIECE, 1, 0, 0, 0));
        }

        if (b.enpassant != NO_SQ && (pawn_attacks[side][from] & bit(b.enpassant)))
            list.add(encode_move(from, b.enpassant, pawn, NO_PIECE, 1, 0, 1, 0));
    }

    // 2. Castling
    if (!captures_only) {
        if (side == WHITE) {
            if ((b.castle & WK_CASTLE) && !(both & (bit(F1) | bit(G1))) &&
                !b.is_square_attacked(E1, BLACK) && !b.is_square_attacked(F1, BLACK) && !b.is_square_attacked(G1, BLACK))
                list.add(encode_move(E1, G1, WK, NO_PIECE, 0, 0, 0, 1));
            if ((b.castle & WQ_CASTLE) && !(both & (bit(D1) | bit(C1) | bit(B1))) &&
                !b.is_square_attacked(E1, BLACK) && !b.is_square_attacked(D1, BLACK) && !b.is_square_attacked(C1, BLACK))
                list.add(encode_move(E1, C1, WK, NO_PIECE, 0, 0, 0, 1));
        } else {
            if ((b.castle & BK_CASTLE) && !(both & (bit(F8) | bit(G8))) &&
                !b.is_square_attacked(E8, WHITE) && !b.is_square_attacked(F8, WHITE) && !b.is_square_attacked(G8, WHITE))
                list.add(encode_move(E8, G8, BK, NO_PIECE, 0, 0, 0, 1));
            if ((b.castle & BQ_CASTLE) && !(both & (bit(D8) | bit(C8) | bit(B8))) &&
                !b.is_square_attacked(E8, WHITE) && !b.is_square_attacked(D8, WHITE) && !b.is_square_attacked(C8, WHITE))
                list.add(encode_move(E8, C8, BK, NO_PIECE, 0, 0, 0, 1));
        }
    }

    // 3. Knights, Bishops, Rooks, Queens, King
    U64 target_mask = captures_only ? them : ~us;
    for (int pt = 1; pt <= 5; pt++) {
        int piece = offset + pt;
        U64 bb = b.bitboards[piece];
        while (bb) {
            int from = pop_lsb(bb);
            U64 atks = (pt == 1) ? knight_attacks[from]
                     : (pt == 2) ? get_bishop_attacks(from, both)
                     : (pt == 3) ? get_rook_attacks(from, both)
                     : (pt == 4) ? get_queen_attacks(from, both)
                                 : king_attacks[from];
            atks &= target_mask;
            while (atks) {
                int to = pop_lsb(atks);
                list.add(encode_move(from, to, piece, NO_PIECE, (them & bit(to)) ? 1 : 0, 0, 0, 0));
            }
        }
    }
}


void generate_quiets(const Board& b, MoveList& list) {
    list.count = 0;
    int side = b.side, offset = (side == WHITE) ? 0 : 6;
    U64 both = b.occupancies[BOTH], empty = ~both;

    int pawn = offset;
    int push_dir = (side == WHITE) ? 8 : -8;
    int promo_rank = (side == WHITE) ? 6 : 1;
    int start_rank = (side == WHITE) ? 1 : 6;

    U64 pawns = b.bitboards[pawn];
    while (pawns) {
        int from = pop_lsb(pawns);
        int to = from + push_dir;
        if (both & bit(to)) continue;
        int rank = from >> 3;
        if (rank == promo_rank) {
            list.add(encode_move(from, to, pawn, offset + 3, 0, 0, 0, 0));
            list.add(encode_move(from, to, pawn, offset + 2, 0, 0, 0, 0));
            list.add(encode_move(from, to, pawn, offset + 1, 0, 0, 0, 0));
        } else {
            list.add(encode_move(from, to, pawn, NO_PIECE, 0, 0, 0, 0));
            if (rank == start_rank && !(both & bit(to + push_dir)))
                list.add(encode_move(from, to + push_dir, pawn, NO_PIECE, 0, 1, 0, 0));
        }
    }

    if (side == WHITE) {
        if ((b.castle & WK_CASTLE) && !(both & (bit(F1) | bit(G1))) &&
            !b.is_square_attacked(E1, BLACK) && !b.is_square_attacked(F1, BLACK) && !b.is_square_attacked(G1, BLACK))
            list.add(encode_move(E1, G1, WK, NO_PIECE, 0, 0, 0, 1));
        if ((b.castle & WQ_CASTLE) && !(both & (bit(D1) | bit(C1) | bit(B1))) &&
            !b.is_square_attacked(E1, BLACK) && !b.is_square_attacked(D1, BLACK) && !b.is_square_attacked(C1, BLACK))
            list.add(encode_move(E1, C1, WK, NO_PIECE, 0, 0, 0, 1));
    } else {
        if ((b.castle & BK_CASTLE) && !(both & (bit(F8) | bit(G8))) &&
            !b.is_square_attacked(E8, WHITE) && !b.is_square_attacked(F8, WHITE) && !b.is_square_attacked(G8, WHITE))
            list.add(encode_move(E8, G8, BK, NO_PIECE, 0, 0, 0, 1));
        if ((b.castle & BQ_CASTLE) && !(both & (bit(D8) | bit(C8) | bit(B8))) &&
            !b.is_square_attacked(E8, WHITE) && !b.is_square_attacked(D8, WHITE) && !b.is_square_attacked(C8, WHITE))
            list.add(encode_move(E8, C8, BK, NO_PIECE, 0, 0, 0, 1));
    }

    for (int pt = 1; pt <= 5; pt++) {
        int piece = offset + pt;
        U64 bb = b.bitboards[piece];
        while (bb) {
            int from = pop_lsb(bb);
            U64 atks = (pt == 1) ? knight_attacks[from]
                     : (pt == 2) ? get_bishop_attacks(from, both)
                     : (pt == 3) ? get_rook_attacks(from, both)
                     : (pt == 4) ? get_queen_attacks(from, both)
                                 : king_attacks[from];
            atks &= empty;
            while (atks) {
                int to = pop_lsb(atks);
                list.add(encode_move(from, to, piece, NO_PIECE, 0, 0, 0, 0));
            }
        }
    }
}

Move parse_uci_move(const Board& b, const std::string& str) {
    MoveList list;
    generate_moves(b, list, false);
    for (int i = 0; i < list.count; i++) {
        if (move_to_uci(list.moves[i]) == str) {
            Board tmp = b;
            if (tmp.make_move(list.moves[i])) return list.moves[i];
        }
    }
    return 0;
}

U64 perft(const Board& b, int depth) {
    if (depth == 0) return 1ULL;
    MoveList list;
    generate_moves(b, list, false);
    U64 total = 0;
    for (int i = 0; i < list.count; i++) {
        Board next = b;
        if (!next.make_move(list.moves[i])) continue;
        total += (depth == 1) ? 1ULL : perft(next, depth - 1);
    }
    return total;
}
