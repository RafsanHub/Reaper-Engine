#include "board.h"
#include <cstring>
#include <sstream>
#include <iostream>

// Castling mask table: clears castling rights when king/rook moves or is captured
static constexpr int castle_rights_table[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,  15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,  15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,  15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,   7, 15, 15, 15,  3, 15, 15, 11
};
static constexpr int see_values[7] = { 100, 320, 330, 500, 950, 20000, 0 };

inline void xor_piece_keys(U64& hash_key, U64& pawn_key, U64 non_pawn_key[2],
                           U64& minor_key, U64& major_key, int piece, int sq) {
    U64 k = zobrist_pieces[piece][sq];
    hash_key ^= k;
    int pt = piece % 6;
    if (pt == 0) {
        pawn_key ^= k;
    } else {
        non_pawn_key[piece >= 6 ? BLACK : WHITE] ^= k;
        if (pt == 1 || pt == 2 || pt == 5) minor_key ^= k;
        if (pt == 3 || pt == 4 || pt == 5) major_key ^= k;
    }
}

void Board::clear() {
    std::memset(bitboards, 0, sizeof(bitboards));
    std::memset(occupancies, 0, sizeof(occupancies));
    std::memset(mailbox, NO_PIECE, sizeof(mailbox));
    side = WHITE; enpassant = NO_SQ; castle = 0; halfmove = 0; fullmove = 1;
    hash_key = 0ULL;
    pawn_key = 0ULL;
    non_pawn_key[0] = non_pawn_key[1] = 0ULL;
    minor_key = 0ULL;
    major_key = 0ULL;
}

U64 Board::compute_hash() const {
    U64 h = 0ULL;
    for (int p = 0; p < 12; p++) {
        U64 bb = bitboards[p];
        while (bb) h ^= zobrist_pieces[p][pop_lsb(bb)];
    }
    if (enpassant != NO_SQ) h ^= zobrist_enpassant[enpassant];
    h ^= zobrist_castle[castle];
    if (side == BLACK) h ^= zobrist_side;
    return h;
}

void Board::recompute_corr_keys() {
    pawn_key = 0ULL;
    non_pawn_key[0] = non_pawn_key[1] = 0ULL;
    minor_key = 0ULL;
    major_key = 0ULL;
    for (int p = 0; p < 12; p++) {
        U64 bb = bitboards[p];
        int pt = p % 6;
        int col = (p >= 6) ? BLACK : WHITE;
        while (bb) {
            U64 k = zobrist_pieces[p][pop_lsb(bb)];
            if (pt == 0) {
                pawn_key ^= k;
            } else {
                non_pawn_key[col] ^= k;
                if (pt == 1 || pt == 2 || pt == 5) minor_key ^= k;
                if (pt == 3 || pt == 4 || pt == 5) major_key ^= k;
            }
        }
    }
}

bool Board::is_square_attacked(int sq, int by_side) const {
    if (by_side == WHITE) {
        return (pawn_attacks[BLACK][sq] & bitboards[WP]) ||
               (knight_attacks[sq] & bitboards[WN]) ||
               (king_attacks[sq] & bitboards[WK]) ||
               (get_bishop_attacks(sq, occupancies[BOTH]) & (bitboards[WB] | bitboards[WQ])) ||
               (get_rook_attacks(sq, occupancies[BOTH]) & (bitboards[WR] | bitboards[WQ]));
    }
    return (pawn_attacks[WHITE][sq] & bitboards[BP]) ||
           (knight_attacks[sq] & bitboards[BN]) ||
           (king_attacks[sq] & bitboards[BK]) ||
           (get_bishop_attacks(sq, occupancies[BOTH]) & (bitboards[BB] | bitboards[BQ])) ||
           (get_rook_attacks(sq, occupancies[BOTH]) & (bitboards[BR] | bitboards[BQ]));
}

bool Board::in_check() const {
    return is_square_attacked(lsb(bitboards[side == WHITE ? WK : BK]), side ^ 1);
}

bool Board::has_non_pawn_material(int c) const {
    return (c == WHITE) ? ((bitboards[WN] | bitboards[WB] | bitboards[WR] | bitboards[WQ]) != 0)
                        : ((bitboards[BN] | bitboards[BB] | bitboards[BR] | bitboards[BQ]) != 0);
}

int Board::non_pawn_material_total() const {
    return 320 * popcount(bitboards[WN] | bitboards[BN])
         + 330 * popcount(bitboards[WB] | bitboards[BB])
         + 500 * popcount(bitboards[WR] | bitboards[BR])
         + 950 * popcount(bitboards[WQ] | bitboards[BQ]);
}

U64 Board::attackers_to(int sq, U64 occ) const {
    return (pawn_attacks[BLACK][sq] & bitboards[WP]) | (pawn_attacks[WHITE][sq] & bitboards[BP]) |
           (knight_attacks[sq] & (bitboards[WN] | bitboards[BN])) |
           (king_attacks[sq]   & (bitboards[WK] | bitboards[BK])) |
           (get_bishop_attacks(sq, occ) & (bitboards[WB] | bitboards[BB] | bitboards[WQ] | bitboards[BQ])) |
           (get_rook_attacks(sq, occ)   & (bitboards[WR] | bitboards[BR] | bitboards[WQ] | bitboards[BQ]));
}

// Fast Static Exchange Evaluation: returns true if capture sequence scores >= threshold
bool Board::see_ge(Move m, int threshold) const {
    if (move_is_ep(m) || move_is_cas(m)) return threshold <= 0;
    int from = move_from(m), to = move_to(m), promo = move_promo(m);
    int victim = mailbox[to];
    int next_victim = (promo != NO_PIECE) ? (promo % 6) : (move_piece(m) % 6);

    int balance = (victim != NO_PIECE ? see_values[victim % 6] : 0)
                + (promo != NO_PIECE ? (see_values[promo % 6] - see_values[0]) : 0) - threshold;
    if (balance < 0) return false;
    balance -= see_values[next_victim];
    if (balance >= 0) return true;

    U64 occ = (occupancies[BOTH] ^ bit(from)) | bit(to);
    U64 attackers = attackers_to(to, occ) & occ;
    U64 diag = bitboards[WB] | bitboards[BB] | bitboards[WQ] | bitboards[BQ];
    U64 orth = bitboards[WR] | bitboards[BR] | bitboards[WQ] | bitboards[BQ];

    int stm = side ^ 1;
    while (true) {
        U64 my_atks = attackers & occupancies[stm];
        if (!my_atks) break;
        int pt = 0, offset = (stm == WHITE) ? 0 : 6;
        U64 subset = 0ULL;
        for (pt = 0; pt < 6; pt++) { subset = my_atks & bitboards[offset + pt]; if (subset) break; }
        if (!subset) break;

        stm ^= 1;
        balance = -balance - 1 - see_values[pt];
        if (balance >= 0) {
            if (pt == 5 && (attackers & occupancies[stm])) stm ^= 1;
            break;
        }
        occ ^= bit(lsb(subset));
        if (pt == 0 || pt == 2 || pt == 4) attackers |= get_bishop_attacks(to, occ) & diag;
        if (pt == 3 || pt == 4)            attackers |= get_rook_attacks(to, occ) & orth;
        attackers &= occ;
    }
    return stm != side;
}

// Fast exact pseudo-legal validator for TT-move-first staged movegen (protects against hash collisions)
bool Board::is_pseudo_legal(Move m) const {
    if (!m) return false;
    int from  = move_from(m);
    int to    = move_to(m);
    int piece = move_piece(m);
    int promo = move_promo(m);
    bool cap  = move_is_cap(m);
    bool dp   = move_is_dp(m);
    bool ep   = move_is_ep(m);
    bool cas  = move_is_cas(m);

    if (from == to || piece >= NO_PIECE) return false;
    if (mailbox[from] != piece) return false;
    int p_color = (piece >= 6) ? BLACK : WHITE;
    if (p_color != side) return false;

    U64 us = occupancies[side], them = occupancies[side ^ 1], both = occupancies[BOTH];
    if (us & bit(to)) return false;

    int pt = piece % 6;
    if (cas) {
        if (pt != 5 || cap || dp || ep || promo != NO_PIECE) return false;
        if (side == WHITE) {
            if (from == E1 && to == G1)
                return (castle & WK_CASTLE) && !(both & (bit(F1) | bit(G1))) &&
                       !is_square_attacked(E1, BLACK) && !is_square_attacked(F1, BLACK) && !is_square_attacked(G1, BLACK);
            if (from == E1 && to == C1)
                return (castle & WQ_CASTLE) && !(both & (bit(D1) | bit(C1) | bit(B1))) &&
                       !is_square_attacked(E1, BLACK) && !is_square_attacked(D1, BLACK) && !is_square_attacked(C1, BLACK);
        } else {
            if (from == E8 && to == G8)
                return (castle & BK_CASTLE) && !(both & (bit(F8) | bit(G8))) &&
                       !is_square_attacked(E8, WHITE) && !is_square_attacked(F8, WHITE) && !is_square_attacked(G8, WHITE);
            if (from == E8 && to == C8)
                return (castle & BQ_CASTLE) && !(both & (bit(D8) | bit(C8) | bit(B8))) &&
                       !is_square_attacked(E8, WHITE) && !is_square_attacked(D8, WHITE) && !is_square_attacked(C8, WHITE);
        }
        return false;
    }

    if (ep) {
        if (pt != 0 || !cap || dp || promo != NO_PIECE) return false;
        if (to != enpassant || enpassant == NO_SQ) return false;
        return (pawn_attacks[side][from] & bit(to)) != 0;
    }

    // Normal capture flag must match occupancy
    bool occ_them = (them & bit(to)) != 0;
    if (cap != occ_them) return false;
    if (cap && (mailbox[to] == WK || mailbox[to] == BK)) return false;

    if (pt == 0) {
        int dir = (side == WHITE) ? 8 : -8;
        int rank = from >> 3;
        int promo_rank = (side == WHITE) ? 6 : 1;
        int start_rank = (side == WHITE) ? 1 : 6;
        if (rank == promo_rank) {
            int base = (side == WHITE) ? 0 : 6;
            if (promo < base + 1 || promo > base + 4) return false;
        } else {
            if (promo != NO_PIECE) return false;
        }
        if (cap) {
            if (dp) return false;
            return (pawn_attacks[side][from] & bit(to)) != 0;
        }
        if (dp) {
            return rank == start_rank && to == from + 2 * dir &&
                   !(both & bit(from + dir)) && !(both & bit(to));
        }
        return to == from + dir && !(both & bit(to));
    }

    if (dp || promo != NO_PIECE) return false;
    U64 atks = (pt == 1) ? knight_attacks[from]
             : (pt == 2) ? get_bishop_attacks(from, both)
             : (pt == 3) ? get_rook_attacks(from, both)
             : (pt == 4) ? get_queen_attacks(from, both)
                         : king_attacks[from];
    return (atks & bit(to)) != 0;
}

void Board::parse_fen(const std::string& fen) {
    clear();
    std::istringstream iss(fen);
    std::string placement, turn, castling, ep;
    iss >> placement >> turn >> castling >> ep;

    int rank = 7, file = 0;
    for (char c : placement) {
        if (c == '/') { rank--; file = 0; }
        else if (c >= '1' && c <= '8') { file += (c - '0'); }
        else {
            const char* pstr = "PNBRQKpnbrqk";
            const char* pos = std::strchr(pstr, c);
            if (pos) {
                int p  = (int)(pos - pstr);
                int sq = rank * 8 + file;
                bitboards[p] |= bit(sq);
                mailbox[sq] = (uint8_t)p;
                file++;
            }
        }
    }
    side = (turn == "b") ? BLACK : WHITE;
    for (char c : castling) {
        if (c == 'K') castle |= WK_CASTLE; else if (c == 'Q') castle |= WQ_CASTLE;
        else if (c == 'k') castle |= BK_CASTLE; else if (c == 'q') castle |= BQ_CASTLE;
    }
    if (ep != "-" && ep.size() == 2) enpassant = (ep[1] - '1') * 8 + (ep[0] - 'a');
    if (!(iss >> halfmove)) halfmove = 0;
    if (!(iss >> fullmove)) fullmove = 1;

    for (int p = WP; p <= WK; p++) occupancies[WHITE] |= bitboards[p];
    for (int p = BP; p <= BK; p++) occupancies[BLACK] |= bitboards[p];
    occupancies[BOTH] = occupancies[WHITE] | occupancies[BLACK];
    hash_key = compute_hash();
    recompute_corr_keys();
}

bool Board::make_move(Move m) {
    int from = move_from(m), to = move_to(m), piece = move_piece(m), promo = move_promo(m);
    bool cap = move_is_cap(m), dp = move_is_dp(m), ep = move_is_ep(m), cas = move_is_cas(m);

    if (enpassant != NO_SQ) hash_key ^= zobrist_enpassant[enpassant];
    hash_key ^= zobrist_castle[castle];

    if (cap) {
        if (ep) {
            int cap_sq = (side == WHITE) ? (to - 8) : (to + 8);
            int cap_p  = (side == WHITE) ? BP : WP;
            bitboards[cap_p]      ^= bit(cap_sq);
            occupancies[side ^ 1] ^= bit(cap_sq);
            mailbox[cap_sq]        = NO_PIECE;
            xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, cap_p, cap_sq);
        } else {
            int cap_p = mailbox[to];
            if (cap_p != NO_PIECE) {
                bitboards[cap_p]      ^= bit(to);
                occupancies[side ^ 1] ^= bit(to);
                xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, cap_p, to);
            }
        }
    }

    U64 from_to = bit(from) | bit(to);
    bitboards[piece]  ^= from_to;
    occupancies[side] ^= from_to;
    mailbox[from]      = NO_PIECE;
    mailbox[to]        = (uint8_t)piece;
    xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, piece, from);
    xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, piece, to);
    halfmove = (piece == WP || piece == BP || cap) ? 0 : (halfmove + 1);

    if (promo != NO_PIECE) {
        bitboards[piece] ^= bit(to);
        bitboards[promo] ^= bit(to);
        mailbox[to]       = (uint8_t)promo;
        xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, piece, to);
        xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, promo, to);
    }

    if (cas) {
        int r_from = 0, r_to = 0, r_piece = (side == WHITE) ? WR : BR;
        if      (to == G1) { r_from = H1; r_to = F1; }
        else if (to == C1) { r_from = A1; r_to = D1; }
        else if (to == G8) { r_from = H8; r_to = F8; }
        else if (to == C8) { r_from = A8; r_to = D8; }
        U64 r_ft = bit(r_from) | bit(r_to);
        bitboards[r_piece] ^= r_ft;
        occupancies[side]  ^= r_ft;
        mailbox[r_from]     = NO_PIECE;
        mailbox[r_to]       = (uint8_t)r_piece;
        xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, r_piece, r_from);
        xor_piece_keys(hash_key, pawn_key, non_pawn_key, minor_key, major_key, r_piece, r_to);
    }

    enpassant = dp ? ((side == WHITE) ? (to - 8) : (to + 8)) : NO_SQ;
    if (enpassant != NO_SQ) hash_key ^= zobrist_enpassant[enpassant];

    castle &= castle_rights_table[from] & castle_rights_table[to];
    hash_key ^= zobrist_castle[castle];
    occupancies[BOTH] = occupancies[WHITE] | occupancies[BLACK];

    // Reject illegal move if our own king is left in check
    if (is_square_attacked(lsb(bitboards[side == WHITE ? WK : BK]), side ^ 1)) return false;

    if (side == BLACK) fullmove++;
    side ^= 1;
    hash_key ^= zobrist_side;
    return true;
}

void Board::make_null_move() {
    if (enpassant != NO_SQ) { hash_key ^= zobrist_enpassant[enpassant]; enpassant = NO_SQ; }
    side ^= 1;
    hash_key ^= zobrist_side;
}

void Board::print_board() const {
    const char* pchars = "PNBRQKpnbrqk.";
    for (int r = 7; r >= 0; r--) {
        std::cout << (r + 1) << "  ";
        for (int f = 0; f < 8; f++) std::cout << pchars[mailbox[r * 8 + f]] << ' ';
        std::cout << '\n';
    }
    std::cout << "   a b c d e f g h\nSide: " << (side == WHITE ? "White" : "Black")
              << " | Fullmove: " << fullmove << " | Hash: 0x" << std::hex << hash_key << std::dec << std::endl;
}

int Board::total_material() const {
    return popcount(bitboards[WP] | bitboards[BP]) * 100
         + popcount(bitboards[WN] | bitboards[BN]) * 315
         + popcount(bitboards[WB] | bitboards[BB]) * 335
         + popcount(bitboards[WR] | bitboards[BR]) * 510
         + popcount(bitboards[WQ] | bitboards[BQ]) * 960;
}

U64 Board::compute_threats(int by_side) const {
    U64 occ = occupancies[BOTH];
    U64 threats = 0ULL;

    if (by_side == WHITE) {
        U64 wp = bitboards[WP];
        threats |= ((wp & NOT_A_FILE) << 7) | ((wp & NOT_H_FILE) << 9);
    } else {
        U64 bp = bitboards[BP];
        threats |= ((bp & NOT_H_FILE) >> 7) | ((bp & NOT_A_FILE) >> 9);
    }

    int off = (by_side == WHITE) ? 0 : 6;
    U64 bb = bitboards[WN + off];
    while (bb) threats |= knight_attacks[pop_lsb(bb)];

    U64 bq = bitboards[WB + off] | bitboards[WQ + off];
    while (bq) threats |= get_bishop_attacks(pop_lsb(bq), occ);

    U64 rq = bitboards[WR + off] | bitboards[WQ + off];
    while (rq) threats |= get_rook_attacks(pop_lsb(rq), occ);

    if (bitboards[WK + off]) threats |= king_attacks[lsb(bitboards[WK + off])];
    return threats;
}

std::string Board::to_fen() const {
    static constexpr char pchars[12] = {'P','N','B','R','Q','K','p','n','b','r','q','k'};
    std::string fen;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int p = mailbox[r * 8 + f];
            if (p == NO_PIECE) { empty++; }
            else {
                if (empty) { fen += char('0' + empty); empty = 0; }
                fen += pchars[p];
            }
        }
        if (empty) fen += char('0' + empty);
        if (r > 0) fen += '/';
    }
    fen += (side == WHITE) ? " w " : " b ";
    if (!castle) fen += '-';
    else {
        if (castle & WK_CASTLE) fen += 'K';
        if (castle & WQ_CASTLE) fen += 'Q';
        if (castle & BK_CASTLE) fen += 'k';
        if (castle & BQ_CASTLE) fen += 'q';
    }
    fen += ' ';
    fen += (enpassant == NO_SQ) ? "-" : sq_to_str(enpassant);
    fen += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
    return fen;
}
