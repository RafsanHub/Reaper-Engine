#include "eval.h"
#include "nnue.h"
#include <algorithm>
#include <cstdlib>

namespace {

// 100% Original Reaper Principled Piece Values & Procedural Square Bonuses
constexpr int mg_mat[6] = { 90, 325, 345, 495, 975, 0 };
constexpr int eg_mat[6] = { 105, 295, 315, 530, 945, 0 };
constexpr int phase_wt[6] = { 0, 1, 1, 2, 4, 0 };

constexpr int file_center[8] = { 0, 1, 2, 3, 3, 2, 1, 0 };
constexpr int rank_center[8] = { 0, 1, 2, 3, 3, 2, 1, 0 };

inline int square_bonus_mg(int pt, int r, int f) {
    int fc = file_center[f], rc = rank_center[r];
    switch (pt) {
        case 0: {
            static constexpr int r_bonus[8] = { 0, -6, 2, 12, 24, 42, 72, 0 };
            int center_push = (r >= 2 && r <= 5) ? (fc * 7 - 5) : (fc * 2);
            return r_bonus[r] + center_push;
        }
        case 1:
            return (fc * 11 + rc * 9 - 28) + ((r >= 3 && r <= 5 && fc >= 1) ? 10 : 0);
        case 2:
            return (fc * 6 + rc * 6 - 14) + ((r == 0) ? -10 : 0) + ((f == r || f + r == 7) ? 6 : 0);
        case 3:
            return (fc * 4 - 4) + ((r == 6) ? 26 : 0) + ((r == 0 && (f == 3 || f == 4)) ? 8 : 0);
        case 4:
            return (fc * 3 + rc * 3 - 8) + ((r >= 4) ? -4 : 0);
        case 5:
            if (r == 0) return (f <= 2 || f >= 6) ? 28 : -24;
            if (r == 1) return (f <= 2 || f >= 6) ? 10 : -22;
            return -28 - r * 8;
        default: return 0;
    }
}

inline int square_bonus_eg(int pt, int r, int f) {
    int fc = file_center[f], rc = rank_center[r];
    switch (pt) {
        case 0: {
            static constexpr int eg_r[8] = { 0, 4, 10, 22, 46, 84, 140, 0 };
            return eg_r[r] - fc * 2;
        }
        case 1: return fc * 9 + rc * 8 - 22;
        case 2: return fc * 6 + rc * 6 - 14;
        case 3: return ((r == 6) ? 20 : 0) + r * 3;
        case 4: return fc * 5 + rc * 5 - 10;
        case 5: return fc * 12 + rc * 12 - 24;
        default: return 0;
    }
}

constexpr int passed_mg[8] = { 0, 6, 12, 22, 42, 74, 118, 0 };
constexpr int passed_eg[8] = { 0, 12, 22, 42, 78, 132, 205, 0 };

constexpr int attack_curve[32] = {
      0,   2,   5,  10,  17,  26,  38,  52,  68,  86, 106, 128, 152, 178, 206, 236,
    268, 300, 332, 364, 396, 426, 456, 484, 510, 535, 558, 580, 600, 618, 635, 650
};

inline int chebyshev_dist(int s1, int s2) {
    return std::max(std::abs((s1 >> 3) - (s2 >> 3)), std::abs((s1 & 7) - (s2 & 7)));
}

inline int compute_king_pressure(const Board& b, int side) {
    int opp = side ^ 1;
    int opp_ksq = lsb(b.bitboards[opp == WHITE ? WK : BK]);
    U64 kzone = king_zone_masks[opp_ksq];
    U64 occ = b.occupancies[BOTH];
    int off = (side == WHITE) ? 0 : 6;
    int units = 0, attackers = 0;

    U64 bb = b.bitboards[WN + off];
    while (bb) { int hits = popcount(knight_attacks[pop_lsb(bb)] & kzone); if (hits) { attackers++; units += hits * 2; } }
    bb = b.bitboards[WB + off];
    while (bb) { int hits = popcount(get_bishop_attacks(pop_lsb(bb), occ) & kzone); if (hits) { attackers++; units += hits * 2; } }
    bb = b.bitboards[WR + off];
    while (bb) { int hits = popcount(get_rook_attacks(pop_lsb(bb), occ) & kzone); if (hits) { attackers++; units += hits * 3; } }
    bb = b.bitboards[WQ + off];
    while (bb) { int hits = popcount(get_queen_attacks(pop_lsb(bb), occ) & kzone); if (hits) { attackers++; units += hits * 5; } }

    if (attackers < 2) return 0;
    U64 opp_pawns = b.bitboards[opp == WHITE ? WP : BP];
    if (!(file_masks[opp_ksq] & opp_pawns)) units += 2;
    if (attackers >= 3) units += 2;
    return attack_curve[std::min(31, units)];
}

} // namespace

int evaluate(const Board& b, const NNUE::Accumulator* acc, int optimism) {
    if (options.use_nnue && NNUE::loaded) {
        int raw = acc ? NNUE::evaluate_acc(*acc, b) : NNUE::evaluate(b);

        int mat = b.total_material();
        int scaled = (raw * (18000 + mat) + optimism * (1400 + mat)) / 24000;
        scaled = (scaled * (200 - b.halfmove)) / 200;

        if (options.aggression != 100 && mat > 2200) {
            int kp = compute_king_pressure(b, b.side) - compute_king_pressure(b, b.side ^ 1);
            int extra = (kp * (options.aggression - 100)) / 480;
            scaled += std::clamp(extra, -55, 55);
        }

        return std::clamp(scaled, -MATE_BOUND + 500, MATE_BOUND - 500);
    }

    int mg[2] = {0, 0}, eg[2] = {0, 0}, phase = 0;
    int king_sq[2] = { lsb(b.bitboards[WK]), lsb(b.bitboards[BK]) };
    U64 occ = b.occupancies[BOTH];
    U64 kzone[2] = { king_zone_masks[king_sq[WHITE]], king_zone_masks[king_sq[BLACK]] };
    int atk_units[2] = {0, 0}, atk_cnt[2] = {0, 0};

    for (int side = WHITE; side <= BLACK; side++) {
        int off = (side == WHITE) ? 0 : 6, opp = side ^ 1;
        U64 our_pawns = b.bitboards[WP + off];
        U64 opp_pawns = b.bitboards[opp == WHITE ? WP : BP];
        U64 all_pawns = our_pawns | opp_pawns;

        for (int pt = 0; pt < 6; pt++) {
            U64 bb = b.bitboards[pt + off];
            while (bb) {
                int sq = pop_lsb(bb);
                int rel_r = (side == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
                int f = sq & 7;
                phase += phase_wt[pt];
                mg[side] += mg_mat[pt] + square_bonus_mg(pt, rel_r, f);
                eg[side] += eg_mat[pt] + square_bonus_eg(pt, rel_r, f);

                if (pt == 0) {
                    if (popcount(our_pawns & file_masks[sq]) > 1) { mg[side] -= 10; eg[side] -= 16; }
                    if (!(our_pawns & adjacent_file_masks[sq]))    { mg[side] -= 12; eg[side] -= 14; }
                    if (!(opp_pawns & passed_pawn_masks[side][sq])) {
                        int bonus_mg = passed_mg[rel_r];
                        int bonus_eg = passed_eg[rel_r];
                        if (rel_r >= 4) {
                            int push_sq = (side == WHITE) ? (sq + 8) : (sq - 8);
                            if (!(occ & bit(push_sq))) { bonus_mg += 8; bonus_eg += 16; }
                        }
                        mg[side] += bonus_mg;
                        eg[side] += bonus_eg;
                    }
                    if (our_pawns & pawn_attacks[opp][sq]) { mg[side] += 10; eg[side] += 8; }
                } else if (pt == 1) {
                    U64 att = knight_attacks[sq];
                    int mob = popcount(att & ~b.occupancies[side]);
                    mg[side] += (mob - 4) * 4; eg[side] += (mob - 4) * 4;
                    if (rel_r >= 3 && rel_r <= 5 && !(opp_pawns & outpost_masks[side][sq])) {
                        if (our_pawns & pawn_attacks[opp][sq]) { mg[side] += 22; eg[side] += 14; }
                    }
                    int kh = popcount(att & kzone[opp]);
                    if (kh) { atk_cnt[side]++; atk_units[side] += kh * 2; }
                } else if (pt == 2) {
                    U64 att = get_bishop_attacks(sq, occ);
                    int mob = popcount(att & ~b.occupancies[side]);
                    mg[side] += (mob - 6) * 4; eg[side] += (mob - 6) * 4;
                    int kh = popcount(att & kzone[opp]);
                    if (kh) { atk_cnt[side]++; atk_units[side] += kh * 2; }
                } else if (pt == 3) {
                    U64 att = get_rook_attacks(sq, occ);
                    int mob = popcount(att & ~b.occupancies[side]);
                    mg[side] += (mob - 6) * 2; eg[side] += (mob - 6) * 4;
                    if (!(file_masks[sq] & all_pawns))       { mg[side] += 22; eg[side] += 12; }
                    else if (!(file_masks[sq] & our_pawns))  { mg[side] += 12; eg[side] += 6; }
                    int kh = popcount(att & kzone[opp]);
                    if (kh) { atk_cnt[side]++; atk_units[side] += kh * 3; }
                } else if (pt == 4) {
                    U64 att = get_queen_attacks(sq, occ);
                    int mob = popcount(att & ~b.occupancies[side]);
                    mg[side] += (mob - 12); eg[side] += (mob - 12) * 2;
                    int kh = popcount(att & kzone[opp]);
                    if (kh) { atk_cnt[side]++; atk_units[side] += kh * 5; }
                }
            }
        }

        if (popcount(b.bitboards[WB + off]) >= 2) { mg[side] += 30; eg[side] += 48; }

        int kf = king_sq[side] & 7, kr = king_sq[side] >> 3;
        int home_r = (side == WHITE) ? 0 : 7;
        if (kr == home_r && (kf <= 2 || kf >= 5)) {
            int srank = (side == WHITE) ? 1 : 6, shield = 0;
            for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); f++) {
                if (our_pawns & bit(srank * 8 + f)) shield++;
                else if (!(file_masks[f] & our_pawns)) atk_units[opp] += 2;
            }
            mg[side] += shield * 16;
        }
    }

    int ramp = std::clamp((b.fullmove - 8) * 5, 0, 100);
    int agg_mult = 95 + ((options.aggression - 95) * ramp) / 100;
    for (int side = WHITE; side <= BLACK; side++) {
        if (atk_cnt[side] >= 2) {
            int atk_bonus = (attack_curve[std::min(31, atk_units[side])] * agg_mult) / 100;
            mg[side] += atk_bonus;
            eg[side] += atk_bonus / 3;
        }
    }

    int mg_score = mg[b.side] - mg[b.side ^ 1];
    int eg_score = eg[b.side] - eg[b.side ^ 1];
    int mg_phase = std::min(phase, 24), eg_phase = 24 - mg_phase;

    if (eg_phase >= 18 && std::abs(eg_score) > 240) {
        int win = (eg_score > 0) ? b.side : (b.side ^ 1);
        int lose_k = king_sq[win ^ 1], win_k = king_sq[win];
        int center_dist = std::abs((lose_k >> 3) - 3) + std::abs((lose_k & 7) - 3);
        int mop_up = center_dist * 10 + (14 - chebyshev_dist(win_k, lose_k)) * 6;
        eg_score += (win == b.side) ? mop_up : -mop_up;
    }

    int score = (mg_score * mg_phase + eg_score * eg_phase) / 24 + 10 + optimism / 4;
    score = (score * (200 - b.halfmove)) / 200;
    return std::clamp(score, -MATE_BOUND + 500, MATE_BOUND - 500);
}
