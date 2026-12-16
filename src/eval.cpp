#include "eval.h"
#include "nnue.h"
#include <algorithm>
#include <cstdlib>

// PeSTO Tapered Piece Values & Piece-Square Tables (MG / EG)
static constexpr int mg_value[6] = { 82, 337, 365, 477, 1025, 0 };
static constexpr int eg_value[6] = { 94, 281, 297, 512,  936, 0 };
static constexpr int game_phase_inc[6] = { 0, 1, 1, 2, 4, 0 };

static constexpr int mg_pst[6][64] = {
    {   0,   0,   0,   0,   0,   0,   0,   0,  98, 134,  61,  95,  68, 126,  34, -11,
       -6,   7,  26,  31,  65,  56,  25, -20, -14,  13,   6,  21,  23,  12,  17, -23,
      -27,  -2,  -5,  12,  17,   6,  10, -25, -26,  -4,  -4, -10,   3,   3,  33, -12,
      -35,  -1, -20, -23, -15,  24,  38, -22,   0,   0,   0,   0,   0,   0,   0,   0 },
    {-167, -89, -34, -49,  61, -97, -15,-107, -73, -41,  72,  36,  23,  62,   7, -17,
      -47,  60,  37,  65,  84, 129,  73,  44,  -9,  17,  19,  53,  37,  69,  18,  22,
      -13,   4,  16,  13,  28,  19,  21,  -8, -23,  -9,  12,  10,  19,  17,  25, -16,
      -29, -53, -12,  -3,  -1,  18, -14, -19,-105, -21, -58, -33, -17, -28, -19, -23 },
    { -29,   4, -82, -37, -25, -42,   7,  -8, -26,  16, -18, -13,  30,  59,  18, -47,
      -16,  37,  43,  40,  35,  50,  37,  -2,  -4,   5,  19,  50,  37,  37,   7,  -2,
       -6,  13,  13,  26,  34,  12,  10,   4,   0,  15,  15,  15,  14,  27,  18,  10,
        4,  15,  16,   0,   7,  21,  33,   1, -33,  -3, -14, -21, -13, -12, -39, -21 },
    {  32,  42,  32,  51,  63,   9,  31,  43,  27,  32,  58,  62,  80,  67,  26,  44,
       -5,  19,  26,  36,  17,  45,  61,  16, -24, -11,   7,  26,  24,  35,  -8, -20,
      -36, -26, -12,  -1,   9,  -7,   6, -23, -45, -25, -16, -17,   3,   0,  -5, -33,
      -44, -16, -20,  -9,  -1,  11,  -6, -71, -19, -13,   1,  17,  16,   7, -37, -26 },
    { -28,   0,  29,  12,  59,  44,  43,  45, -24, -39,  -5,   1, -16,  57,  28,  54,
      -13, -17,   7,   8,  29,  56,  47,  57, -27, -27, -16, -16,  -1,  17,  -2,   1,
       -9, -26,  -9, -10,  -2,  -4,   3,  -3, -14,   2, -11,  -2,  -5,   2,  14,   5,
      -35,  -8,  11,   2,   8,  15,  -3,   1,  -1, -18,  -9,  10, -15, -25, -31, -50 },
    { -65,  23,  16, -15, -56, -34,   2,  13,  29,  -1, -20,  -7,  -8,  -4, -38, -29,
       -9,  24,   2, -16, -20,   6,  22, -22, -17, -20, -12, -27, -30, -25, -14, -36,
      -49,  -1, -27, -39, -46, -44, -33, -51, -14, -14, -22, -46, -44, -30, -15, -27,
        1,   7,  -8, -64, -43, -16,   9,   8, -15,  36,  12, -54,   8, -28,  24,  14 }
};

static constexpr int eg_pst[6][64] = {
    {   0,   0,   0,   0,   0,   0,   0,   0, 178, 173, 158, 134, 147, 132, 165, 187,
       94, 100,  85,  67,  56,  53,  82,  84,  32,  24,  13,   5,  -2,   4,  17,  17,
       13,   9,  -3,  -7,  -7,  -8,   3,  -1,   4,   7,  -6,   1,   0,  -5,  -1,  -8,
       13,   8,   8,  10,  13,   0,   2,  -7,   0,   0,   0,   0,   0,   0,   0,   0 },
    { -58, -38, -13, -28, -31, -27, -63, -99, -25,  -8, -25,  -2,  -9, -25, -24, -52,
      -24, -20,  10,   9,  -1,  -9, -19, -41, -17,   3,  22,  22,  22,  11,   8, -18,
      -18,  -6,  16,  25,  16,  17,   4, -18, -23,  -3,  -1,  15,  10,  -3, -20, -22,
      -42, -20, -10,  -5,  -2, -20, -23, -44, -29, -51, -23, -15, -22, -18, -50, -64 },
    { -14, -21, -11,  -8,  -7,  -9, -17, -24,  -8,  -4,   7, -12,  -3, -13,  -4, -14,
        2,  -8,   0,  -1,  -2,   6,   0,   4,  -3,   9,  12,   9,  14,  10,   3,   2,
       -6,   3,  13,  19,   7,  10,  -3,  -9, -12,  -3,   8,  10,  13,   3,  -7, -15,
      -14, -18,  -7,  -1,   4,  -9, -15, -27, -23,  -9, -23,  -5,  -9, -16,  -5, -17 },
    {  13,  10,  18,  15,  12,  12,   8,   5,  11,  13,  13,  11,  -3,   3,   8,   3,
        7,   7,   7,   5,   4,  -3,  -5,  -3,   4,   3,  13,   1,   2,   1,  -1,   2,
        3,   5,   8,   4,  -5,  -6,  -8, -11,  -4,   0,  -5,  -1,  -7, -12,  -8, -16,
       -6,  -6,   0,   2,  -9,  -9, -11,  -3,  -9,   2,   3,  -1,  -5, -13,   4, -20 },
    {  -9,  22,  22,  27,  27,  19,  10,  20, -17,  20,  32,  41,  58,  25,  30,   0,
      -20,   6,   9,  49,  47,  35,  19,   9,   3,  22,  24,  45,  57,  40,  57,  36,
      -18,  28,  19,  47,  31,  34,  39,  23, -16, -27,  15,   6,   9,  17,  10,   5,
      -22, -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43,  -5, -32, -20, -41 },
    { -74, -35, -18, -18, -11,  15,   4, -17, -12,  17,  14,  17,  17,  38,  23,  11,
       10,  17,  23,  15,  20,  45,  44,  13,  -8,  22,  24,  27,  26,  33,  26,   3,
      -18,  -4,  21,  24,  27,  23,   9, -11, -19,  -3,  11,  21,  23,  16,   7,  -9,
      -27, -11,   4,  13,  14,   4,  -5, -17, -53, -34, -21, -11, -28, -14, -24, -43 }
};

static constexpr int passed_pawn_bonus[8]  = { 0, 6, 14, 28, 48, 82, 140, 0 };
static constexpr int king_attack_weight[6] = { 0, 2, 2, 3, 5, 0 };

// Non-linear king attack danger table (rewards coordinated sacrifices & mating nets)
static constexpr int safety_table[32] = {
      0,   2,   5,  10,  18,  28,  42,  58,  76,  98, 122, 148, 178, 210, 245, 280,
    318, 355, 392, 430, 468, 505, 540, 572, 602, 630, 655, 678, 700, 720, 738, 755
};

static inline int chebyshev_dist(int sq1, int sq2) {
    return std::max(std::abs((sq1 >> 3) - (sq2 >> 3)), std::abs((sq1 & 7) - (sq2 & 7)));
}

// Fast lightweight King-Attack & Brilliancy bias for NNUE mode when Aggression > 100.
// Gently rewards coordinated attacks on the enemy king zone without ever causing blunders.
static inline int nnue_aggression_bonus(const Board& b) {
    int agg_excess = options.aggression - 100;
    if (agg_excess <= 0) return 0;

    int w_ksq = lsb(b.bitboards[WK]);
    int b_ksq = lsb(b.bitboards[BK]);
    U64 occ   = b.occupancies[BOTH];

    auto side_pressure = [&](int side, int enemy_ksq) -> int {
        int off = (side == WHITE) ? 0 : 6;
        U64 kz = king_zone_masks[enemy_ksq];
        int atk_cnt = 0, units = 0;

        U64 n = b.bitboards[off + 1];
        while (n) { U64 h = knight_attacks[pop_lsb(n)] & kz; if (h) { atk_cnt++; units += popcount(h) * 2; } }

        U64 bi = b.bitboards[off + 2];
        while (bi) { U64 h = get_bishop_attacks(pop_lsb(bi), occ) & kz; if (h) { atk_cnt++; units += popcount(h) * 2; } }

        U64 r = b.bitboards[off + 3];
        while (r) { U64 h = get_rook_attacks(pop_lsb(r), occ) & kz; if (h) { atk_cnt++; units += popcount(h) * 3; } }

        U64 q = b.bitboards[off + 4];
        while (q) { U64 h = get_queen_attacks(pop_lsb(q), occ) & kz; if (h) { atk_cnt++; units += popcount(h) * 5; } }

        if (atk_cnt < 2) return 0;
        return std::min(units * 3, 60);
    };

    int wp = side_pressure(WHITE, b_ksq);
    int bp = side_pressure(BLACK, w_ksq);
    int diff = (b.side == WHITE) ? (wp - bp) : (bp - wp);
    int bonus = (diff * agg_excess) / 100;
    return std::clamp(bonus, -55, 55);
}

int evaluate(const Board& b, const NNUE::Accumulator* acc) {
    if (options.use_nnue && NNUE::loaded) {
        int v = acc ? NNUE::evaluate_acc(*acc, b.side) : NNUE::evaluate(b);

        // Stockfish-style material + 50-move rule scaling (src/evaluate.cpp)
        int pawns = popcount(b.bitboards[WP] | b.bitboards[BP]);
        int mat   = 521 * pawns + b.non_pawn_material_total();
        v += (int)((int64_t)mat * v / 90649);
        v -= (v * b.halfmove) / 189;

        // Reaper signature dynamic aggression & king-attack brilliancy
        if (options.aggression > 100) {
            v += nnue_aggression_bonus(b);
        }

        return std::clamp(v, -MATE_BOUND + 500, MATE_BOUND - 500);
    }

    int mg[2] = {0, 0}, eg[2] = {0, 0}, phase = 0;
    int king_sq[2] = { lsb(b.bitboards[WK]), lsb(b.bitboards[BK]) };
    U64 enemy_kzone[2] = { king_zone_masks[king_sq[BLACK]], king_zone_masks[king_sq[WHITE]] };
    int attack_units[2] = {0, 0}, attackers_cnt[2] = {0, 0};

    U64 all_pawns = b.bitboards[WP] | b.bitboards[BP];
    U64 occ = b.occupancies[BOTH];

    // Precompute pawn-controlled squares for accurate safe mobility & outpost checks
    U64 pawn_atks[2];
    pawn_atks[WHITE] = ((b.bitboards[WP] << 7) & NOT_H_FILE) | ((b.bitboards[WP] << 9) & NOT_A_FILE);
    pawn_atks[BLACK] = ((b.bitboards[BP] >> 7) & NOT_A_FILE) | ((b.bitboards[BP] >> 9) & NOT_H_FILE);

    for (int side = WHITE; side <= BLACK; side++) {
        int opp = side ^ 1, offset = (side == WHITE) ? 0 : 6;
        U64 our_pawns = b.bitboards[offset];
        U64 opp_pawns = b.bitboards[(opp == WHITE) ? WP : BP];
        U64 safe_mob  = ~(b.occupancies[side] | pawn_atks[opp]);

        for (int pt = 0; pt < 6; pt++) {
            U64 bb = b.bitboards[offset + pt];
            while (bb) {
                int sq = pop_lsb(bb);
                int idx = (side == WHITE) ? (sq ^ 56) : sq;
                mg[side] += mg_value[pt] + mg_pst[pt][idx];
                eg[side] += eg_value[pt] + eg_pst[pt][idx];
                phase += game_phase_inc[pt];

                if (pt == 0) {
                    int rel_rank = (side == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
                    // Passed pawn (with free-path & endgame king proximity scaling)
                    if (!(passed_pawn_masks[side][sq] & opp_pawns)) {
                        int bonus = passed_pawn_bonus[rel_rank];
                        int ahead_sq = (side == WHITE) ? (sq + 8) : (sq - 8);
                        if (ahead_sq >= 0 && ahead_sq < 64 && !(occ & bit(ahead_sq))) bonus += rel_rank * 4;
                        mg[side] += bonus / 2;
                        eg[side] += bonus + (chebyshev_dist(king_sq[opp], sq) - chebyshev_dist(king_sq[side], sq)) * rel_rank * 2;
                    }
                    // Connected / defended pawn bonus vs isolated & doubled penalties
                    if (pawn_atks[side] & bit(sq)) { mg[side] += 8; eg[side] += 6; }
                    if (!(adjacent_file_masks[sq] & our_pawns)) { mg[side] -= 13; eg[side] -= 16; }
                    if (popcount(file_masks[sq] & our_pawns) > 1) { mg[side] -= 10; eg[side] -= 18; }
                } else if (pt >= 1 && pt <= 4) {
                    U64 atks = (pt == 1) ? knight_attacks[sq]
                             : (pt == 2) ? get_bishop_attacks(sq, occ)
                             : (pt == 3) ? get_rook_attacks(sq, occ)
                                         : get_queen_attacks(sq, occ);
                    int mob = popcount(atks & safe_mob);

                    if (pt == 1) {
                        mg[side] += (mob - 4) * 5; eg[side] += (mob - 4) * 4;
                        // Knight outpost supported by pawn with no enemy pawn able to kick it
                        int r = (side == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
                        if (r >= 3 && r <= 5 && (pawn_atks[side] & bit(sq)) && !(outpost_masks[side][sq] & opp_pawns)) {
                            mg[side] += 26; eg[side] += 16;
                        }
                    } else if (pt == 2) {
                        mg[side] += (mob - 6) * 5; eg[side] += (mob - 6) * 4;
                    } else if (pt == 3) {
                        mg[side] += (mob - 7) * 3; eg[side] += (mob - 7) * 4;
                        if (!(file_masks[sq] & our_pawns)) {
                            bool open = !(file_masks[sq] & all_pawns);
                            mg[side] += open ? 26 : 13; eg[side] += open ? 12 : 6;
                        }
                        int r = sq >> 3;
                        if ((side == WHITE && r == 6) || (side == BLACK && r == 1)) { mg[side] += 24; eg[side] += 36; }
                    } else {
                        mg[side] += (mob - 14) * 2; eg[side] += (mob - 14) * 3;
                    }

                    // Accumulate king-zone attack pressure
                    U64 kz_hits = atks & enemy_kzone[side];
                    if (kz_hits) {
                        attackers_cnt[side]++;
                        attack_units[side] += popcount(kz_hits) * king_attack_weight[pt];
                    }
                }
            }
        }

        // Bishop pair bonus
        if (popcount(b.bitboards[offset + 2]) >= 2) { mg[side] += 34; eg[side] += 50; }

        // Phase 1 Solid Defense: Pawn shield + penalty for open files near our king
        int kf = king_sq[side] & 7, kr = king_sq[side] >> 3;
        if ((side == WHITE && kr <= 1 && (kf <= 2 || kf >= 5)) ||
            (side == BLACK && kr >= 6 && (kf <= 2 || kf >= 5))) {
            int srank = (side == WHITE) ? (kr + 1) : (kr - 1);
            int shield = 0;
            for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); f++) {
                if (our_pawns & bit(srank * 8 + f)) shield++;
                else if (!(file_masks[f] & our_pawns)) attack_units[opp] += 2; // Open file toward king
            }
            mg[side] += shield * 18;
        }
    }

    // 3-Phase Dynamic Aggression Curve:
    // Opening (moves 1..10): Solid safety | Midgame (11..28): Rising storm | Late (29+): Peak brilliancy
    int ramp = std::clamp((b.fullmove - 8) * 5, 0, 100);
    int agg_mult = 95 + ((options.aggression - 95) * ramp) / 100;

    for (int side = WHITE; side <= BLACK; side++) {
        if (attackers_cnt[side] >= 2) {
            int atk_bonus = (safety_table[std::min(31, attack_units[side])] * agg_mult) / 100;
            mg[side] += atk_bonus;
            eg[side] += atk_bonus / 3;
        }
    }

    int mg_score = mg[b.side] - mg[b.side ^ 1];
    int eg_score = eg[b.side] - eg[b.side ^ 1];
    int mg_phase = std::min(phase, 24), eg_phase = 24 - mg_phase;

    // Endgame Mop-Up: drive losing king to corner & bring winning king close for crisp mates
    if (eg_phase >= 18 && std::abs(eg_score) > 250) {
        int win = (eg_score > 0) ? b.side : (b.side ^ 1);
        int lose_k = king_sq[win ^ 1], win_k = king_sq[win];
        int center_dist = std::abs((lose_k >> 3) - 3) + std::abs((lose_k & 7) - 3);
        int mop_up = center_dist * 10 + (14 - chebyshev_dist(win_k, lose_k)) * 6;
        eg_score += (win == b.side) ? mop_up : -mop_up;
    }

    return (mg_score * mg_phase + eg_score * eg_phase) / 24 + 12;
}
