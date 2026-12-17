#include "search.h"
#include "movegen.h"
#include "eval.h"
#include "nnue.h"
#include "tt.h"
#include "book.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

std::atomic<bool> stop_search{false};

namespace {

constexpr int CORR_SIZE = 16384;
constexpr int CORR_MASK = CORR_SIZE - 1;
constexpr int PAWN_HIST_SIZE = 512;
constexpr int PAWN_HIST_MASK = PAWN_HIST_SIZE - 1;

int lmr_table[64][64];
U64 base_history[2048];
int base_history_len = 0;

constexpr int mvv_lva[6][6] = {
    {105, 205, 305, 405, 505, 605}, {104, 204, 304, 404, 504, 604},
    {103, 203, 303, 403, 503, 603}, {102, 202, 302, 402, 502, 602},
    {101, 201, 301, 401, 501, 601}, {100, 200, 300, 400, 500, 600}
};

struct alignas(64) SearchWorker {
    int thread_id = 0, seldepth = 0;
    U64 nodes = 0, max_nodes = 0;
    std::chrono::steady_clock::time_point start_time;
    int64_t hard_limit_ms = -1;
    bool use_time = false;
    int optimism[2] = {0, 0};
    int root_contempt = 20;

    U64 rep_table[2048];
    int rep_index = 0;

    // Move ordering & multi-dimensional history tables
    Move    killers[2][MAX_PLY];
    Move    countermoves[12][64];
    int16_t quiet_hist[2][2][2][64][64];  // [side][from_threat][to_threat][from][to]
    int16_t pawn_hist[PAWN_HIST_SIZE][12][64];
    int16_t cap_hist[12][64][6][2];       // [attacker][to][victim_type][to_threat]
    int16_t cont_hist[12][64][12][64];    // 1-ply & 2-ply continuation history
    int16_t cont_corr[12][64][12][64];    // 2-ply & 4-ply continuation correction history

    Move move_stack[MAX_PLY + 8];
    int  static_evals[MAX_PLY + 4];
    int  reductions[MAX_PLY + 4];
    Move excluded_moves[MAX_PLY + 4];

    int16_t pawn_corr[2][CORR_SIZE];
    int16_t np_corr[2][2][CORR_SIZE];

    NNUE::Accumulator acc_stack[MAX_PLY + 6];
    NNUE::FinnyCache  finny_cache;

    Move pv_table[MAX_PLY][MAX_PLY];
    int  pv_length[MAX_PLY];

    std::vector<Move> excluded_root_moves;

    void init_from_base(const Board& root_board) {
        nodes = 0; seldepth = 0;
        optimism[0] = optimism[1] = 0;
        root_contempt = options.contempt;
        rep_index = base_history_len;
        if (rep_index > 0) std::memcpy(rep_table, base_history, sizeof(U64) * rep_index);
        std::memset(killers, 0, sizeof(killers));
        std::memset(countermoves, 0, sizeof(countermoves));
        std::memset(quiet_hist, 0, sizeof(quiet_hist));
        std::memset(pawn_hist, 0, sizeof(pawn_hist));
        std::memset(cap_hist, 0, sizeof(cap_hist));
        std::memset(cont_hist, 0, sizeof(cont_hist));
        std::memset(cont_corr, 0, sizeof(cont_corr));
        std::memset(move_stack, 0, sizeof(move_stack));
        std::memset(static_evals, 0, sizeof(static_evals));
        std::memset(reductions, 0, sizeof(reductions));
        std::memset(excluded_moves, 0, sizeof(excluded_moves));
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
        std::memset(np_corr, 0, sizeof(np_corr));
        std::memset(pv_length, 0, sizeof(pv_length));

        if (options.use_nnue && NNUE::loaded) {
            finny_cache.reset();
            NNUE::refresh(acc_stack[0], root_board, &finny_cache);
        }
    }

    inline void check_limits() {
        if (thread_id != 0) return;
        if (max_nodes > 0 && nodes >= max_nodes) {
            stop_search.store(true, std::memory_order_relaxed);
            return;
        }
        if (use_time && (nodes & 2047) == 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_time).count();
            if (elapsed >= hard_limit_ms) stop_search.store(true, std::memory_order_relaxed);
        }
    }

    bool is_repetition(U64 key, int halfmove) const {
        // rep_table[rep_index - 1] is the current node; same-side ancestors are at -3, -5, ...
        int limit = std::max(0, rep_index - 1 - halfmove);
        for (int i = rep_index - 3; i >= limit; i -= 2)
            if (rep_table[i] == key) return true;
        return false;
    }

    static inline bool is_insufficient(const Board& b) {
        if (b.bitboards[WP] | b.bitboards[BP] | b.bitboards[WR] | b.bitboards[BR] | b.bitboards[WQ] | b.bitboards[BQ])
            return false;
        int minor = popcount(b.bitboards[WN] | b.bitboards[BN] | b.bitboards[WB] | b.bitboards[BB]);
        return minor <= 1;
    }

    static inline void update_stat16(int16_t& entry, int bonus, int max_val = 16000) {
        int b = std::clamp(bonus, -max_val, max_val);
        int v = (int)entry + b - ((int)entry * std::abs(b)) / max_val;
        entry = (int16_t)std::clamp(v, -max_val, max_val);
    }

    inline int eval_correction(const Board& b, int ply) const {
        int c  = (int)pawn_corr[b.side][b.pawn_key & CORR_MASK] * 2;
        c     += (int)np_corr[b.side][WHITE][b.non_pawn_key[WHITE] & CORR_MASK];
        c     += (int)np_corr[b.side][BLACK][b.non_pawn_key[BLACK] & CORR_MASK];
        if (ply >= 2 && move_stack[ply - 1] && move_stack[ply - 2]) {
            Move m1 = move_stack[ply - 1], m2 = move_stack[ply - 2];
            c += (int)cont_corr[move_piece(m2)][move_to(m2)][move_piece(m1)][move_to(m1)];
        }
        if (ply >= 4 && move_stack[ply - 1] && move_stack[ply - 4]) {
            Move m1 = move_stack[ply - 1], m4 = move_stack[ply - 4];
            c += (int)cont_corr[move_piece(m4)][move_to(m4)][move_piece(m1)][move_to(m1)] / 2;
        }
        return c / 64;
    }

    inline int adjust_eval_with_corr(const Board& b, int raw_eval, int ply) const {
        return std::clamp(raw_eval + eval_correction(b, ply), -MATE_BOUND + 500, MATE_BOUND - 500);
    }

    inline void update_corr_history(const Board& b, int depth, int diff, int ply) {
        int bonus = std::clamp(diff * depth / 4, -512, 512);
        update_stat16(pawn_corr[b.side][b.pawn_key & CORR_MASK], bonus, 4096);
        update_stat16(np_corr[b.side][WHITE][b.non_pawn_key[WHITE] & CORR_MASK], bonus, 4096);
        update_stat16(np_corr[b.side][BLACK][b.non_pawn_key[BLACK] & CORR_MASK], bonus, 4096);
        if (ply >= 2 && move_stack[ply - 1] && move_stack[ply - 2]) {
            Move m1 = move_stack[ply - 1], m2 = move_stack[ply - 2];
            update_stat16(cont_corr[move_piece(m2)][move_to(m2)][move_piece(m1)][move_to(m1)], bonus, 4096);
        }
        if (ply >= 4 && move_stack[ply - 1] && move_stack[ply - 4]) {
            Move m1 = move_stack[ply - 1], m4 = move_stack[ply - 4];
            update_stat16(cont_corr[move_piece(m4)][move_to(m4)][move_piece(m1)][move_to(m1)], bonus / 2, 4096);
        }
    }

    inline void update_quiet_history(const Board& b, U64 threats, Move m, int ply, int bonus) {
        int clamped = std::clamp(bonus, -500, 500);
        int mf = move_from(m), mto = move_to(m), mp = move_piece(m);
        int f_th = (threats & bit(mf)) ? 1 : 0;
        int t_th = (threats & bit(mto)) ? 1 : 0;

        update_stat16(quiet_hist[b.side][f_th][t_th][mf][mto], clamped, 8192);
        update_stat16(pawn_hist[b.pawn_key & PAWN_HIST_MASK][mp][mto], clamped, 8192);

        if (ply >= 1 && move_stack[ply - 1]) {
            Move pm = move_stack[ply - 1];
            update_stat16(cont_hist[move_piece(pm)][move_to(pm)][mp][mto], clamped, 14000);
        }
        if (ply >= 2 && move_stack[ply - 2]) {
            Move pm2 = move_stack[ply - 2];
            update_stat16(cont_hist[move_piece(pm2)][move_to(pm2)][mp][mto], clamped, 14000);
        }
    }

    inline void update_capture_history(const Board& b, U64 threats, Move m, int bonus) {
        int clamped = std::clamp(bonus, -500, 500);
        int mp = move_piece(m), mto = move_to(m);
        int t_th = (threats & bit(mto)) ? 1 : 0;
        int vic = 0;
        if (!move_is_ep(m)) {
            int vp = b.piece_on(mto);
            if (vp != NO_PIECE) vic = vp % 6;
        }
        update_stat16(cap_hist[mp][mto][vic][t_th], clamped, 12000);
    }

    inline int get_quiet_hist(const Board& b, U64 threats, Move m, int ply) const {
        int mf = move_from(m), mto = move_to(m), mp = move_piece(m);
        int f_th = (threats & bit(mf)) ? 1 : 0;
        int t_th = (threats & bit(mto)) ? 1 : 0;
        int score = (int)quiet_hist[b.side][f_th][t_th][mf][mto]
                  + (int)pawn_hist[b.pawn_key & PAWN_HIST_MASK][mp][mto];
        if (ply >= 1 && move_stack[ply - 1]) {
            Move pm = move_stack[ply - 1];
            score += (int)cont_hist[move_piece(pm)][move_to(pm)][mp][mto];
        }
        if (ply >= 2 && move_stack[ply - 2]) {
            Move pm2 = move_stack[ply - 2];
            score += (int)cont_hist[move_piece(pm2)][move_to(pm2)][mp][mto];
        }
        return score;
    }

    void score_moves(const Board& b, U64 threats, MoveList& list, Move tt_move, int ply) const {
        Move prev_move = (ply >= 1) ? move_stack[ply - 1] : 0;
        Move cm = prev_move ? countermoves[move_piece(prev_move)][move_to(prev_move)] : 0;
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (m == tt_move) { list.scores[i] = 2000000; continue; }
            if (move_is_cap(m)) {
                int mp = move_piece(m), mto = move_to(m);
                int t_th = (threats & bit(mto)) ? 1 : 0;
                int atk = mp % 6, vic = 0;
                if (!move_is_ep(m)) { int vp = b.piece_on(mto); if (vp != NO_PIECE) vic = vp % 6; }
                int ch = (int)cap_hist[mp][mto][vic][t_th];
                int base = b.see_ge(m, -ch / 64) ? 1000000 : -200000;
                list.scores[i] = base + mvv_lva[atk][vic] * 32 + ch;
            } else if (move_promo(m) != NO_PIECE) { list.scores[i] = 950000 + (move_promo(m) % 6) * 100; }
            else if (m == killers[0][ply])        { list.scores[i] = 900000; }
            else if (m == killers[1][ply])        { list.scores[i] = 850000; }
            else if (m == cm)                     { list.scores[i] = 800000; }
            else {
                int sc = get_quiet_hist(b, threats, m, ply);
                if (options.aggression > 100) {
                    int eksq = lsb(b.bitboards[b.side == WHITE ? BK : WK]);
                    if (bit(move_to(m)) & king_zone_masks[eksq])
                        sc += (options.aggression - 100) * 16;
                }
                list.scores[i] = sc;
            }
        }
    }

    static inline void pick_best(MoveList& list, int start) {
        int best = start;
        for (int i = start + 1; i < list.count; i++)
            if (list.scores[i] > list.scores[best]) best = i;
        if (best != start) {
            std::swap(list.moves[start], list.moves[best]);
            std::swap(list.scores[start], list.scores[best]);
        }
    }

    inline int eval_node(const Board& b, int ply) const {
        const NNUE::Accumulator* acc = (options.use_nnue && NNUE::loaded) ? &acc_stack[ply] : nullptr;
        return evaluate(b, acc, optimism[b.side]);
    }

    int qsearch(const Board& b, int alpha, int beta, int ply) {
        check_limits();
        if (stop_search.load(std::memory_order_relaxed)) return 0;

        nodes++;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return adjust_eval_with_corr(b, eval_node(b, ply), ply);
        if (is_insufficient(b)) return 0;

        bool is_pv = (beta - alpha > 1);
        bool in_check = b.in_check();
        int tt_depth_req = in_check ? 0 : -1;
        int orig_alpha = alpha;

        TTEntry tte{};
        bool tt_hit = false;
        Move tt_move = 0;
        if (tt.probe(b.hash_key, tte)) {
            tt_hit = true;
            tt_move = tte.best_move;
            if (!is_pv && tte.depth >= tt_depth_req) {
                int tt_score = TranspositionTable::score_from_tt(tte.score, ply);
                uint8_t tf = TranspositionTable::entry_flag(tte);
                if (tf == TT_EXACT) return tt_score;
                if (tf == TT_BETA  && tt_score >= beta)  return tt_score;
                if (tf == TT_ALPHA && tt_score <= alpha) return tt_score;
            }
        }

        int raw_eval = -INF;
        int best_score = -INF;
        if (!in_check) {
            if (tt_hit && std::abs(tte.static_eval) < MATE_BOUND) raw_eval = tte.static_eval;
            else raw_eval = eval_node(b, ply);
            int stand_pat = adjust_eval_with_corr(b, raw_eval, ply);
            best_score = stand_pat;
            if (stand_pat >= beta) return stand_pat;
            if (stand_pat > alpha) alpha = stand_pat;
            if (stand_pat + 1050 < alpha) return alpha;
        }

        U64 threats = b.compute_threats(b.side ^ 1);
        MoveList list;
        generate_moves(b, list, !in_check);
        score_moves(b, threats, list, tt_move, ply);

        bool use_nn = (options.use_nnue && NNUE::loaded);
        int legal = 0;
        Move best_move = 0;

        for (int i = 0; i < list.count; i++) {
            pick_best(list, i);
            Move m = list.moves[i];
            if (!in_check && move_is_cap(m) && move_promo(m) == NO_PIECE && !b.see_ge(m, 0)) continue;

            Board next = b;
            if (!next.make_move(m)) continue;
            legal++;

            if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, next, m, &finny_cache);
            int score = -qsearch(next, -beta, -alpha, ply + 1);
            if (stop_search.load(std::memory_order_relaxed)) return 0;
            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (score >= beta) break;
                }
            }
        }

        if (in_check && legal == 0) return -MATE_SCORE + ply;

        uint8_t flag = (best_score >= beta) ? TT_BETA : (best_score > orig_alpha ? TT_EXACT : TT_ALPHA);
        tt.store(b.hash_key, best_move, best_score, raw_eval, tt_depth_req, flag, is_pv, ply);
        return best_score;
    }

    int negamax(const Board& b, int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node) {
        check_limits();
        if (stop_search.load(std::memory_order_relaxed)) return 0;

        pv_length[ply] = ply;
        bool is_root = (ply == 0), is_pv = (beta - alpha > 1);
        Move excluded = excluded_moves[ply];
        if (ply > seldepth) seldepth = ply;

        if (!is_root) {
            if (is_insufficient(b)) return 0;
            if (b.halfmove >= 100 || is_repetition(b.hash_key, b.halfmove))
                return (ply & 1) ? root_contempt : -root_contempt;
            if (ply >= MAX_PLY - 1) return adjust_eval_with_corr(b, eval_node(b, ply), ply);
            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta  = std::min(beta,  MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        bool in_check = b.in_check();
        if (in_check) depth++;
        if (depth <= 0) return qsearch(b, alpha, beta, ply);

        nodes++;

        TTEntry tte{};
        bool tt_hit = false, tt_pv = is_pv;
        Move tt_move = 0;
        int  tt_score = -INF;
        uint8_t tt_flag = TT_NONE;
        if (!excluded && (excluded_root_moves.empty() || !is_root)) {
            if (tt.probe(b.hash_key, tte)) {
                tt_hit   = true;
                tt_move  = tte.best_move;
                tt_flag  = TranspositionTable::entry_flag(tte);
                tt_pv    = is_pv || TranspositionTable::entry_pv(tte);
                tt_score = TranspositionTable::score_from_tt(tte.score, ply);
                if (!is_pv && tte.depth >= depth) {
                    if (tt_flag == TT_EXACT) return tt_score;
                    if (tt_flag == TT_ALPHA && tt_score <= alpha) return alpha;
                    if (tt_flag == TT_BETA  && tt_score >= beta)  return beta;
                }
            }
        }

        // Internal Iterative Reductions (IIR)
        if (depth >= 4 && tt_move == 0 && !in_check && !excluded) depth--;

        int raw_eval = -INF;
        if (!in_check) {
            if (tt_hit && std::abs(tte.static_eval) < MATE_BOUND) raw_eval = tte.static_eval;
            else raw_eval = eval_node(b, ply);
        }
        int static_eval = in_check ? -INF : adjust_eval_with_corr(b, raw_eval, ply);
        static_evals[ply] = static_eval;
        reductions[ply]   = 0;

        // Hindsight reduction recovery
        if (!is_root && !in_check && ply >= 1 && reductions[ply - 1] >= 3 &&
            static_evals[ply - 1] > -MATE_BOUND && static_eval + static_evals[ply - 1] < -20) {
            depth++;
        }

        bool improving = !in_check && ply >= 2 && static_evals[ply - 2] > -MATE_BOUND && static_eval > static_evals[ply - 2];
        U64 threats = b.compute_threats(b.side ^ 1);
        bool own_threatened = (threats & (b.occupancies[b.side] ^ b.bitboards[b.side == WHITE ? WK : BK])) != 0;

        // Blunder-Safe Reverse Futility Pruning
        if (!is_pv && !in_check && !excluded && depth <= 7 && std::abs(beta) < MATE_BOUND) {
            int margin = (improving ? 72 : 92) * depth + (own_threatened ? 45 : 0);
            if (static_eval - margin >= beta) return static_eval;
        }

        // Razoring
        if (!is_pv && !in_check && !excluded && depth <= 2 && static_eval + 290 * depth <= alpha) {
            int qscore = qsearch(b, alpha, beta, ply);
            if (qscore <= alpha) return qscore;
        }

        bool use_nn = (options.use_nnue && NNUE::loaded);

        // Null Move Pruning (NMP)
        if (allow_null && !is_pv && !in_check && !excluded && depth >= 3 &&
            static_eval >= beta && b.has_non_pawn_material(b.side)) {
            Board null_b = b;
            null_b.make_null_move();
            if (use_nn) acc_stack[ply + 1] = acc_stack[ply];
            move_stack[ply] = 0;
            int R = 3 + depth / 4 + std::min(3, (static_eval - beta) / 190);
            bool pushed_n = (rep_index < 2046); if (pushed_n) rep_table[rep_index++] = null_b.hash_key;
            int score = -negamax(null_b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cut_node);
            if (pushed_n) rep_index--;
            if (stop_search.load(std::memory_order_relaxed)) return 0;
            if (score >= beta && score < MATE_BOUND) return beta;
        }

        // ProbCut
        if (!is_pv && !in_check && !excluded && depth >= 5 && std::abs(beta) < MATE_BOUND - 300 &&
            !(tt_hit && tte.depth >= depth - 3 && tt_score < beta + 185)) {
            int pc_beta  = std::min(beta + 185 - (improving ? 35 : 0), MATE_BOUND - 100);
            int pc_depth = depth - 4;
            int see_req  = std::max(0, pc_beta - static_eval);

            MoveList caps;
            generate_moves(b, caps, true);
            score_moves(b, threats, caps, tt_move, ply);

            for (int i = 0; i < caps.count; i++) {
                pick_best(caps, i);
                Move cm = caps.moves[i];
                if (!b.see_ge(cm, see_req)) continue;

                Board next = b;
                if (!next.make_move(cm)) continue;

                if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, next, cm, &finny_cache);
                move_stack[ply] = cm;
                bool pushed_p = (rep_index < 2046); if (pushed_p) rep_table[rep_index++] = next.hash_key;

                int score = -qsearch(next, -pc_beta, -pc_beta + 1, ply + 1);
                if (score >= pc_beta && !stop_search.load(std::memory_order_relaxed))
                    score = -negamax(next, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, true, !cut_node);

                if (pushed_p) rep_index--;
                if (stop_search.load(std::memory_order_relaxed)) return 0;

                if (score >= pc_beta) {
                    tt.store(b.hash_key, cm, score, raw_eval, pc_depth + 1, TT_BETA, tt_pv, ply);
                    return score;
                }
            }
        }

        MoveList list;
        generate_moves(b, list, false);
        score_moves(b, threats, list, tt_move, ply);

        int orig_alpha = alpha, legal_moves = 0, best_score = -INF;
        Move best_move = 0, quiets_tried[64], caps_tried[32];
        int quiets_cnt = 0, caps_cnt = 0;

        int enemy_king_sq = lsb(b.bitboards[b.side == WHITE ? BK : WK]);
        U64 enemy_kzone = king_zone_masks[enemy_king_sq];

        for (int i = 0; i < list.count; i++) {
            pick_best(list, i);
            Move m = list.moves[i];

            if (m == excluded) continue;
            if (is_root && !excluded_root_moves.empty()) {
                if (std::find(excluded_root_moves.begin(), excluded_root_moves.end(), m) != excluded_root_moves.end())
                    continue;
            }

            Board next = b;
            if (!next.make_move(m)) continue;
            legal_moves++;

            bool is_quiet = !move_is_cap(m) && (move_promo(m) == NO_PIECE);
            bool gives_check = next.in_check();
            bool attacks_kzone = (bit(move_to(m)) & enemy_kzone) != 0;
            bool escapes_threat = (bit(move_from(m)) & threats) != 0;
            int  qhist = is_quiet ? get_quiet_hist(b, threats, m, ply) : 0;

            // Blunder-Safe Move Pruning (protects checks, promotions, threat-escapes & king-zone sacrifices)
            if (!is_root && !is_pv && !in_check && !gives_check && legal_moves > 1 && best_score > -MATE_BOUND) {
                if (is_quiet && !attacks_kzone && !escapes_threat) {
                    if (depth <= 5 && static_eval + 120 * depth + qhist / 128 <= alpha) continue;
                    if (depth <= 5 && legal_moves > (improving ? 6 : 4) + depth * depth) continue;
                }
                if (depth <= 5 && !attacks_kzone && !b.see_ge(m, is_quiet ? (-65 * depth) : (-95 * depth)))
                    continue;
            }

            // Double Singular Extensions + Multi-Cut + 7th-rank passed pawn
            int ext = 0;
            if (!is_root && depth >= 6 && m == tt_move && !excluded && tt_hit &&
                tte.depth >= depth - 3 && (tt_flag == TT_BETA || tt_flag == TT_EXACT) &&
                std::abs(tt_score) < MATE_BOUND - 100) {
                int s_margin = depth + (tt_pv && !is_pv ? depth : 0);
                int singular_beta  = std::max(-MATE_BOUND + 100, tt_score - s_margin);
                int singular_depth = (depth - 1) / 2;
                excluded_moves[ply] = m;
                int s_score = negamax(b, singular_depth, singular_beta - 1, singular_beta, ply, false, cut_node);
                excluded_moves[ply] = 0;
                if (stop_search.load(std::memory_order_relaxed)) return 0;

                if (s_score < singular_beta) {
                    ext = 1;
                    if (!is_pv && s_score < singular_beta - 40 && ply < 48) ext = 2;
                } else if (singular_beta >= beta) {
                    return singular_beta;
                } else if (tt_score >= beta) {
                    ext = -2;
                }
            }

            int mp = move_piece(m), mto = move_to(m);
            if (ext == 0 && ((mp == WP && (mto >> 3) == 6) || (mp == BP && (mto >> 3) == 1)))
                ext = 1;

            if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, next, m, &finny_cache);
            move_stack[ply] = m;
            bool pushed_m = (rep_index < 2046); if (pushed_m) rep_table[rep_index++] = next.hash_key;

            int new_depth = std::max(0, depth - 1 + ext);
            int score;
            if (legal_moves == 1) {
                score = -negamax(next, new_depth, -beta, -alpha, ply + 1, true, false);
            } else {
                int reduction = 0;
                if (depth >= 3 && legal_moves >= 3 && is_quiet && !in_check && !gives_check) {
                    reduction = lmr_table[std::min(depth, 63)][std::min(legal_moves, 63)];
                    if (tt_pv) reduction--;
                    if (cut_node) reduction++;
                    if (attacks_kzone || escapes_threat) reduction--;
                    if (!improving) reduction++;
                    if (m == killers[0][ply] || m == killers[1][ply]) reduction--;
                    reduction -= qhist / 6500;
                    reduction = std::clamp(reduction, 0, std::max(0, new_depth - 1));
                }

                reductions[ply] = reduction;
                score = -negamax(next, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true);
                reductions[ply] = 0;

                if (score > alpha && reduction > 0)
                    score = -negamax(next, new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                if (score > alpha && score < beta)
                    score = -negamax(next, new_depth, -beta, -alpha, ply + 1, true, false);
            }

            if (pushed_m) rep_index--;
            if (stop_search.load(std::memory_order_relaxed)) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    pv_table[ply][ply] = m;
                    for (int next_p = ply + 1; next_p < pv_length[ply + 1]; next_p++)
                        pv_table[ply][next_p] = pv_table[ply + 1][next_p];
                    pv_length[ply] = pv_length[ply + 1];

                    if (alpha >= beta) {
                        int bonus = std::min(500, depth * depth + depth);
                        if (is_quiet) {
                            if (killers[0][ply] != m) { killers[1][ply] = killers[0][ply]; killers[0][ply] = m; }
                            if (ply >= 1 && move_stack[ply - 1]) {
                                Move pm = move_stack[ply - 1];
                                countermoves[move_piece(pm)][move_to(pm)] = m;
                            }
                            update_quiet_history(b, threats, m, ply, bonus);
                            for (int q = 0; q < quiets_cnt; q++) update_quiet_history(b, threats, quiets_tried[q], ply, -bonus);
                        } else if (move_is_cap(m)) {
                            update_capture_history(b, threats, m, bonus);
                        }
                        for (int ci = 0; ci < caps_cnt; ci++) update_capture_history(b, threats, caps_tried[ci], -bonus);
                        break;
                    }
                }
            }
            if (is_quiet && quiets_cnt < 64) quiets_tried[quiets_cnt++] = m;
            else if (move_is_cap(m) && caps_cnt < 32) caps_tried[caps_cnt++] = m;
        }

        if (legal_moves == 0) {
            if (excluded) return alpha;
            return in_check ? (-MATE_SCORE + ply) : 0;
        }

        if (!excluded && (excluded_root_moves.empty() || !is_root)) {
            uint8_t flag = (best_score <= orig_alpha) ? TT_ALPHA : (best_score >= beta ? TT_BETA : TT_EXACT);
            tt.store(b.hash_key, best_move, best_score, raw_eval, depth, flag, tt_pv, ply);

            bool best_quiet = (best_move == 0) || (!move_is_cap(best_move) && move_promo(best_move) == NO_PIECE);
            if (!in_check && best_quiet && std::abs(best_score) < MATE_BOUND - 100 && raw_eval > -MATE_BOUND) {
                if ((flag == TT_EXACT) ||
                    (flag == TT_BETA  && best_score > static_eval) ||
                    (flag == TT_ALPHA && best_score < static_eval)) {
                    update_corr_history(b, depth, best_score - raw_eval, ply);
                }
            }
        }
        return best_score;
    }

    std::string pv_string() const {
        std::string out;
        for (int i = 0; i < pv_length[0]; i++) {
            if (i > 0) out += ' ';
            out += move_to_uci(pv_table[0][i]);
        }
        return out;
    }
};

} // namespace

void init_search_tables() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            lmr_table[d][m] = (int)(0.72 + std::log(d) * std::log(m) / 2.25);
}

void clear_search_state() { tt.clear(); }

void set_game_history(const U64* hashes, int count) {
    base_history_len = std::min(count, 2000);
    if (base_history_len > 0) std::memcpy(base_history, hashes, sizeof(U64) * base_history_len);
}

void start_search(Board root_board, int max_depth, int64_t soft_ms, int64_t hard_ms,
                  bool use_time, U64 node_limit) {
    stop_search.store(false);
    tt.new_search();

    if (options.multi_pv == 1 && node_limit == 0) {
        Move book_move = probe_book(root_board);
        if (book_move != 0) {
            std::cout << "info string Reaper 2.0 GM Book\n"
                      << "bestmove " << move_to_uci(book_move) << std::endl;
            return;
        }
    }

    MoveList root_list;
    generate_moves(root_board, root_list, false);
    Move global_best = 0;
    int total_legal = 0;
    for (int i = 0; i < root_list.count; i++) {
        Board tmp = root_board;
        if (tmp.make_move(root_list.moves[i])) {
            if (!global_best) global_best = root_list.moves[i];
            total_legal++;
        }
    }
    if (total_legal == 0) { std::cout << "bestmove 0000" << std::endl; return; }

    int multipv = std::clamp(options.multi_pv, 1, total_legal);
    int num_threads = std::clamp(options.threads, 1, 64);

    std::vector<std::unique_ptr<SearchWorker>> workers;
    workers.reserve(num_threads);
    auto t0 = std::chrono::steady_clock::now();

    for (int i = 0; i < num_threads; i++) {
        auto w = std::make_unique<SearchWorker>();
        w->thread_id = i;
        w->start_time = t0;
        w->hard_limit_ms = hard_ms;
        w->use_time = use_time;
        w->max_nodes = (i == 0) ? node_limit : 0;
        w->init_from_base(root_board);
        workers.push_back(std::move(w));
    }

    std::vector<std::thread> helpers;
    for (int t = 1; t < num_threads; t++) {
        helpers.emplace_back([&, t]() {
            for (int d = 1 + (t % 3); d <= max_depth && !stop_search.load(std::memory_order_relaxed); d++)
                workers[t]->negamax(root_board, d, -INF, INF, 0, true, false);
        });
    }

    int prev_score = 0, avg_score = 0, last_swing = 0;
    Move prev_best = 0;
    int stability  = 0;

    for (int depth = 1; depth <= max_depth; depth++) {
        workers[0]->excluded_root_moves.clear();
        workers[0]->seldepth = 0;

        if (depth >= 4 && std::abs(avg_score) < MATE_BOUND) {
            int opt = (110 * avg_score) / (std::abs(avg_score) + 220);
            workers[0]->optimism[root_board.side]     = opt;
            workers[0]->optimism[root_board.side ^ 1] = -opt;
            // Fight for wins when equal/ahead; allow saving perpetual draws when behind
            workers[0]->root_contempt = (avg_score < -90) ? 0 : options.contempt;
        }

        for (int pv_idx = 1; pv_idx <= multipv; pv_idx++) {
            int alpha = -INF, beta = INF, delta = 28;
            if (multipv == 1 && depth >= 5 && std::abs(prev_score) < MATE_BOUND) {
                alpha = prev_score - delta;
                beta  = prev_score + delta;
            }

            int score = 0;
            while (true) {
                score = workers[0]->negamax(root_board, depth, alpha, beta, 0, true, false);
                if (stop_search.load(std::memory_order_relaxed)) break;
                if (score <= alpha)      { alpha = std::max(-INF, alpha - delta); delta = delta * 3 / 2 + 15; }
                else if (score >= beta)  { beta  = std::min(INF,  beta  + delta); delta = delta * 3 / 2 + 15; }
                else break;
            }

            if (stop_search.load(std::memory_order_relaxed) && depth > 1) break;

            Move pv_best = (workers[0]->pv_length[0] > 0) ? workers[0]->pv_table[0][0] : global_best;
            if (pv_idx == 1 && pv_best != 0) {
                if (pv_best == prev_best) stability++;
                else { stability = 0; prev_best = pv_best; }
                global_best = pv_best;
                last_swing = (depth >= 2) ? (score - prev_score) : 0;
                avg_score = (depth == 1) ? score : (avg_score + score) / 2;
                prev_score = score;
            }
            if (multipv > 1 && pv_best != 0) workers[0]->excluded_root_moves.push_back(pv_best);

            U64 total_nodes = 0;
            for (const auto& w : workers) total_nodes += w->nodes;
            int64_t elapsed = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());

            std::cout << "info depth " << depth << " seldepth " << workers[0]->seldepth
                      << " multipv " << pv_idx;
            if (std::abs(score) > MATE_BOUND) {
                int mate_in = (score > 0) ? ((MATE_SCORE - score + 1) / 2) : -((MATE_SCORE + score + 1) / 2);
                std::cout << " score mate " << mate_in;
            } else {
                std::cout << " score cp " << score;
            }
            std::cout << " nodes " << total_nodes << " nps " << (total_nodes * 1000ULL / (U64)elapsed)
                      << " hashfull " << tt.hashfull() << " time " << elapsed
                      << " pv " << workers[0]->pv_string() << std::endl;
        }

        if (stop_search.load(std::memory_order_relaxed)) break;
        if (use_time) {
            int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            int64_t dyn_soft = soft_ms;
            if (depth >= 6) {
                if (last_swing <= -35 || last_swing >= 55) {
                    dyn_soft = std::min(hard_ms, (soft_ms * 145) / 100);
                } else if (stability >= 5 && std::abs(last_swing) < 15) {
                    dyn_soft = (soft_ms * 72) / 100;
                } else if (stability == 0) {
                    dyn_soft = std::min(hard_ms, (soft_ms * 130) / 100);
                }
            }
            if (elapsed >= dyn_soft) break;
        }
        if ((use_time || node_limit > 0) && total_legal == 1 && depth >= 4) break;
    }

    stop_search.store(true);
    for (auto& th : helpers) if (th.joinable()) th.join();
    std::cout << "bestmove " << move_to_uci(global_best) << std::endl;
}
