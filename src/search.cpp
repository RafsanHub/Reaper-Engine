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

constexpr int CORR_SIZE      = 16384;
constexpr int CORR_MASK      = CORR_SIZE - 1;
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

constexpr int q_piece_val[7] = { 100, 325, 340, 515, 980, 20000, 0 };

struct alignas(64) SearchWorker {
    int thread_id = 0, seldepth = 0, root_depth = 1;
    U64 nodes = 0, max_nodes = 0;
    std::chrono::steady_clock::time_point start_time;
    int64_t hard_limit_ms = -1;
    bool use_time = false;
    int optimism[2] = {0, 0};
    int root_contempt = 0;
    int min_nmp_ply = 0;

    U64 rep_table[2048];
    int rep_index = 0;

    // 2-slot heap-resident per-ply workspaces ([0]=normal, [1]=singular excluded search)
    MoveList move_lists[MAX_PLY + 4][2];
    MoveList probcut_lists[MAX_PLY + 4];
    Move     quiets_buf[MAX_PLY + 4][2][64];
    Move     caps_buf[MAX_PLY + 4][2][32];
    Move     bad_caps_buf[MAX_PLY + 4][2][32];
    int      bad_caps_sc[MAX_PLY + 4][2][32];

    Move    killers[2][MAX_PLY];
    Move    countermoves[12][64];
    int16_t quiet_hist[2][2][2][64][64];
    int16_t pawn_hist[PAWN_HIST_SIZE][12][64];
    int16_t cap_hist[12][64][6][2];
    int16_t cont_hist[12][64][12][64];
    int16_t cont_corr[12][64][12][64];

    Move move_stack[MAX_PLY + 8];
    int  static_evals[MAX_PLY + 4];
    int  reductions[MAX_PLY + 4];
    int  double_exts[MAX_PLY + 4];
    Move excluded_moves[MAX_PLY + 4];

    int16_t pawn_corr[2][CORR_SIZE];
    int16_t np_corr[2][2][CORR_SIZE];
    int16_t minor_corr[2][CORR_SIZE];
    int16_t major_corr[2][CORR_SIZE];
    U64     root_move_nodes[64][64];

    NNUE::Accumulator acc_stack[MAX_PLY + 6];
    const Board*      board_stack[MAX_PLY + 6];
    Move              acc_move[MAX_PLY + 6];
    bool              acc_ready[MAX_PLY + 6];
    bool              acc_null[MAX_PLY + 6];
    NNUE::FinnyCache  finny_cache;

    Move pv_table[MAX_PLY][MAX_PLY];
    int  pv_length[MAX_PLY];

    std::vector<Move> excluded_root_moves;

    void clear_persistent() {
        std::memset(countermoves, 0, sizeof(countermoves));
        std::memset(quiet_hist, 0, sizeof(quiet_hist));
        std::memset(pawn_hist, 0, sizeof(pawn_hist));
        std::memset(cap_hist, 0, sizeof(cap_hist));
        std::memset(cont_hist, 0, sizeof(cont_hist));
        std::memset(cont_corr, 0, sizeof(cont_corr));
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
        std::memset(np_corr, 0, sizeof(np_corr));
        std::memset(minor_corr, 0, sizeof(minor_corr));
        std::memset(major_corr, 0, sizeof(major_corr));
    }

    void age_persistent() {
        int16_t* qh = &quiet_hist[0][0][0][0][0];
        for (size_t i = 0; i < sizeof(quiet_hist) / sizeof(int16_t); i++) qh[i] /= 2;
        int16_t* ph = &pawn_hist[0][0][0];
        for (size_t i = 0; i < sizeof(pawn_hist) / sizeof(int16_t); i++) ph[i] /= 2;
        int16_t* ch = &cap_hist[0][0][0][0];
        for (size_t i = 0; i < sizeof(cap_hist) / sizeof(int16_t); i++) ch[i] /= 2;
        int16_t* coh = &cont_hist[0][0][0][0];
        for (size_t i = 0; i < sizeof(cont_hist) / sizeof(int16_t); i++) coh[i] /= 2;
        int16_t* coc = &cont_corr[0][0][0][0];
        for (size_t i = 0; i < sizeof(cont_corr) / sizeof(int16_t); i++) coc[i] /= 2;
        int16_t* pc = &pawn_corr[0][0];
        for (size_t i = 0; i < sizeof(pawn_corr) / sizeof(int16_t); i++) pc[i] /= 2;
        int16_t* npc = &np_corr[0][0][0];
        for (size_t i = 0; i < sizeof(np_corr) / sizeof(int16_t); i++) npc[i] /= 2;
        int16_t* mic = &minor_corr[0][0];
        for (size_t i = 0; i < sizeof(minor_corr) / sizeof(int16_t); i++) mic[i] /= 2;
        int16_t* mac = &major_corr[0][0];
        for (size_t i = 0; i < sizeof(major_corr) / sizeof(int16_t); i++) mac[i] /= 2;
    }

    void init_from_base(const Board& root_board, bool fresh_game) {
        nodes = 0; seldepth = 0; root_depth = 1; min_nmp_ply = 0;
        optimism[0] = optimism[1] = 0;
        root_contempt = options.contempt;
        rep_index = base_history_len;
        if (rep_index > 0) std::memcpy(rep_table, base_history, sizeof(U64) * rep_index);
        std::memset(killers, 0, sizeof(killers));
        std::memset(move_stack, 0, sizeof(move_stack));
        std::memset(static_evals, 0, sizeof(static_evals));
        std::memset(reductions, 0, sizeof(reductions));
        std::memset(double_exts, 0, sizeof(double_exts));
        std::memset(excluded_moves, 0, sizeof(excluded_moves));
        std::memset(pv_length, 0, sizeof(pv_length));
        std::memset(root_move_nodes, 0, sizeof(root_move_nodes));
        std::memset(acc_ready, 0, sizeof(acc_ready));
        std::memset(acc_null, 0, sizeof(acc_null));
        std::memset(board_stack, 0, sizeof(board_stack));

        if (fresh_game) clear_persistent();
        else            age_persistent();

        board_stack[0] = &root_board;
        if (options.use_nnue && NNUE::loaded) {
            if (finny_cache.epoch != NNUE::net_epoch) finny_cache.reset();
            NNUE::refresh(acc_stack[0], root_board, &finny_cache);
            acc_ready[0] = true;
        }
    }

    inline void check_limits() {
        if ((nodes & 1023) != 0) return;
        if (thread_id != 0) return;
        if (max_nodes > 0 && nodes >= max_nodes) {
            stop_search.store(true, std::memory_order_relaxed);
            return;
        }
        if (use_time) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_time).count();
            if (elapsed >= hard_limit_ms) stop_search.store(true, std::memory_order_relaxed);
        }
    }

    inline bool is_repetition(U64 key, int halfmove) const {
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

    static inline void update_stat16(int16_t& entry, int bonus, int max_val = 16384) {
        int b = std::clamp(bonus, -max_val, max_val);
        int v = (int)entry + b - ((int)entry * std::abs(b)) / max_val;
        entry = (int16_t)std::clamp(v, -max_val, max_val);
    }

    inline int eval_correction(const Board& b, int ply) const {
        int c  = (int)pawn_corr[b.side][b.pawn_key & CORR_MASK] * 2;
        c     += (int)np_corr[b.side][WHITE][b.non_pawn_key[WHITE] & CORR_MASK];
        c     += (int)np_corr[b.side][BLACK][b.non_pawn_key[BLACK] & CORR_MASK];
        c     += (int)minor_corr[b.side][b.minor_key & CORR_MASK];
        c     += (int)major_corr[b.side][b.major_key & CORR_MASK];
        if (ply >= 2 && move_stack[ply - 1] && move_stack[ply - 2]) {
            Move m1 = move_stack[ply - 1], m2 = move_stack[ply - 2];
            c += (int)cont_corr[move_piece(m2)][move_to(m2)][move_piece(m1)][move_to(m1)];
        }
        return std::clamp(c / 64, -140, 140);
    }

    inline int adjust_eval_with_corr(const Board& b, int raw_eval, int ply) const {
        return std::clamp(raw_eval + eval_correction(b, ply), -MATE_BOUND + 500, MATE_BOUND - 500);
    }

    inline void update_corr_history(const Board& b, int depth, int diff, int ply) {
        int bonus = std::clamp(diff * std::min(depth, 12) / 8, -256, 256);
        update_stat16(pawn_corr[b.side][b.pawn_key & CORR_MASK], bonus, 2048);
        update_stat16(np_corr[b.side][WHITE][b.non_pawn_key[WHITE] & CORR_MASK], bonus, 2048);
        update_stat16(np_corr[b.side][BLACK][b.non_pawn_key[BLACK] & CORR_MASK], bonus, 2048);
        update_stat16(minor_corr[b.side][b.minor_key & CORR_MASK], bonus, 2048);
        update_stat16(major_corr[b.side][b.major_key & CORR_MASK], bonus, 2048);
        if (ply >= 2 && move_stack[ply - 1] && move_stack[ply - 2]) {
            Move m1 = move_stack[ply - 1], m2 = move_stack[ply - 2];
            update_stat16(cont_corr[move_piece(m2)][move_to(m2)][move_piece(m1)][move_to(m1)], bonus, 2048);
        }
    }

    inline void update_quiet_history(const Board& b, U64 threats, Move m, int ply, int bonus) {
        int clamped = std::clamp(bonus, -1200, 1200);
        int mf = move_from(m), mto = move_to(m), mp = move_piece(m);
        int f_th = (threats & bit(mf)) ? 1 : 0;
        int t_th = (threats & bit(mto)) ? 1 : 0;

        update_stat16(quiet_hist[b.side][f_th][t_th][mf][mto], clamped, 10000);
        update_stat16(pawn_hist[b.pawn_key & PAWN_HIST_MASK][mp][mto], clamped, 10000);

        if (ply >= 1 && move_stack[ply - 1]) {
            Move pm = move_stack[ply - 1];
            update_stat16(cont_hist[move_piece(pm)][move_to(pm)][mp][mto], clamped, 16000);
        }
        if (ply >= 2 && move_stack[ply - 2]) {
            Move pm2 = move_stack[ply - 2];
            update_stat16(cont_hist[move_piece(pm2)][move_to(pm2)][mp][mto], clamped, 16000);
        }
        if (ply >= 4 && move_stack[ply - 4]) {
            Move pm4 = move_stack[ply - 4];
            update_stat16(cont_hist[move_piece(pm4)][move_to(pm4)][mp][mto], clamped / 2, 16000);
        }
    }

    inline void update_capture_history(const Board& b, U64 threats, Move m, int bonus) {
        int clamped = std::clamp(bonus, -1200, 1200);
        int mp = move_piece(m), mto = move_to(m);
        int t_th = (threats & bit(mto)) ? 1 : 0;
        int vic = 0;
        if (!move_is_ep(m)) {
            int vp = b.piece_on(mto);
            if (vp != NO_PIECE) vic = vp % 6;
        }
        update_stat16(cap_hist[mp][mto][vic][t_th], clamped, 14000);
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
        if (ply >= 4 && move_stack[ply - 4]) {
            Move pm4 = move_stack[ply - 4];
            score += (int)cont_hist[move_piece(pm4)][move_to(pm4)][mp][mto] / 2;
        }
        return score;
    }

    inline int get_cap_hist(const Board& b, U64 threats, Move m) const {
        int mp = move_piece(m), mto = move_to(m);
        int t_th = (threats & bit(mto)) ? 1 : 0;
        int vic = 0;
        if (!move_is_ep(m)) {
            int vp = b.piece_on(mto);
            if (vp != NO_PIECE) vic = vp % 6;
        }
        return (int)cap_hist[mp][mto][vic][t_th];
    }

    void score_qmoves(const Board& b, MoveList& list, Move tt_move) const {
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (m == tt_move) { list.scores[i] = 2000000; continue; }
            if (move_is_cap(m)) {
                int atk = move_piece(m) % 6;
                int vic = 0;
                if (!move_is_ep(m)) {
                    int vp = b.piece_on(move_to(m));
                    if (vp != NO_PIECE) vic = vp % 6;
                }
                list.scores[i] = 1000000 + mvv_lva[atk][vic] * 32;
            } else if (move_promo(m) != NO_PIECE) {
                list.scores[i] = 950000 + (move_promo(m) % 6) * 100;
            } else {
                list.scores[i] = 0;
            }
        }
    }

    void score_captures(const Board& b, U64 threats, MoveList& list) const {
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (move_is_cap(m)) {
                int mp = move_piece(m), mto = move_to(m);
                int t_th = (threats & bit(mto)) ? 1 : 0;
                int atk = mp % 6, vic = 0;
                if (!move_is_ep(m)) {
                    int vp = b.piece_on(mto);
                    if (vp != NO_PIECE) vic = vp % 6;
                }
                int ch = (int)cap_hist[mp][mto][vic][t_th];
                list.scores[i] = mvv_lva[atk][vic] * 32 + ch;
            } else if (move_promo(m) != NO_PIECE) {
                list.scores[i] = 19000 + (move_promo(m) % 6) * 100;
            } else {
                list.scores[i] = 0;
            }
        }
    }

    void score_quiets(const Board& b, U64 threats, MoveList& list, int ply) const {
        int eksq = (options.aggression > 100) ? lsb(b.bitboards[b.side == WHITE ? BK : WK]) : 0;
        U64 ekz  = (options.aggression > 100) ? king_zone_masks[eksq] : 0ULL;

        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (move_promo(m) != NO_PIECE) {
                list.scores[i] = 50000 + (move_promo(m) % 6) * 100;
            } else {
                int sc = get_quiet_hist(b, threats, m, ply);
                if (ekz && (bit(move_to(m)) & ekz))
                    sc += (options.aggression - 100) * 14;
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

    inline void ensure_acc(const Board& b, int ply) {
        if (acc_ready[ply]) return;
        int p = ply;
        while (p > 0 && !acc_ready[p]) p--;
        if (acc_ready[p] && (ply - p) <= 2) {
            for (int k = p; k < ply; k++) {
                if (acc_null[k + 1]) {
                    acc_stack[k + 1] = acc_stack[k];
                } else {
                    const Board* next_b = (k + 1 == ply) ? &b : board_stack[k + 1];
                    NNUE::apply_move(acc_stack[k], acc_stack[k + 1], *board_stack[k], *next_b, acc_move[k + 1], &finny_cache);
                }
                acc_ready[k + 1] = true;
            }
        } else {
            NNUE::refresh(acc_stack[ply], b, &finny_cache);
            acc_ready[ply] = true;
        }
    }

    inline int eval_node(const Board& b, int ply) {
        if (options.use_nnue && NNUE::loaded) {
            ensure_acc(b, ply);
            return evaluate(b, &acc_stack[ply], optimism[b.side]);
        }
        return evaluate(b, nullptr, optimism[b.side]);
    }

    int qsearch(const Board& b, int alpha, int beta, int ply) {
        check_limits();
        if (stop_search.load(std::memory_order_relaxed)) return 0;

        nodes++;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return adjust_eval_with_corr(b, eval_node(b, ply), ply);
        if (is_insufficient(b)) return 0;

        board_stack[ply] = &b;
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
        int stand_pat = -INF;
        if (!in_check) {
            if (tt_hit && std::abs(tte.static_eval) < MATE_BOUND) raw_eval = tte.static_eval;
            else raw_eval = eval_node(b, ply);
            stand_pat = adjust_eval_with_corr(b, raw_eval, ply);
            best_score = stand_pat;
            if (stand_pat >= beta) return stand_pat;
            if (stand_pat > alpha) alpha = stand_pat;
            if (stand_pat + 1020 < alpha) return alpha;
        }

        MoveList& list = move_lists[ply][0];
        generate_moves(b, list, !in_check);
        score_qmoves(b, list, tt_move);

        int legal = 0;
        Move best_move = 0;

        for (int i = 0; i < list.count; i++) {
            pick_best(list, i);
            Move m = list.moves[i];

            if (!in_check && move_is_cap(m) && move_promo(m) == NO_PIECE) {
                if (!move_is_ep(m)) {
                    int vp = b.piece_on(move_to(m));
                    int val = (vp != NO_PIECE) ? q_piece_val[vp % 6] : 0;
                    if (stand_pat + val + 190 < alpha) continue;
                }
                if (!b.see_ge(m, 0)) continue;
            }

            Board next = b;
            if (!next.make_move(m)) continue;
            legal++;
            tt.prefetch(next.hash_key);

            acc_ready[ply + 1] = false;
            acc_null[ply + 1]  = false;
            acc_move[ply + 1]  = m;
            board_stack[ply + 1] = &next;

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

        Move excluded = excluded_moves[ply];
        int slot = (excluded != 0) ? 1 : 0;
        if (!excluded) pv_length[ply] = ply;
        board_stack[ply] = &b;
        bool is_root = (ply == 0), is_pv = (beta - alpha > 1);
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
        if (in_check && ply < MAX_PLY - 16 && ply < root_depth * 2) depth++;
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
                    if (tt_flag == TT_ALPHA && tt_score <= alpha) return tt_score;
                    if (tt_flag == TT_BETA  && tt_score >= beta)  return tt_score;
                }
            }
        }

        if (depth >= 4 && tt_move == 0 && !in_check && !excluded) depth--;

        int raw_eval = -INF;
        if (!in_check) {
            if (tt_hit && std::abs(tte.static_eval) < MATE_BOUND) raw_eval = tte.static_eval;
            else raw_eval = eval_node(b, ply);
        }
        int static_eval = in_check ? -INF : adjust_eval_with_corr(b, raw_eval, ply);

        int eval = static_eval;
        if (!in_check && tt_hit && std::abs(tt_score) < MATE_BOUND) {
            if ((tt_flag == TT_EXACT) ||
                (tt_flag == TT_BETA  && tt_score > eval) ||
                (tt_flag == TT_ALPHA && tt_score < eval)) {
                eval = tt_score;
            }
        }

        if (!excluded) {
            static_evals[ply] = static_eval;
            reductions[ply]   = 0;
            double_exts[ply]  = (ply > 0) ? double_exts[ply - 1] : 0;
        }

        if (!is_root && !in_check && !excluded && ply >= 1 && reductions[ply - 1] >= 3 &&
            static_evals[ply - 1] > -MATE_BOUND && static_eval + static_evals[ply - 1] < -20) {
            depth++;
        }

        bool improving = !in_check && ply >= 2 && static_evals[ply - 2] > -MATE_BOUND && static_eval > static_evals[ply - 2];

        // Reverse Futility Pruning
        if (!is_pv && !in_check && !excluded && depth <= 8 && std::abs(beta) < MATE_BOUND) {
            int margin = (improving ? 66 : 86) * depth;
            if (eval - margin >= beta)
                return (eval + beta) / 2;
        }

        // Razoring
        if (!is_pv && !in_check && !excluded && depth <= 3 && eval + 250 * depth <= alpha) {
            int qscore = qsearch(b, alpha, beta, ply);
            if (qscore <= alpha) return qscore;
        }

        // Null Move Pruning + High-Depth Verification
        if (allow_null && !is_pv && !in_check && !excluded && depth >= 3 &&
            ply >= min_nmp_ply && eval >= beta && static_eval >= beta - 25 * depth &&
            b.has_non_pawn_material(b.side)) {
            Board null_b = b;
            null_b.make_null_move();
            tt.prefetch(null_b.hash_key);
            acc_ready[ply + 1] = false;
            acc_null[ply + 1]  = true;
            board_stack[ply + 1] = &null_b;
            move_stack[ply] = 0;

            int R = 3 + depth / 4 + std::min(3, (eval - beta) / 180);
            bool pushed_n = (rep_index < 2046);
            if (pushed_n) rep_table[rep_index++] = null_b.hash_key;
            int score = -negamax(null_b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cut_node);
            if (pushed_n) rep_index--;
            if (stop_search.load(std::memory_order_relaxed)) return 0;

            if (score >= beta) {
                if (score >= MATE_BOUND) score = beta;
                if (depth < 12 || min_nmp_ply > 0) return score;

                min_nmp_ply = ply + (3 * (depth - R)) / 4;
                int saved_se = static_evals[ply];
                int saved_rd = reductions[ply];
                int saved_pl = pv_length[ply];
                int v_score  = negamax(b, depth - R, beta - 1, beta, ply, false, false);
                static_evals[ply] = saved_se;
                reductions[ply]   = saved_rd;
                pv_length[ply]    = saved_pl;
                min_nmp_ply       = 0;
                if (stop_search.load(std::memory_order_relaxed)) return 0;
                if (v_score >= beta) return score;
            }
        }

        // ProbCut
        if (!is_pv && !in_check && !excluded && depth >= 5 && std::abs(beta) < MATE_BOUND - 300 &&
            !(tt_hit && tte.depth >= depth - 3 && tt_score < beta + 185)) {
            int pc_beta  = std::min(beta + 185 - (improving ? 35 : 0), MATE_BOUND - 100);
            int pc_depth = depth - 4;
            int see_req  = std::max(0, pc_beta - static_eval);

            MoveList& caps = probcut_lists[ply];
            generate_moves(b, caps, true);
            score_qmoves(b, caps, tt_move);

            for (int i = 0; i < caps.count; i++) {
                pick_best(caps, i);
                Move cm = caps.moves[i];
                if (!b.see_ge(cm, see_req)) continue;

                Board next = b;
                if (!next.make_move(cm)) continue;
                tt.prefetch(next.hash_key);

                acc_ready[ply + 1] = false;
                acc_null[ply + 1]  = false;
                acc_move[ply + 1]  = cm;
                board_stack[ply + 1] = &next;
                move_stack[ply] = cm;
                bool pushed_p = (rep_index < 2046);
                if (pushed_p) rep_table[rep_index++] = next.hash_key;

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

        int orig_alpha = alpha, legal_moves = 0, best_score = -INF;
        Move best_move = 0;
        Move* quiets_tried = quiets_buf[ply][slot];
        Move* caps_tried   = caps_buf[ply][slot];
        Move* bad_caps     = bad_caps_buf[ply][slot];
        int*  bad_cap_s    = bad_caps_sc[ply][slot];
        int quiets_cnt = 0, caps_cnt = 0, bad_caps_cnt = 0;

        bool tt_capture = (tt_move != 0 && (move_is_cap(tt_move) || move_promo(tt_move) != NO_PIECE));

        U64 threats = 0ULL;
        bool threats_ready = false;
        auto ensure_threats = [&]() -> U64 {
            if (!threats_ready) {
                threats = b.compute_threats(b.side ^ 1);
                threats_ready = true;
            }
            return threats;
        };

        enum PickerStage { ST_TT = 0, ST_GEN_CAPS, ST_GOOD_CAPS, ST_SPECIAL_QUIETS, ST_GEN_QUIETS, ST_QUIETS, ST_BAD_CAPS, ST_DONE };
        PickerStage stage = ST_TT;
        MoveList& list = move_lists[ply][slot];
        int move_idx = 0;
        int bad_idx  = 0;

        Move tried_tt_m = 0;
        Move special_q[3] = {0, 0, 0};
        int  special_cnt  = 0;
        int  special_idx  = 0;

        auto next_move = [&]() -> Move {
            while (stage != ST_DONE) {
                if (stage == ST_TT) {
                    stage = ST_GEN_CAPS;
                    if (tt_move != 0 && tt_move != excluded && b.is_pseudo_legal(tt_move)) {
                        tried_tt_m = tt_move;
                        return tt_move;
                    }
                } else if (stage == ST_GEN_CAPS) {
                    generate_moves(b, list, true);
                    if (list.count > 0) score_captures(b, ensure_threats(), list);
                    move_idx = 0;
                    stage = ST_GOOD_CAPS;
                } else if (stage == ST_GOOD_CAPS) {
                    while (move_idx < list.count) {
                        pick_best(list, move_idx);
                        Move m = list.moves[move_idx];
                        int sc = list.scores[move_idx++];
                        if (m == tried_tt_m) continue;
                        if (move_promo(m) != NO_PIECE) return m;
                        int atk = move_piece(m) % 6;
                        int vic = 0;
                        if (!move_is_ep(m)) {
                            int vp = b.piece_on(move_to(m));
                            if (vp != NO_PIECE) vic = vp % 6;
                        }
                        int ch = sc - mvv_lva[atk][vic] * 32;
                        bool good = (vic > atk && ch >= 0) ? true : b.see_ge(m, -ch / 64);
                        if (good) return m;
                        if (bad_caps_cnt < 32) {
                            bad_caps[bad_caps_cnt]  = m;
                            bad_cap_s[bad_caps_cnt] = sc;
                            bad_caps_cnt++;
                        }
                    }
                    special_cnt = 0;
                    special_idx = 0;
                    Move prev_m = (ply >= 1) ? move_stack[ply - 1] : 0;
                    Move cm_m   = prev_m ? countermoves[move_piece(prev_m)][move_to(prev_m)] : 0;
                    Move cands[3] = { killers[0][ply], killers[1][ply], cm_m };
                    for (int k = 0; k < 3; k++) {
                        Move km = cands[k];
                        if (!km || km == tried_tt_m || km == excluded) continue;
                        if (move_is_cap(km) || move_promo(km) != NO_PIECE) continue;
                        bool dup = false;
                        for (int j = 0; j < special_cnt; j++) if (special_q[j] == km) { dup = true; break; }
                        if (!dup && b.is_pseudo_legal(km)) special_q[special_cnt++] = km;
                    }
                    stage = ST_SPECIAL_QUIETS;
                } else if (stage == ST_SPECIAL_QUIETS) {
                    if (special_idx < special_cnt) return special_q[special_idx++];
                    stage = ST_GEN_QUIETS;
                } else if (stage == ST_GEN_QUIETS) {
                    generate_quiets(b, list);
                    if (list.count > 0) score_quiets(b, ensure_threats(), list, ply);
                    move_idx = 0;
                    stage = ST_QUIETS;
                } else if (stage == ST_QUIETS) {
                    while (move_idx < list.count) {
                        pick_best(list, move_idx);
                        Move m = list.moves[move_idx++];
                        if (m == tried_tt_m) continue;
                        bool is_sp = false;
                        for (int j = 0; j < special_cnt; j++) if (special_q[j] == m) { is_sp = true; break; }
                        if (is_sp) continue;
                        return m;
                    }
                    bad_idx = 0;
                    stage = ST_BAD_CAPS;
                } else if (stage == ST_BAD_CAPS) {
                    if (bad_idx < bad_caps_cnt) return bad_caps[bad_idx++];
                    stage = ST_DONE;
                }
            }
            return 0;
        };

        Move m;
        while ((m = next_move()) != 0) {
            if (m == excluded) continue;
            if (is_root && !excluded_root_moves.empty()) {
                if (std::find(excluded_root_moves.begin(), excluded_root_moves.end(), m) != excluded_root_moves.end())
                    continue;
            }

            Board next = b;
            if (!next.make_move(m)) continue;
            legal_moves++;
            tt.prefetch(next.hash_key);

            bool is_quiet = !move_is_cap(m) && (move_promo(m) == NO_PIECE);
            bool gives_check = next.in_check();
            int  qhist = 0;
            bool escapes_threat = false;
            if (is_quiet && m != tried_tt_m) {
                U64 th = ensure_threats();
                qhist = get_quiet_hist(b, th, m, ply);
                escapes_threat = (bit(move_from(m)) & th) != 0;
            }

            // High-Depth Move Pruning
            if (!is_root && !is_pv && !in_check && !gives_check && legal_moves > 1 && best_score > -MATE_BOUND) {
                if (is_quiet) {
                    int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
                    if (depth <= 8 && legal_moves > lmp_limit) continue;
                    if (depth <= 7 && !escapes_threat && static_eval + 110 + 88 * depth + qhist / 128 <= alpha) continue;
                    if (depth <= 4 && !escapes_threat && qhist < -2400 * depth) continue;
                    if (depth <= 8 && !b.see_ge(m, -25 * depth * depth)) continue;
                } else if (depth <= 8 && move_promo(m) == NO_PIECE) {
                    if (!b.see_ge(m, -85 * depth)) continue;
                }
            }

            // Double Singular Extensions + Multi-Cut + 7th-rank passed pawn (isolated slot[1])
            int ext = 0;
            if (!is_root && depth >= 6 && m == tt_move && !excluded && tt_hit &&
                tte.depth >= depth - 3 && (tt_flag == TT_BETA || tt_flag == TT_EXACT) &&
                std::abs(tt_score) < MATE_BOUND - 100 && ply < MAX_PLY - 16) {
                int s_margin = depth + (tt_pv && !is_pv ? depth : 0);
                int singular_beta  = std::max(-MATE_BOUND + 100, tt_score - s_margin);
                int singular_depth = (depth - 1) / 2;

                Move saved_ms = move_stack[ply];
                excluded_moves[ply] = m;
                int s_score = negamax(b, singular_depth, singular_beta - 1, singular_beta, ply, false, cut_node);
                excluded_moves[ply] = 0;
                move_stack[ply] = saved_ms;
                if (stop_search.load(std::memory_order_relaxed)) return 0;

                if (s_score < singular_beta) {
                    ext = 1;
                    if (!is_pv && s_score < singular_beta - 35 && double_exts[ply] < 6 && ply < 48) {
                        ext = 2;
                        double_exts[ply]++;
                    }
                } else if (singular_beta >= beta) {
                    return singular_beta;
                } else if (tt_score >= beta) {
                    ext = -2;
                } else if (cut_node) {
                    ext = -1;
                }
            }

            int mp = move_piece(m), mto = move_to(m);
            if (ext == 0 && !in_check && ((mp == WP && (mto >> 3) == 6) || (mp == BP && (mto >> 3) == 1)))
                ext = 1;

            acc_ready[ply + 1] = false;
            acc_null[ply + 1]  = false;
            acc_move[ply + 1]  = m;
            board_stack[ply + 1] = &next;
            move_stack[ply] = m;
            bool pushed_m = (rep_index < 2046);
            if (pushed_m) rep_table[rep_index++] = next.hash_key;

            U64 nodes_before = is_root ? nodes : 0;
            int new_depth = std::max(0, depth - 1 + ext);
            int score;
            if (legal_moves == 1) {
                score = -negamax(next, new_depth, -beta, -alpha, ply + 1, true, false);
            } else {
                int reduction = 0;
                if (depth >= 3 && legal_moves >= 2 && !in_check && !gives_check) {
                    int r1024 = lmr_table[std::min(depth, 63)][std::min(legal_moves, 63)];
                    if (is_quiet) {
                        if (tt_pv)           r1024 -= 1024;
                        if (cut_node)        r1024 += 1024;
                        if (!improving)      r1024 += 768;
                        if (tt_capture)      r1024 += 768;
                        if (escapes_threat)  r1024 -= 768;
                        if (m == killers[0][ply] || m == killers[1][ply]) r1024 -= 1024;
                        r1024 -= (qhist * 1024) / 6400;
                        reduction = std::clamp(r1024 / 1024, 0, std::max(0, new_depth - 1));
                    } else if (move_promo(m) == NO_PIECE) {
                        int ch = get_cap_hist(b, ensure_threats(), m);
                        if (stage == ST_BAD_CAPS) {
                            r1024 = r1024 / 2 + (cut_node ? 768 : 0) - (ch * 512) / 6000;
                            reduction = std::clamp(r1024 / 1024, 0, std::max(0, new_depth - 1));
                        } else if (!is_pv && ch < -1500) {
                            r1024 = r1024 / 3 + (cut_node ? 512 : 0);
                            reduction = std::clamp(r1024 / 1024, 0, std::max(0, new_depth - 1));
                        }
                    }
                }

                reductions[ply] = reduction;
                score = -negamax(next, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true);
                reductions[ply] = 0;

                if (score > alpha && reduction > 0) {
                    int re_depth = new_depth;
                    if (score > best_score + 60 + 2 * new_depth) re_depth++;
                    else if (score < best_score + new_depth) re_depth = std::max(0, re_depth - 1);
                    score = -negamax(next, re_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
                if (score > alpha && score < beta)
                    score = -negamax(next, new_depth, -beta, -alpha, ply + 1, true, false);
            }

            if (pushed_m) rep_index--;
            if (is_root) root_move_nodes[move_from(m)][move_to(m)] += (nodes - nodes_before);
            if (stop_search.load(std::memory_order_relaxed)) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (!excluded) {
                        pv_table[ply][ply] = m;
                        for (int next_p = ply + 1; next_p < pv_length[ply + 1]; next_p++)
                            pv_table[ply][next_p] = pv_table[ply + 1][next_p];
                        pv_length[ply] = pv_length[ply + 1];
                    }

                    if (alpha >= beta) {
                        int bonus = std::min(1200, depth * depth * 3 + depth * 12);
                        U64 th = ensure_threats();
                        if (is_quiet) {
                            if (killers[0][ply] != m) { killers[1][ply] = killers[0][ply]; killers[0][ply] = m; }
                            if (ply >= 1 && move_stack[ply - 1]) {
                                Move pm = move_stack[ply - 1];
                                countermoves[move_piece(pm)][move_to(pm)] = m;
                            }
                            update_quiet_history(b, th, m, ply, bonus);
                            for (int q = 0; q < quiets_cnt; q++) update_quiet_history(b, th, quiets_tried[q], ply, -bonus);
                        } else if (move_is_cap(m)) {
                            update_capture_history(b, th, m, bonus);
                        }
                        for (int ci = 0; ci < caps_cnt; ci++) update_capture_history(b, th, caps_tried[ci], -bonus);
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
            if (!in_check && best_quiet && std::abs(best_score) < MATE_BOUND - 100 && static_eval > -MATE_BOUND) {
                if ((flag == TT_EXACT) ||
                    (flag == TT_BETA  && best_score > static_eval) ||
                    (flag == TT_ALPHA && best_score < static_eval)) {
                    update_corr_history(b, depth, best_score - static_eval, ply);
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

std::vector<std::unique_ptr<SearchWorker>> g_workers;
bool g_fresh_game = true;

} // namespace

void init_search_tables() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            lmr_table[d][m] = (int)((0.78 + std::log(d) * std::log(m) / 1.92) * 1024.0);
}

void clear_search_state() {
    tt.clear();
    g_fresh_game = true;
}

void set_game_history(const U64* hashes, int count) {
    base_history_len = std::min(count, 2000);
    if (base_history_len > 0) std::memcpy(base_history, hashes, sizeof(U64) * base_history_len);
}

void start_search(Board root_board, int max_depth, int64_t soft_ms, int64_t hard_ms,
                  bool use_time, U64 node_limit, bool fixed_movetime) {
    stop_search.store(false);
    tt.new_search();

    if (options.multi_pv == 1 && node_limit == 0) {
        Move book_move = probe_book(root_board);
        if (book_move != 0) {
            std::cout << "info string Reaper 3.0 GM Book\n"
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

    auto t0 = std::chrono::steady_clock::now();
    bool resized = ((int)g_workers.size() != num_threads);
    if (resized) {
        g_workers.clear();
        g_workers.reserve(num_threads);
        for (int i = 0; i < num_threads; i++) {
            auto w = std::make_unique<SearchWorker>();
            w->clear_persistent();
            g_workers.push_back(std::move(w));
        }
    }
    auto& workers = g_workers;
    bool fresh = g_fresh_game || resized;
    g_fresh_game = false;

    for (int i = 0; i < num_threads; i++) {
        workers[i]->thread_id = i;
        workers[i]->start_time = t0;
        workers[i]->hard_limit_ms = hard_ms;
        workers[i]->use_time = use_time;
        workers[i]->max_nodes = (i == 0) ? node_limit : 0;
        workers[i]->init_from_base(root_board, fresh);
    }

    std::vector<std::thread> helpers;
    for (int t = 1; t < num_threads; t++) {
        helpers.emplace_back([&, t]() {
            int h_prev = 0;
            for (int d = 1 + (t % 3); d <= max_depth && !stop_search.load(std::memory_order_relaxed); d++) {
                workers[t]->root_depth = d;
                int a = -INF, b = INF, delta = 22;
                if (d >= 5 && std::abs(h_prev) < MATE_BOUND) {
                    a = h_prev - delta;
                    b = h_prev + delta;
                }
                int sc = 0;
                while (!stop_search.load(std::memory_order_relaxed)) {
                    sc = workers[t]->negamax(root_board, d, a, b, 0, true, false);
                    if (stop_search.load(std::memory_order_relaxed)) break;
                    if (sc <= a) { b = (a + b) / 2; a = std::max(-INF, a - delta); delta = delta + delta / 2 + 14; }
                    else if (sc >= b) { b = std::min(INF, b + delta); delta = delta + delta / 2 + 14; }
                    else break;
                }
                h_prev = sc;
            }
        });
    }

    int prev_score = 0, avg_score = 0, last_swing = 0;
    Move prev_best = 0;
    int stability  = 0;

    for (int depth = 1; depth <= max_depth; depth++) {
        workers[0]->root_depth = depth;
        workers[0]->excluded_root_moves.clear();
        workers[0]->seldepth = 0;

        std::memset(workers[0]->root_move_nodes, 0, sizeof(workers[0]->root_move_nodes));
        U64 depth_nodes_start = workers[0]->nodes;

        if (depth >= 4 && std::abs(avg_score) < MATE_BOUND) {
            int opt = (100 * avg_score) / (std::abs(avg_score) + 220);
            workers[0]->optimism[root_board.side]     = opt;
            workers[0]->optimism[root_board.side ^ 1] = -opt;
            workers[0]->root_contempt = (avg_score < -80) ? 0 : options.contempt;
        }

        for (int pv_idx = 1; pv_idx <= multipv; pv_idx++) {
            int alpha = -INF, beta = INF, delta = 16;
            if (multipv == 1 && depth >= 5 && std::abs(prev_score) < MATE_BOUND) {
                alpha = prev_score - delta;
                beta  = prev_score + delta;
            }

            int score = 0;
            while (true) {
                score = workers[0]->negamax(root_board, depth, alpha, beta, 0, true, false);
                if (stop_search.load(std::memory_order_relaxed)) break;
                if (score <= alpha) {
                    beta  = (alpha + beta) / 2;
                    alpha = std::max(-INF, alpha - delta);
                    delta = delta + delta / 2 + 12;
                } else if (score >= beta) {
                    beta  = std::min(INF, beta + delta);
                    delta = delta + delta / 2 + 12;
                } else break;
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
            if (fixed_movetime) {
                if (elapsed >= hard_ms) break;
            } else {
                int64_t dyn_soft = soft_ms;
                if (depth >= 6) {
                    U64 depth_nodes = std::max<U64>(1, workers[0]->nodes - depth_nodes_start);
                    U64 best_n = global_best ? workers[0]->root_move_nodes[move_from(global_best)][move_to(global_best)] : 0;
                    double best_frac = std::clamp((double)best_n / (double)depth_nodes, 0.0, 1.0);
                    double scale = 1.0;
                    if (last_swing <= -35 || last_swing >= 55)           scale *= 1.45;
                    else if (stability >= 5 && std::abs(last_swing) < 15) scale *= 0.72;
                    else if (stability == 0)                              scale *= 1.28;
                    scale *= (1.42 - best_frac * 0.72);
                    dyn_soft = std::clamp<int64_t>((int64_t)(soft_ms * scale), soft_ms / 3, hard_ms);
                }
                if (elapsed >= dyn_soft) break;
            }
        }
        if ((use_time || node_limit > 0) && !fixed_movetime && total_legal == 1 && depth >= 4) break;
    }

    stop_search.store(true);
    for (auto& th : helpers) if (th.joinable()) th.join();
    std::cout << "bestmove " << move_to_uci(global_best) << std::endl;
}
