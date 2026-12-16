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

int lmr_table[64][64];
U64 base_history[2048];
int base_history_len = 0;

constexpr int mvv_lva[6][6] = {
    {105, 205, 305, 405, 505, 605}, {104, 204, 304, 404, 504, 604},
    {103, 203, 303, 403, 503, 603}, {102, 202, 302, 402, 502, 602},
    {101, 201, 301, 401, 501, 601}, {100, 200, 300, 400, 500, 600}
};

struct SearchWorker {
    int thread_id = 0, seldepth = 0;
    U64 nodes = 0;
    std::chrono::steady_clock::time_point start_time;
    int64_t hard_limit_ms = -1;
    bool use_time = false;

    U64 rep_table[2048];
    int rep_index = 0;

    // Move ordering & History tables
    Move killers[2][MAX_PLY];
    Move countermoves[12][64];
    int  history[12][64];
    int16_t cont_hist[12][64][12][64]; // 1-ply continuation history (~1.17 MB)
    int  static_evals[MAX_PLY];
    Move excluded_moves[MAX_PLY];      // For Stockfish-style Singular Extensions

    // Stockfish-inspired Static Evaluation Correction History (Pawn + NonPawn White/Black)
    int16_t pawn_corr[2][CORR_SIZE];
    int16_t np_corr[2][2][CORR_SIZE];

    // Incremental NNUE Accumulator Stack (0..MAX_PLY+4)
    NNUE::Accumulator acc_stack[MAX_PLY + 6];

    // Triangular PV table
    Move pv_table[MAX_PLY][MAX_PLY];
    int  pv_length[MAX_PLY];

    // MultiPV exclusion list at root
    std::vector<Move> excluded_root_moves;

    void init_from_base(const Board& root_board) {
        nodes = 0; seldepth = 0;
        rep_index = base_history_len;
        if (rep_index > 0) std::memcpy(rep_table, base_history, sizeof(U64) * rep_index);
        std::memset(killers, 0, sizeof(killers));
        std::memset(countermoves, 0, sizeof(countermoves));
        std::memset(history, 0, sizeof(history));
        std::memset(cont_hist, 0, sizeof(cont_hist));
        std::memset(static_evals, 0, sizeof(static_evals));
        std::memset(excluded_moves, 0, sizeof(excluded_moves));
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
        std::memset(np_corr, 0, sizeof(np_corr));
        std::memset(pv_length, 0, sizeof(pv_length));

        if (options.use_nnue && NNUE::loaded) {
            NNUE::refresh(acc_stack[0], root_board);
        }
    }

    inline void check_time() {
        if (thread_id == 0 && use_time && (nodes & 2047) == 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_time).count();
            if (elapsed >= hard_limit_ms) stop_search.store(true, std::memory_order_relaxed);
        }
    }

    bool is_repetition(U64 key, int halfmove) const {
        int limit = std::max(0, rep_index - halfmove);
        for (int i = rep_index - 2; i >= limit; i -= 2)
            if (rep_table[i] == key) return true;
        return false;
    }

    inline int adjust_eval_with_corr(const Board& b, int raw_eval) const {
        int c  = (int)pawn_corr[b.side][b.pawn_key & CORR_MASK] * 2;
        c     += (int)np_corr[b.side][WHITE][b.non_pawn_key[WHITE] & CORR_MASK];
        c     += (int)np_corr[b.side][BLACK][b.non_pawn_key[BLACK] & CORR_MASK];
        int adj = raw_eval + c / 64;
        return std::clamp(adj, -MATE_BOUND + 500, MATE_BOUND - 500);
    }

    static inline void update_corr_entry(int16_t& entry, int scaled_diff, int weight) {
        int cur = entry;
        int next = (cur * (256 - weight) + scaled_diff * weight) / 256;
        entry = (int16_t)std::clamp(next, -4096, 4096);
    }

    inline void update_corr_history(const Board& b, int depth, int diff) {
        int weight = std::min(depth * depth + 2 * depth + 1, 128);
        int scaled = std::clamp(diff * 16, -2048, 2048);
        update_corr_entry(pawn_corr[b.side][b.pawn_key & CORR_MASK], scaled, weight);
        update_corr_entry(np_corr[b.side][WHITE][b.non_pawn_key[WHITE] & CORR_MASK], scaled, weight);
        update_corr_entry(np_corr[b.side][BLACK][b.non_pawn_key[BLACK] & CORR_MASK], scaled, weight);
    }

    inline void update_history(Move m, Move prev_move, int bonus) {
        int clamped = std::clamp(bonus, -400, 400);
        int mp = move_piece(m), mto = move_to(m);
        int& h = history[mp][mto];
        h += clamped - (h * std::abs(clamped)) / 16384;

        if (prev_move) {
            int16_t& ch = cont_hist[move_piece(prev_move)][move_to(prev_move)][mp][mto];
            int chv = ch;
            chv += clamped - (chv * std::abs(clamped)) / 16384;
            ch = (int16_t)std::clamp(chv, -16384, 16384);
        }
    }

    inline int get_quiet_hist(Move m, Move prev_move) const {
        int mp = move_piece(m), mto = move_to(m);
        int score = history[mp][mto];
        if (prev_move) score += cont_hist[move_piece(prev_move)][move_to(prev_move)][mp][mto];
        return score;
    }

    void score_moves(const Board& b, MoveList& list, Move tt_move, Move prev_move, int ply) const {
        Move cm = prev_move ? countermoves[move_piece(prev_move)][move_to(prev_move)] : 0;
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (m == tt_move) { list.scores[i] = 2000000; continue; }
            if (move_is_cap(m)) {
                int atk = move_piece(m) % 6, vic = 0;
                if (!move_is_ep(m)) { int vp = b.piece_on(move_to(m)); if (vp != NO_PIECE) vic = vp % 6; }
                list.scores[i] = (b.see_ge(m, 0) ? 1000000 : -200000) + mvv_lva[atk][vic];
            } else if (move_promo(m) != NO_PIECE) { list.scores[i] = 950000 + (move_promo(m) % 6) * 100; }
            else if (m == killers[0][ply])        { list.scores[i] = 900000; }
            else if (m == killers[1][ply])        { list.scores[i] = 850000; }
            else if (m == cm)                     { list.scores[i] = 800000; }
            else                                  { list.scores[i] = get_quiet_hist(m, prev_move); }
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
        return evaluate(b, acc);
    }

    int qsearch(const Board& b, int alpha, int beta, int ply) {
        check_time();
        if (stop_search.load(std::memory_order_relaxed)) return 0;

        nodes++;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return adjust_eval_with_corr(b, eval_node(b, ply));

        int raw_eval = eval_node(b, ply);
        int stand_pat = adjust_eval_with_corr(b, raw_eval);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;

        constexpr int DELTA_MARGIN = 1050;
        if (stand_pat + DELTA_MARGIN < alpha) return alpha;

        MoveList list;
        generate_moves(b, list, true);
        score_moves(b, list, 0, 0, ply);

        bool use_nn = (options.use_nnue && NNUE::loaded);

        for (int i = 0; i < list.count; i++) {
            pick_best(list, i);
            Move m = list.moves[i];
            if (move_is_cap(m) && move_promo(m) == NO_PIECE && !b.see_ge(m, 0)) continue;

            Board next = b;
            if (!next.make_move(m)) continue;

            if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, m);
            int score = -qsearch(next, -beta, -alpha, ply + 1);
            if (stop_search.load(std::memory_order_relaxed)) return 0;
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    int negamax(const Board& b, int depth, int alpha, int beta, int ply, bool allow_null, Move prev_move) {
        check_time();
        if (stop_search.load(std::memory_order_relaxed)) return 0;

        pv_length[ply] = ply;
        bool is_root = (ply == 0), is_pv = (beta - alpha > 1);
        Move excluded = excluded_moves[ply];
        if (ply > seldepth) seldepth = ply;

        if (!is_root) {
            if (b.halfmove >= 100 || is_repetition(b.hash_key, b.halfmove))
                return (ply & 1) ? options.contempt : -options.contempt;
            if (ply >= MAX_PLY - 1) return adjust_eval_with_corr(b, eval_node(b, ply));
            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta  = std::min(beta,  MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        bool in_check = b.in_check();
        if (in_check) depth++;
        if (depth <= 0) return qsearch(b, alpha, beta, ply);

        nodes++;

        // Transposition Table Probe (skipped during singular search or MultiPV root)
        TTEntry tte{};
        bool tt_hit = false;
        Move tt_move = 0;
        int  tt_score = -INF;
        uint8_t tt_flag = TT_NONE;
        if (!excluded && (excluded_root_moves.empty() || !is_root)) {
            if (tt.probe(b.hash_key, tte)) {
                tt_hit   = true;
                tt_move  = tte.best_move;
                tt_flag  = TranspositionTable::entry_flag(tte);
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

        int raw_eval    = in_check ? -INF : eval_node(b, ply);
        int static_eval = in_check ? -INF : adjust_eval_with_corr(b, raw_eval);
        static_evals[ply] = static_eval;
        bool improving = !in_check && ply >= 2 && static_eval > static_evals[ply - 2];

        // Reverse Futility Pruning (RFP)
        if (!is_pv && !in_check && !excluded && depth <= 7 && std::abs(beta) < MATE_BOUND) {
            int margin = (improving ? 65 : 85) * depth;
            if (static_eval - margin >= beta) return static_eval;
        }

        // Razoring
        if (!is_pv && !in_check && !excluded && depth <= 2 && static_eval + 240 * depth <= alpha) {
            int qscore = qsearch(b, alpha, beta, ply);
            if (qscore <= alpha) return qscore;
        }

        // Null Move Pruning (NMP)
        bool use_nn = (options.use_nnue && NNUE::loaded);
        if (allow_null && !is_pv && !in_check && !excluded && depth >= 3 &&
            static_eval >= beta && b.has_non_pawn_material(b.side)) {
            Board null_b = b;
            null_b.make_null_move();
            if (use_nn) acc_stack[ply + 1] = acc_stack[ply];
            int R = 2 + depth / 4 + std::min(3, (static_eval - beta) / 200);
            rep_table[rep_index++] = null_b.hash_key;
            int score = -negamax(null_b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, 0);
            rep_index--;
            if (stop_search.load(std::memory_order_relaxed)) return 0;
            if (score >= beta && score < MATE_BOUND) return beta;
        }

        MoveList list;
        generate_moves(b, list, false);
        score_moves(b, list, tt_move, prev_move, ply);

        int orig_alpha = alpha, legal_moves = 0, best_score = -INF;
        Move best_move = 0, quiets_tried[64];
        int quiets_cnt = 0;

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

            // Pruning (Futility, LMP, SEE) — protects checks & king-zone sacrifices!
            if (!is_root && !is_pv && !in_check && !gives_check && legal_moves > 1 && best_score > -MATE_BOUND) {
                if (is_quiet && !attacks_kzone) {
                    if (depth <= 4 && static_eval + 105 * depth <= alpha) continue;
                    if (depth <= 4 && legal_moves > (improving ? 5 : 3) + depth * depth) continue;
                }
                if (depth <= 4 && !attacks_kzone && !b.see_ge(m, is_quiet ? (-55 * depth) : (-90 * depth)))
                    continue;
            }

            // Extensions: Singular Extensions (Stockfish Step 16) + 7th-rank passed pawn
            int ext = 0;
            if (!is_root && depth >= 7 && m == tt_move && !excluded && tt_hit &&
                tte.depth >= depth - 3 && (tt_flag == TT_BETA || tt_flag == TT_EXACT) &&
                std::abs(tt_score) < MATE_BOUND - 100) {
                int singular_beta  = std::max(-MATE_BOUND + 100, tt_score - 2 * depth);
                int singular_depth = (depth - 1) / 2;
                excluded_moves[ply] = m;
                int s_score = negamax(b, singular_depth, singular_beta - 1, singular_beta, ply, false, prev_move);
                excluded_moves[ply] = 0;
                if (stop_search.load(std::memory_order_relaxed)) return 0;

                if (s_score < singular_beta) {
                    ext = 1;
                    // Double extension if super forced tactic on non-PV
                    if (!is_pv && s_score < singular_beta - 45 && ply < 40) ext = 2;
                } else if (singular_beta >= beta) {
                    // Multi-Cut Pruning: multiple moves beat beta
                    return singular_beta;
                } else if (tt_score >= beta) {
                    // Negative extension: TT move isn't singular, search slightly shallower
                    ext = -1;
                }
            }

            int mp = move_piece(m), mto = move_to(m);
            if (ext == 0 && ((mp == WP && (mto >> 3) == 6) || (mp == BP && (mto >> 3) == 1)))
                ext = 1;

            if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, m);
            rep_table[rep_index++] = next.hash_key;

            int new_depth = std::max(0, depth - 1 + ext);
            int score;
            if (legal_moves == 1) {
                score = -negamax(next, new_depth, -beta, -alpha, ply + 1, true, m);
            } else {
                // Late Move Reductions (LMR) with Continuation History & King-Attack Protection
                int reduction = 0;
                if (depth >= 3 && legal_moves >= 4 && is_quiet && !in_check && !gives_check) {
                    reduction = lmr_table[std::min(depth, 63)][std::min(legal_moves, 63)];
                    if (is_pv) reduction--;
                    if (attacks_kzone) reduction--;
                    if (!improving) reduction++;
                    if (m == killers[0][ply] || m == killers[1][ply]) reduction--;
                    reduction -= get_quiet_hist(m, prev_move) / 5500;
                    reduction = std::clamp(reduction, 0, std::max(0, new_depth - 1));
                }

                score = -negamax(next, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, m);
                if (score > alpha && reduction > 0)
                    score = -negamax(next, new_depth, -alpha - 1, -alpha, ply + 1, true, m);
                if (score > alpha && score < beta)
                    score = -negamax(next, new_depth, -beta, -alpha, ply + 1, true, m);
            }

            rep_index--;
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
                        if (is_quiet) {
                            if (killers[0][ply] != m) { killers[1][ply] = killers[0][ply]; killers[0][ply] = m; }
                            if (prev_move) countermoves[move_piece(prev_move)][move_to(prev_move)] = m;
                            int bonus = std::min(400, depth * depth);
                            update_history(m, prev_move, bonus);
                            for (int q = 0; q < quiets_cnt; q++) update_history(quiets_tried[q], prev_move, -bonus);
                        }
                        break;
                    }
                }
            }
            if (is_quiet && quiets_cnt < 64) quiets_tried[quiets_cnt++] = m;
        }

        if (legal_moves == 0) {
            if (excluded) return alpha;
            return in_check ? (-MATE_SCORE + ply) : 0;
        }

        if (!excluded && (excluded_root_moves.empty() || !is_root)) {
            uint8_t flag = (best_score <= orig_alpha) ? TT_ALPHA : (best_score >= beta ? TT_BETA : TT_EXACT);
            tt.store(b.hash_key, best_move, best_score, depth, flag, ply);

            // Stockfish-style Static Eval Correction History Update
            bool best_quiet = (best_move == 0) || (!move_is_cap(best_move) && move_promo(best_move) == NO_PIECE);
            if (!in_check && best_quiet && std::abs(best_score) < MATE_BOUND - 100) {
                if ((flag == TT_EXACT) ||
                    (flag == TT_BETA  && best_score > static_eval) ||
                    (flag == TT_ALPHA && best_score < static_eval)) {
                    update_corr_history(b, depth, best_score - raw_eval);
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
            lmr_table[d][m] = (int)(0.75 + std::log(d) * std::log(m) / 2.25);
}

void clear_search_state() { tt.clear(); }

void set_game_history(const U64* hashes, int count) {
    base_history_len = std::min(count, 2000);
    if (base_history_len > 0) std::memcpy(base_history, hashes, sizeof(U64) * base_history_len);
}

void start_search(Board root_board, int max_depth, int64_t soft_ms, int64_t hard_ms, bool use_time) {
    stop_search.store(false);
    tt.new_search();

    // Phase 1: Use Solid Defense Opening Book if enabled and in single-PV game mode
    if (options.multi_pv == 1) {
        Move book_move = probe_book(root_board);
        if (book_move != 0) {
            std::cout << "info string Reaper Phase-1 Solid Book\n"
                      << "bestmove " << move_to_uci(book_move) << std::endl;
            return;
        }
    }

    // Count total legal moves for MultiPV cap & fallback move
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

    // Heap-allocate SearchWorkers so large cont_hist & acc_stack never touch thread stack limits!
    std::vector<std::unique_ptr<SearchWorker>> workers;
    workers.reserve(num_threads);
    auto t0 = std::chrono::steady_clock::now();

    for (int i = 0; i < num_threads; i++) {
        auto w = std::make_unique<SearchWorker>();
        w->thread_id = i;
        w->start_time = t0;
        w->hard_limit_ms = hard_ms;
        w->use_time = use_time;
        w->init_from_base(root_board);
        workers.push_back(std::move(w));
    }

    // Spawn Lazy SMP helper threads
    std::vector<std::thread> helpers;
    for (int t = 1; t < num_threads; t++) {
        helpers.emplace_back([&, t]() {
            for (int d = 1 + (t % 2); d <= max_depth && !stop_search.load(std::memory_order_relaxed); d++)
                workers[t]->negamax(root_board, d, -INF, INF, 0, true, 0);
        });
    }

    // Main thread Iterative Deepening + Aspiration Windows + MultiPV
    int prev_score = 0;
    for (int depth = 1; depth <= max_depth; depth++) {
        workers[0]->excluded_root_moves.clear();
        workers[0]->seldepth = 0;

        for (int pv_idx = 1; pv_idx <= multipv; pv_idx++) {
            int alpha = -INF, beta = INF, delta = 30;
            if (multipv == 1 && depth >= 5 && std::abs(prev_score) < MATE_BOUND) {
                alpha = prev_score - delta;
                beta  = prev_score + delta;
            }

            int score = 0;
            while (true) {
                score = workers[0]->negamax(root_board, depth, alpha, beta, 0, true, 0);
                if (stop_search.load(std::memory_order_relaxed)) break;
                if (score <= alpha) { alpha = std::max(-INF, alpha - delta); delta = delta * 3 / 2 + 15; }
                else if (score >= beta) { beta = std::min(INF, beta + delta); delta = delta * 3 / 2 + 15; }
                else break;
            }

            if (stop_search.load(std::memory_order_relaxed) && depth > 1) break;

            Move pv_best = (workers[0]->pv_length[0] > 0) ? workers[0]->pv_table[0][0] : global_best;
            if (pv_idx == 1 && pv_best != 0) { global_best = pv_best; prev_score = score; }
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
            if (elapsed >= soft_ms) break;
        }
        if (use_time && total_legal == 1 && depth >= 4) break;
    }

    stop_search.store(true);
    for (auto& th : helpers) if (th.joinable()) th.join();
    std::cout << "bestmove " << move_to_uci(global_best) << std::endl;
}
