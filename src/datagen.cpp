#include "datagen.h"
#include "board.h"
#include "movegen.h"
#include "eval.h"
#include "nnue.h"
#include "book.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

namespace {

#pragma pack(push, 1)
struct TrainSample {
    uint8_t  board32[32]; // 4 bits per square: 0=empty, 1..6=WP..WK, 7..12=BP..BK
    int16_t  score;       // White-POV centipawns
    uint8_t  stm;         // 0=White, 1=Black
    uint8_t  result;      // 0=BlackWin, 1=Draw, 2=WhiteWin
    uint16_t ply;
    uint16_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(TrainSample) == 40, "TrainSample must be 40 bytes");

inline TrainSample pack_board(const Board& b, int white_score, int ply) {
    TrainSample s{};
    for (int sq = 0; sq < 64; sq += 2) {
        int p0 = b.piece_on(sq);
        int p1 = b.piece_on(sq + 1);
        uint8_t lo = (p0 == NO_PIECE) ? 0 : (uint8_t)(p0 + 1);
        uint8_t hi = (p1 == NO_PIECE) ? 0 : (uint8_t)(p1 + 1);
        s.board32[sq >> 1] = (uint8_t)(lo | (hi << 4));
    }
    s.score = (int16_t)std::clamp(white_score, -30000, 30000);
    s.stm = (uint8_t)b.side;
    s.result = 1;
    s.ply = (uint16_t)std::min(ply, 65535);
    s.reserved = 0;
    return s;
}

constexpr int DG_TT_BITS   = 18; // 262,144 entries (~5 MB per thread)
constexpr int DG_TT_SIZE   = 1 << DG_TT_BITS;
constexpr int DG_TT_MASK   = DG_TT_SIZE - 1;
constexpr int DG_CORR_SIZE = 8192;
constexpr int DG_CORR_MASK = DG_CORR_SIZE - 1;

enum : uint8_t { DG_NONE = 0, DG_EXACT = 1, DG_LOWER = 2, DG_UPPER = 3 };

struct DgTTEntry {
    U64     key   = 0;
    Move    move  = 0;
    int16_t score = 0;
    int8_t  depth = 0;
    uint8_t bound = DG_NONE;
};

static int dg_lmr[64][64];
static void init_dg_lmr() {
    static bool done = false;
    if (done) return;
    done = true;
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            dg_lmr[d][m] = (int)(0.75 + std::log(d) * std::log(m) / 2.25);
}

static constexpr int mvv_val[6] = { 100, 320, 330, 500, 900, 10000 };

struct LocalSearcher {
    std::vector<DgTTEntry> tt;
    Move killers[2][MAX_PLY]{};
    int  history[12][64]{};
    int16_t pawn_corr[2][DG_CORR_SIZE]{};
    NNUE::Accumulator acc_stack[MAX_PLY + 6];
    NNUE::FinnyCache finny_cache;
    U64  rep_keys[512]{};
    int  rep_len = 0;
    U64  nodes = 0;
    U64  max_nodes = 10000;
    bool stopped = false;
    Move root_best = 0;

    LocalSearcher() : tt(DG_TT_SIZE) {
        init_dg_lmr();
        clear();
    }

    void clear() {
        std::fill(tt.begin(), tt.end(), DgTTEntry{});
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        if (NNUE::loaded) finny_cache.reset();
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
    }

    inline bool is_rep(U64 key, int halfmove) const {
        int limit = std::max(0, rep_len - 1 - halfmove);
        for (int i = rep_len - 3; i >= limit; i -= 2)
            if (rep_keys[i] == key) return true;
        return false;
    }

    static inline bool is_insufficient(const Board& b) {
        if (b.bitboards[WP] | b.bitboards[BP] | b.bitboards[WR] | b.bitboards[BR] | b.bitboards[WQ] | b.bitboards[BQ])
            return false;
        int minor = popcount(b.bitboards[WN] | b.bitboards[BN] | b.bitboards[WB] | b.bitboards[BB]);
        return minor <= 1;
    }

    inline int eval_node(const Board& b, int ply) const {
        const NNUE::Accumulator* acc = (options.use_nnue && NNUE::loaded) ? &acc_stack[ply] : nullptr;
        return evaluate(b, acc);
    }

    inline int adj_eval(const Board& b, int raw) const {
        int c = pawn_corr[b.side][b.pawn_key & DG_CORR_MASK];
        return std::clamp(raw + c / 16, -MATE_BOUND + 500, MATE_BOUND - 500);
    }

    inline void upd_corr(const Board& b, int depth, int diff) {
        int16_t& e = pawn_corr[b.side][b.pawn_key & DG_CORR_MASK];
        int w = std::min(depth * depth + 2 * depth + 1, 128);
        int sc = std::clamp(diff * 16, -2048, 2048);
        e = (int16_t)std::clamp(((int)e * (256 - w) + sc * w) / 256, -4096, 4096);
    }

    void score_moves(const Board& b, MoveList& list, Move tt_move, int ply) const {
        for (int i = 0; i < list.count; i++) {
            Move m = list.moves[i];
            if (m == tt_move) { list.scores[i] = 2000000; continue; }
            if (move_is_cap(m)) {
                int vp = move_is_ep(m) ? 0 : b.piece_on(move_to(m));
                int vic = (vp == NO_PIECE) ? 0 : (vp % 6);
                int atk = move_piece(m) % 6;
                list.scores[i] = 1000000 + mvv_val[vic] * 10 - mvv_val[atk];
            } else if (move_promo(m) != NO_PIECE) {
                list.scores[i] = 950000 + (move_promo(m) % 6) * 100;
            } else if (ply < MAX_PLY && m == killers[0][ply]) {
                list.scores[i] = 900000;
            } else if (ply < MAX_PLY && m == killers[1][ply]) {
                list.scores[i] = 850000;
            } else {
                list.scores[i] = history[move_piece(m)][move_to(m)];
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

    int qsearch(const Board& b, int alpha, int beta, int ply) {
        nodes++;
        if (nodes >= max_nodes) { stopped = true; return 0; }
        if (ply >= MAX_PLY - 1) return adj_eval(b, eval_node(b, ply));

        int stand_pat = adj_eval(b, eval_node(b, ply));
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
        if (stand_pat + 1050 < alpha) return alpha;

        MoveList list;
        generate_moves(b, list, true);
        score_moves(b, list, 0, ply);

        bool use_nn = (options.use_nnue && NNUE::loaded);
        for (int i = 0; i < list.count; i++) {
            pick_best(list, i);
            Move m = list.moves[i];
            if (move_is_cap(m) && move_promo(m) == NO_PIECE && !b.see_ge(m, 0)) continue;
            Board next = b;
            if (!next.make_move(m)) continue;
            if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, next, m, &finny_cache);
            int sc = -qsearch(next, -beta, -alpha, ply + 1);
            if (stopped) return 0;
            if (sc >= beta) return beta;
            if (sc > alpha) alpha = sc;
        }
        return alpha;
    }

    int negamax(const Board& b, int depth, int alpha, int beta, int ply, bool allow_null) {
        bool is_pv = (beta - alpha > 1);
        if (ply > 0) {
            if (b.halfmove >= 100 || is_rep(b.hash_key, b.halfmove) || is_insufficient(b))
                return 0;
            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta  = std::min(beta,   MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        if (ply >= MAX_PLY - 1) return adj_eval(b, eval_node(b, ply));

        bool in_chk = b.in_check();
        if (in_chk) depth++;
        if (depth <= 0) return qsearch(b, alpha, beta, ply);

        nodes++;
        if (nodes >= max_nodes) { stopped = true; return 0; }

        DgTTEntry& tte = tt[b.hash_key & DG_TT_MASK];
        Move tt_move = 0;
        if (tte.key == b.hash_key && tte.bound != DG_NONE) {
            tt_move = tte.move;
            if (!is_pv && tte.depth >= depth) {
                int ts = tte.score;
                if (ts > MATE_BOUND) ts -= ply;
                else if (ts < -MATE_BOUND) ts += ply;
                if (tte.bound == DG_EXACT) return ts;
                if (tte.bound == DG_LOWER && ts >= beta) return ts;
                if (tte.bound == DG_UPPER && ts <= alpha) return ts;
            }
        }

        int raw_eval = in_chk ? -INF : eval_node(b, ply);
        int static_eval = in_chk ? -INF : adj_eval(b, raw_eval);

        if (!is_pv && !in_chk && depth <= 6 && std::abs(beta) < MATE_BOUND) {
            if (static_eval - 80 * depth >= beta) return static_eval;
        }

        bool use_nn = (options.use_nnue && NNUE::loaded);
        if (allow_null && !is_pv && !in_chk && depth >= 3 && static_eval >= beta && b.has_non_pawn_material(b.side)) {
            int R = 2 + depth / 4;
            Board nb = b;
            nb.make_null_move();
            if (use_nn) acc_stack[ply + 1] = acc_stack[ply];
            int nsc = -negamax(nb, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
            if (stopped) return 0;
            if (nsc >= beta) return nsc >= MATE_BOUND ? beta : nsc;
        }

        MoveList list;
        generate_moves(b, list, false);
        score_moves(b, list, tt_move, ply);

        int orig_alpha = alpha;
        Move best_m = 0;
        int best_v = -INF;
        int legal = 0;

        for (int i = 0; i < list.count; i++) {
            pick_best(list, i);
            Move m = list.moves[i];
            bool quiet = !move_is_cap(m) && (move_promo(m) == NO_PIECE);

            if (!is_pv && !in_chk && quiet && legal > 0 && depth <= 3 &&
                static_eval + 120 * depth <= alpha && std::abs(alpha) < MATE_BOUND) {
                continue;
            }

            Board next = b;
            if (!next.make_move(m)) continue;
            legal++;

            if (use_nn) NNUE::apply_move(acc_stack[ply], acc_stack[ply + 1], b, next, m, &finny_cache);
            if (rep_len < 510) rep_keys[rep_len++] = next.hash_key;

            int sc;
            if (legal == 1) {
                sc = -negamax(next, depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                int red = 0;
                if (depth >= 3 && legal >= 3 && quiet && !in_chk) {
                    red = dg_lmr[std::min(depth, 63)][std::min(legal, 63)];
                    if (is_pv) red--;
                    red = std::clamp(red, 0, depth - 2);
                }
                sc = -negamax(next, depth - 1 - red, -alpha - 1, -alpha, ply + 1, true);
                if (red > 0 && sc > alpha)
                    sc = -negamax(next, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                if (sc > alpha && sc < beta)
                    sc = -negamax(next, depth - 1, -beta, -alpha, ply + 1, true);
            }

            if (rep_len > 0) rep_len--;
            if (stopped) return 0;

            if (sc > best_v) {
                best_v = sc;
                best_m = m;
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) {
                        if (quiet && ply < MAX_PLY) {
                            if (killers[0][ply] != m) {
                                killers[1][ply] = killers[0][ply];
                                killers[0][ply] = m;
                            }
                            int bonus = std::min(depth * depth * 16, 4096);
                            int& h = history[move_piece(m)][move_to(m)];
                            h += bonus - (h * bonus) / 16384;
                        }
                        break;
                    }
                }
            }
        }

        if (legal == 0) return in_chk ? (-MATE_SCORE + ply) : 0;

        uint8_t bnd = (best_v >= beta) ? DG_LOWER : (best_v > orig_alpha ? DG_EXACT : DG_UPPER);
        if (!in_chk && (best_m == 0 || (!move_is_cap(best_m) && move_promo(best_m) == NO_PIECE)) &&
            std::abs(best_v) < MATE_BOUND - 100) {
            if ((bnd == DG_EXACT) || (bnd == DG_LOWER && best_v > static_eval) || (bnd == DG_UPPER && best_v < static_eval)) {
                upd_corr(b, depth, best_v - raw_eval);
            }
        }

        int tt_sc = best_v;
        if (tt_sc > MATE_BOUND) tt_sc += ply;
        else if (tt_sc < -MATE_BOUND) tt_sc -= ply;
        tte.key = b.hash_key;
        tte.move = best_m;
        tte.score = (int16_t)tt_sc;
        tte.depth = (int8_t)depth;
        tte.bound = bnd;

        if (ply == 0 && best_m != 0) root_best = best_m;
        return best_v;
    }

    std::pair<Move, int> search(const Board& b, U64 node_limit) {
        nodes = 0;
        max_nodes = std::max<U64>(node_limit, 500);
        stopped = false;
        root_best = 0;

        if (options.use_nnue && NNUE::loaded) {
            NNUE::refresh(acc_stack[0], b, &finny_cache);
        }

        MoveList list;
        generate_moves(b, list, false);
        for (int i = 0; i < list.count; i++) {
            Board tmp = b;
            if (tmp.make_move(list.moves[i])) { root_best = list.moves[i]; break; }
        }
        if (root_best == 0) return {0, 0};

        int best_sc = 0;
        for (int d = 1; d <= 18; d++) {
            int sc = negamax(b, d, -INF, INF, 0, true);
            if (stopped && d > 1) break;
            best_sc = sc;
            if (std::abs(sc) > MATE_BOUND && d >= 4) break;
        }
        return {root_best, best_sc};
    }
};

} // namespace

int run_datagen(int num_games, uint64_t nodes_per_move, int num_threads,
                const std::string& out_file, const std::string& nnue_file, uint64_t base_seed) {
    // Use balanced objective eval during self-play training data generation so NNUE learns pure chess truth
    options.aggression = 100;

    if (nnue_file != "none" && !nnue_file.empty()) {
        if (NNUE::load_network(nnue_file)) {
            options.use_nnue = true;
            std::cout << "[Reaper 2.0 GM-Killer Datagen] Loaded Incremental SIMD NNUE: " << nnue_file << "\n" << std::flush;
        } else {
            options.use_nnue = false;
            std::cout << "[Reaper 2.0 GM-Killer Datagen] NNUE not found, using Phase-1 HCE.\n" << std::flush;
        }
    } else {
        options.use_nnue = false;
        std::cout << "[Reaper 2.0 GM-Killer Datagen] Using Reaper Phase-1 HCE bootstrap.\n" << std::flush;
    }

    num_threads = std::max(1, num_threads);
    std::atomic<int> games_started{0};
    std::atomic<int> games_finished{0};
    std::atomic<uint64_t> total_samples{0};
    std::mutex file_mtx;

    std::ofstream out(out_file, std::ios::binary | std::ios::app);
    if (!out) {
        std::cerr << "[ERROR] Cannot open output data file: " << out_file << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        std::mt19937_64 rng(base_seed + (uint64_t)tid * 0x9E3779B97F4A7C15ULL + 1337ULL);
        auto searcher = std::make_unique<LocalSearcher>();
        std::vector<TrainSample> buf;
        buf.reserve(256);

        while (true) {
            int gidx = games_started.fetch_add(1);
            if (gidx >= num_games) break;

            Board pos;
            pos.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            searcher->clear();
            searcher->rep_len = 0;
            searcher->rep_keys[searcher->rep_len++] = pos.hash_key;
            buf.clear();

            // 75% start from built-in GM & Sound-Gambit opening lines (+2..3 random plies),
            // 25% start from 8..9 random plies for wide tactical coverage
            const auto& gm_lines = get_opening_lines();
            int rand_plies = 8 + (int)(rng() % 2);
            if (!gm_lines.empty() && (rng() % 4) != 0) {
                const std::string& line = gm_lines[rng() % gm_lines.size()];
                std::istringstream lss(line);
                std::string mstr;
                int max_book_plies = 6 + (int)(rng() % 7);
                int played = 0;
                while (played < max_book_plies && (lss >> mstr)) {
                    Move m = parse_uci_move(pos, mstr);
                    if (!m || !pos.make_move(m)) break;
                    if (searcher->rep_len < 510) searcher->rep_keys[searcher->rep_len++] = pos.hash_key;
                    played++;
                }
                rand_plies = 2 + (int)(rng() % 2);
            }
            bool aborted = false;
            for (int p = 0; p < rand_plies; p++) {
                MoveList ml;
                generate_moves(pos, ml, false);
                std::vector<Move> legal;
                legal.reserve(ml.count);
                for (int i = 0; i < ml.count; i++) {
                    Board tmp = pos;
                    if (tmp.make_move(ml.moves[i])) legal.push_back(ml.moves[i]);
                }
                if (legal.empty()) { aborted = true; break; }
                Move rm = legal[rng() % legal.size()];
                pos.make_move(rm);
                if (searcher->rep_len < 510) searcher->rep_keys[searcher->rep_len++] = pos.hash_key;
            }
            if (aborted) { games_finished.fetch_add(1); continue; }

            // Skip wildly lopsided random openings (> 500 cp blunder in random moves)
            auto [chk_m, chk_sc] = searcher->search(pos, std::min<U64>(nodes_per_move, 2000));
            if (chk_m == 0 || std::abs(chk_sc) > 550) {
                games_finished.fetch_add(1);
                continue;
            }

            int result = 1; // 0=BlackWin, 1=Draw, 2=WhiteWin
            int w_streak = 0, b_streak = 0, d_streak = 0;

            for (int ply = rand_plies; ply < 320; ply++) {
                if (pos.halfmove >= 100 || LocalSearcher::is_insufficient(pos) ||
                    searcher->is_rep(pos.hash_key, pos.halfmove)) {
                    result = 1;
                    break;
                }
                auto [bm, sc] = searcher->search(pos, nodes_per_move);
                if (bm == 0) {
                    result = pos.in_check() ? (pos.side == WHITE ? 0 : 2) : 1;
                    break;
                }

                int white_sc = (pos.side == WHITE) ? sc : -sc;
                bool quiet = !move_is_cap(bm) && (move_promo(bm) == NO_PIECE);

                // Reaper nnue-pytorch smart filtering:
                // - Skip checks, captures, promotions, mate scores
                // - Downsample heavily decided positions (|score| >= 1000 kept 30% of the time)
                if (ply >= rand_plies + 2 && quiet && !pos.in_check() && std::abs(sc) < 8000) {
                    bool keep = true;
                    if (std::abs(sc) >= 1000 && (rng() % 100) >= 30) keep = false;
                    if (keep) buf.push_back(pack_board(pos, white_sc, ply));
                }

                if (white_sc >= 1200) { w_streak++; b_streak = 0; d_streak = 0; }
                else if (white_sc <= -1200) { b_streak++; w_streak = 0; d_streak = 0; }
                else if (ply >= 70 && std::abs(white_sc) <= 15) { d_streak++; w_streak = 0; b_streak = 0; }
                else { w_streak = 0; b_streak = 0; d_streak = 0; }

                if (w_streak >= 5)  { result = 2; break; }
                if (b_streak >= 5)  { result = 0; break; }
                if (d_streak >= 10) { result = 1; break; }

                pos.make_move(bm);
                if (searcher->rep_len < 510) searcher->rep_keys[searcher->rep_len++] = pos.hash_key;
            }

            for (auto& s : buf) s.result = (uint8_t)result;
            if (!buf.empty()) {
                std::lock_guard<std::mutex> lk(file_mtx);
                out.write(reinterpret_cast<const char*>(buf.data()),
                          (std::streamsize)(buf.size() * sizeof(TrainSample)));
                total_samples.fetch_add(buf.size());
            }

            int done = games_finished.fetch_add(1) + 1;
            if (done % 20 == 0 || done == num_games) {
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                double sec = std::max(ms / 1000.0, 0.001);
                std::lock_guard<std::mutex> lk(file_mtx);
                std::cout << "[Datagen] Games: " << done << "/" << num_games
                          << " | Positions: " << total_samples.load()
                          << " | Speed: " << (int)(total_samples.load() / sec) << " pos/s\n" << std::flush;
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; t++) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    out.flush();
    out.close();
    return 0;
}
