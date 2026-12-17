#include "uci.h"
#include "types.h"
#include "board.h"
#include "movegen.h"
#include "book.h"
#include "tt.h"
#include "search.h"
#include "nnue.h"
#include "eval.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

EngineOptions options;

static std::string to_lower_str(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static bool parse_bool(const std::string& val) {
    std::string lv = to_lower_str(val);
    return (lv == "true" || lv == "1" || lv == "on" || lv == "yes");
}

static void handle_setoption(std::istringstream& iss) {
    std::string token, name, val;
    bool reading_name = false, reading_val = false;
    while (iss >> token) {
        if (token == "name")       { reading_name = true; reading_val = false; continue; }
        else if (token == "value") { reading_name = false; reading_val = true; continue; }
        if (reading_name) { if (!name.empty()) name += ' '; name += token; }
        else if (reading_val) { if (!val.empty()) val += ' '; val += token; }
    }

    std::string lname = to_lower_str(name);

    if (lname == "hash" && !val.empty()) {
        options.hash_mb = std::clamp(std::stoi(val), 1, 4096);
        tt.resize(options.hash_mb);
    } else if (lname == "threads" && !val.empty()) {
        options.threads = std::clamp(std::stoi(val), 1, 64);
    } else if (lname == "multipv" && !val.empty()) {
        options.multi_pv = std::clamp(std::stoi(val), 1, 10);
    } else if (lname == "move overhead" && !val.empty()) {
        options.move_overhead = std::clamp(std::stoi(val), 0, 5000);
    } else if (lname == "aggression" && !val.empty()) {
        options.aggression = std::clamp(std::stoi(val), 50, 200);
    } else if (lname == "contempt" && !val.empty()) {
        options.contempt = std::clamp(std::stoi(val), -100, 100);
    } else if (lname == "ownbook" && !val.empty()) {
        options.own_book = parse_bool(val);
    } else if (lname == "gambitbook" && !val.empty()) {
        bool nb = parse_bool(val);
        if (nb != options.gambit_book) {
            options.gambit_book = nb;
            init_book();
        }
    } else if (lname == "bookvariety" && !val.empty()) {
        options.book_variety = std::clamp(std::stoi(val), 0, 100);
    } else if (lname == "bookfile" && !val.empty()) {
        options.book_file = val;
        load_external_book(options.book_file);
    } else if ((lname == "use nnue" || lname == "usennue") && !val.empty()) {
        options.use_nnue = parse_bool(val);
        if (options.use_nnue && !NNUE::loaded) {
            if (!NNUE::load_network(options.eval_file)) NNUE::load_embedded();
        }
    } else if (lname == "evalfile" && !val.empty()) {
        options.eval_file = val;
        if (NNUE::load_network(options.eval_file)) {
            options.use_nnue = true;
        } else if (!NNUE::loaded && NNUE::load_embedded()) {
            options.use_nnue = true;
        }
    } else if (lname == "clear hash") {
        tt.clear();
    }
}

void uci_loop() {
    Board board;
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::vector<U64> game_hashes = { board.hash_key };
    set_game_history(game_hashes.data(), 1);

    std::thread search_thread;
    auto join_search = [&]() {
        stop_search.store(true);
        if (search_thread.joinable()) search_thread.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "uci") {
            std::cout << "id name Reaper 3.0 Apex\n"
                      << "id author MD Siddique Ali\n"
                      << "option name Hash type spin default 64 min 1 max 4096\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "option name MultiPV type spin default 1 min 1 max 10\n"
                      << "option name Move Overhead type spin default 20 min 0 max 5000\n"
                      << "option name Use NNUE type check default true\n"
                      << "option name EvalFile type string default reaper.rnue\n"
                      << "option name Aggression type spin default 100 min 50 max 200\n"
                      << "option name Contempt type spin default 0 min -100 max 100\n"
                      << "option name OwnBook type check default true\n"
                      << "option name GambitBook type check default false\n"
                      << "option name BookVariety type spin default 70 min 0 max 100\n"
                      << "option name BookFile type string default reaper_book.txt\n"
                      << "option name Clear Hash type button\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            join_search();
            handle_setoption(iss);
        } else if (cmd == "ucinewgame") {
            join_search();
            clear_search_state();
        } else if (cmd == "position") {
            join_search();
            std::string token;
            iss >> token;
            if (token == "startpos") {
                board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
                iss >> token;
            } else if (token == "fen") {
                std::string fen;
                while (iss >> token && token != "moves") { if (!fen.empty()) fen += ' '; fen += token; }
                board.parse_fen(fen);
            }
            game_hashes.assign(1, board.hash_key);
            if (token == "moves") {
                std::string mstr;
                while (iss >> mstr) {
                    Move m = parse_uci_move(board, mstr);
                    if (m) { board.make_move(m); game_hashes.push_back(board.hash_key); }
                }
            }
            set_game_history(game_hashes.data(), (int)game_hashes.size());
        } else if (cmd == "go") {
            join_search();
            int wtime = -1, btime = -1, winc = 0, binc = 0, mtg = 28, movetime = -1, depth = 64;
            U64 node_limit = 0;
            bool infinite = false;
            std::string token;
            while (iss >> token) {
                if      (token == "wtime")     iss >> wtime;
                else if (token == "btime")     iss >> btime;
                else if (token == "winc")      iss >> winc;
                else if (token == "binc")      iss >> binc;
                else if (token == "movestogo") iss >> mtg;
                else if (token == "movetime")  iss >> movetime;
                else if (token == "depth")     iss >> depth;
                else if (token == "nodes")     iss >> node_limit;
                else if (token == "infinite")  infinite = true;
            }

            int64_t soft_ms = -1, hard_ms = -1;
            bool use_time = false;
            bool fixed_movetime = false;
            if (!infinite) {
                if (movetime > 0) {
                    hard_ms = soft_ms = std::max(10, movetime - options.move_overhead);
                    use_time = true;
                    fixed_movetime = true;
                } else {
                    int my_t = (board.side == WHITE) ? wtime : btime;
                    int my_i = (board.side == WHITE) ? winc  : binc;
                    if (my_t > 0) {
                        int64_t usable = std::max<int64_t>(10, my_t - options.move_overhead);
                        int64_t base   = usable / std::max(1, mtg) + (my_i * 3) / 4;
                        soft_ms = std::clamp<int64_t>(base * 68 / 100, 10, std::max<int64_t>(10, usable / 3));
                        hard_ms = std::clamp<int64_t>(base * 22 / 10, soft_ms, std::max<int64_t>(12, usable * 3 / 4));
                        use_time = true;
                    }
                }
            }
            Board search_board = board;
            search_thread = std::thread(start_search, search_board, depth, soft_ms, hard_ms, use_time, node_limit, fixed_movetime);
        } else if (cmd == "stop") {
            join_search();
        } else if (cmd == "d") {
            board.print_board();
            std::cout << "FEN: " << board.to_fen() << std::endl;
        } else if (cmd == "eval") {
            const char* mode = (options.use_nnue && NNUE::loaded)
                             ? (NNUE::net_version == 3 ? "NNUE-V3" : (NNUE::net_version == 2 ? "NNUE-V2" : "NNUE-V1"))
                             : "HCE";
            std::cout << "eval = " << evaluate(board) << " cp (" << mode << ")" << std::endl;
        } else if (cmd == "booktest") {
            int bad = verify_book_lines();
            std::cout << "Book lines: " << get_opening_lines().size()
                      << " | Invalid: " << bad << std::endl;
        } else if (cmd == "perft") {
            join_search();
            int d = 5; iss >> d;
            auto t0 = std::chrono::steady_clock::now();
            U64 res = perft(board, d);
            int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
            std::cout << "Perft(" << d << "): " << res << " nodes (" << ms << " ms, "
                      << (res * 1000ULL / ms) << " nps)" << std::endl;
        } else if (cmd == "bench") {
            join_search();
            bool prev_book = options.own_book;
            options.own_book = false;
            Board b;
            b.parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
            U64 h = b.hash_key;
            set_game_history(&h, 1);
            start_search(b, 12, -1, -1, false, 0, false);
            options.own_book = prev_book;
        } else if (cmd == "quit") {
            join_search();
            break;
        }
    }
    join_search();
}
