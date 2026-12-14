#include "book.h"
#include "movegen.h"
#include <unordered_map>
#include <vector>
#include <sstream>
#include <chrono>

namespace {
std::unordered_map<U64, std::vector<Move>> book_map;

void add_line(const std::string& line) {
    Board b;
    b.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::istringstream iss(line);
    std::string mstr;
    while (iss >> mstr) {
        Move m = parse_uci_move(b, mstr);
        if (!m) break;
        auto& vec = book_map[b.hash_key];
        if (std::find(vec.begin(), vec.end(), m) == vec.end()) vec.push_back(m);
        b.make_move(m);
    }
}
} // namespace

void init_book() {
    book_map.clear();
    // Phase 1 Repertoire: zero-blunder classical defenses -> prepares Phase 2 midgame storm
    const char* lines[] = {
        // White solid e4 & d4 lines (Ruy Lopez, Italian, Anti-Sicilian, QGD, Slav, KID, English)
        "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8",
        "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8 b1d2",
        "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e3 e7e5 d4b3 f8e6 f2f3",
        "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6 c1g5 a7a6 b5a3",
        "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7",
        "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 e4e5 f6d7 f2f4 c7c5 g1f3 b8c6 c1e3",
        "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 f8e7 e2e3 e8g8 f1d3 c7c6",
        "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5 e2e3 e7e6 f1c4",
        "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6",
        "d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 b1c3 f8e7 c1f4 e8g8 e2e3",
        "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2",
        "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d4 e8g8 c2c4",
        // Black rock-solid counter-attacking defenses (Sicilian Kan/Najdorf, Petroff, Nimzo, QGD)
        "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6 b1c3 d8c7 f1e2 g8f6 e1g1",
        "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5 f1d3 f8e7 e1g1",
        "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5 e1g1",
        "d2d4 g8f6 c1f4 d7d5 e2e3 e7e6 g1f3 c7c5 c2c3 b8c6 b1d2 f8d6"
    };
    for (const char* line : lines) add_line(line);
}

Move probe_book(const Board& b) {
    if (!options.own_book || b.fullmove > 12) return 0;
    auto it = book_map.find(b.hash_key);
    if (it == book_map.end() || it->second.empty()) return 0;
    uint64_t seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    Move candidate = it->second[(seed ^ b.hash_key) % it->second.size()];
    Board test = b;
    return test.make_move(candidate) ? candidate : 0;
}
