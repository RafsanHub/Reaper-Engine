#include "attacks.h"
#include "book.h"
#include "tt.h"
#include "search.h"
#include "uci.h"
#include "nnue.h"
#include "datagen.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    init_attacks();
    init_book();
    init_search_tables();

    if (argc >= 2 && std::string(argv[1]) == "datagen") {
        int games         = (argc >= 3) ? std::atoi(argv[2]) : 80;
        uint64_t nodes    = (argc >= 4) ? std::strtoull(argv[3], nullptr, 10) : 10000;
        int threads       = (argc >= 5) ? std::atoi(argv[4]) : 4;
        std::string outf  = (argc >= 6) ? argv[5] : "reaper_data.bin";
        std::string rnue  = (argc >= 7) ? argv[6] : "reaper.rnue";
        uint64_t seed     = (argc >= 8) ? std::strtoull(argv[7], nullptr, 10)
                                        : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        return run_datagen(games, nodes, threads, outf, rnue, seed);
    }

    // Priority 1: Load external reaper.rnue next to binary (training / hot-swap)
    // Priority 2: Load embedded NNUE baked inside binary/Android APK
    if (NNUE::load_network(options.eval_file) || NNUE::load_embedded()) {
        options.use_nnue = true;
    }

    tt.resize(options.hash_mb);
    uci_loop();
    return 0;
}
