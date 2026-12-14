#include "attacks.h"
#include "book.h"
#include "tt.h"
#include "search.h"
#include "uci.h"
#include <iostream>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    init_attacks();
    init_book();
    init_search_tables();
    tt.resize(options.hash_mb);

    uci_loop();
    return 0;
}
