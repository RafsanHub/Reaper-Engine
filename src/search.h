#pragma once
// Reaper 2.0 GM-Killer Search Engine Interface.

#include "board.h"
#include <atomic>

extern std::atomic<bool> stop_search;

void init_search_tables();
void clear_search_state();
void set_game_history(const U64* hashes, int count);
void start_search(Board root_board, int max_depth, int64_t soft_ms, int64_t hard_ms,
                  bool use_time, U64 node_limit = 0);
