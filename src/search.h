#pragma once
// Grandmaster Search: PVS, Lazy SMP, MultiPV, IIR, RFP, NMP, LMR, SEE, Triangular PV.

#include "board.h"
#include <atomic>
#include <cstdint>

extern std::atomic<bool> stop_search;

void init_search_tables();
void clear_search_state();
void set_game_history(const U64* hashes, int count);
void start_search(Board root_board, int max_depth, int64_t soft_ms, int64_t hard_ms, bool use_time);
