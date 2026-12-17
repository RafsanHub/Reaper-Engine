#pragma once
// Reaper 2.0 GM-Killer — High-Depth Incremental-NNUE Self-Play Data Generator

#include <cstdint>
#include <string>

int run_datagen(int num_games, uint64_t nodes_per_move, int num_threads,
                const std::string& out_file, const std::string& nnue_file, uint64_t base_seed);
