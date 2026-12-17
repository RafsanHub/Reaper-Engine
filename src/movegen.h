#pragma once
// Pseudo-legal move generation (all, captures-only, quiets-only), UCI move parser, and Perft validator.

#include "board.h"

void generate_moves(const Board& b, MoveList& list, bool captures_only = false);
void generate_quiets(const Board& b, MoveList& list);
Move parse_uci_move(const Board& b, const std::string& str);
U64 perft(const Board& b, int depth);
