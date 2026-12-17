#pragma once
// Reaper 2.0 GM-Killer Super-Opening Book:
// 90 Sound GM, Sharp Attacking, & Sound-Gambit lines (zero pawn-blundering traps) + external book file support.

#include "board.h"
#include <string>
#include <vector>

void init_book();
bool load_external_book(const std::string& path);
Move probe_book(const Board& b);
const std::vector<std::string>& get_opening_lines();
int verify_book_lines();
