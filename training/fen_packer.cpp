// Reaper 3.0 Ultra-Fast Quiet Position Packer (500,000+ FEN/sec)
// Reads TSV lines from stdin: <fen>\t<white_cp>\t<first_pv_move>
// Filters out in-check positions & tactical capture/promotion best moves, writes 40-byte TrainSample binary.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#pragma pack(push, 1)
struct TrainSample {
    uint8_t  board32[32];
    int16_t  score;
    uint8_t  stm;
    uint8_t  result;
    uint16_t ply;
    uint16_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(TrainSample) == 40, "TrainSample must be 40 bytes");

static inline int char_to_code(char c) {
    switch (c) {
        case 'P': return 1; case 'N': return 2; case 'B': return 3;
        case 'R': return 4; case 'Q': return 5; case 'K': return 6;
        case 'p': return 7; case 'n': return 8; case 'b': return 9;
        case 'r': return 10; case 'q': return 11; case 'k': return 12;
        default: return 0;
    }
}

static bool is_attacked(const uint8_t sqs[64], int ksq, bool by_white) {
    int kr = ksq >> 3, kf = ksq & 7;
    int pawn = by_white ? 1 : 7;
    int pr = by_white ? (kr - 1) : (kr + 1);
    if (pr >= 0 && pr < 8) {
        if (kf > 0 && sqs[pr * 8 + kf - 1] == pawn) return true;
        if (kf < 7 && sqs[pr * 8 + kf + 1] == pawn) return true;
    }
    static constexpr int kn_dr[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
    static constexpr int kn_df[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
    int knight = by_white ? 2 : 8;
    for (int i = 0; i < 8; i++) {
        int r = kr + kn_dr[i], f = kf + kn_df[i];
        if ((unsigned)r < 8 && (unsigned)f < 8 && sqs[r * 8 + f] == knight) return true;
    }
    int king = by_white ? 6 : 12;
    for (int dr = -1; dr <= 1; dr++) {
        for (int df = -1; df <= 1; df++) {
            if (!dr && !df) continue;
            int r = kr + dr, f = kf + df;
            if ((unsigned)r < 8 && (unsigned)f < 8 && sqs[r * 8 + f] == king) return true;
        }
    }
    int bishop = by_white ? 3 : 9, rook = by_white ? 4 : 10, queen = by_white ? 5 : 11;
    static constexpr int d_dr[4] = {1, 1,-1,-1}, d_df[4] = {1,-1, 1,-1};
    for (int d = 0; d < 4; d++) {
        int r = kr + d_dr[d], f = kf + d_df[d];
        while ((unsigned)r < 8 && (unsigned)f < 8) {
            uint8_t p = sqs[r * 8 + f];
            if (p) { if (p == bishop || p == queen) return true; break; }
            r += d_dr[d]; f += d_df[d];
        }
    }
    static constexpr int o_dr[4] = {1,-1, 0, 0}, o_df[4] = {0, 0, 1,-1};
    for (int d = 0; d < 4; d++) {
        int r = kr + o_dr[d], f = kf + o_df[d];
        while ((unsigned)r < 8 && (unsigned)f < 8) {
            uint8_t p = sqs[r * 8 + f];
            if (p) { if (p == rook || p == queen) return true; break; }
            r += o_dr[d]; f += o_df[d];
        }
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: fen_packer <output.bin> [max_abs_cp=3500]\n";
        return 1;
    }
    const char* out_path = argv[1];
    int max_cp = (argc >= 3) ? std::atoi(argv[2]) : 3500;

    FILE* fout = std::fopen(out_path, "ab");
    if (!fout) { std::perror("fopen"); return 1; }

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::vector<TrainSample> buf;
    buf.reserve(65536);

    uint64_t kept = 0, skipped = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t t1 = line.find('\t');
        if (t1 == std::string::npos) { skipped++; continue; }
        size_t t2 = line.find('\t', t1 + 1);

        int white_cp = std::atoi(line.c_str() + t1 + 1);
        if (white_cp > max_cp || white_cp < -max_cp) { skipped++; continue; }

        // Parse FEN piece placement & side-to-move
        uint8_t sqs[64];
        std::memset(sqs, 0, sizeof(sqs));
        int rank = 7, file = 0, wk = -1, bk = -1, pcs = 0;
        size_t i = 0;
        bool bad = false;
        while (i < t1 && line[i] != ' ') {
            char c = line[i++];
            if (c == '/') { rank--; file = 0; }
            else if (c >= '1' && c <= '8') { file += (c - '0'); }
            else {
                int code = char_to_code(c);
                if (!code || rank < 0 || file >= 8) { bad = true; break; }
                int sq = rank * 8 + file;
                sqs[sq] = (uint8_t)code;
                if (code == 6) wk = sq;
                else if (code == 12) bk = sq;
                pcs++;
                file++;
            }
        }
        if (bad || wk < 0 || bk < 0 || pcs < 4) { skipped++; continue; }
        while (i < t1 && line[i] == ' ') i++;
        if (i >= t1) { skipped++; continue; }
        uint8_t stm = (line[i] == 'b') ? 1 : 0;

        // Filter out in-check positions (pure quiet static eval!)
        int my_k = (stm == 0) ? wk : bk;
        if (is_attacked(sqs, my_k, stm == 1)) { skipped++; continue; }

        // Filter out tactical capture/promotion best moves if first PV move is provided
        if (t2 != std::string::npos && t2 + 4 < line.size()) {
            const char* mv = line.c_str() + t2 + 1;
            size_t mlen = 0;
            while (t2 + 1 + mlen < line.size() && mv[mlen] != ' ' && mv[mlen] != '\r' && mv[mlen] != '\n') mlen++;
            if (mlen == 5) { skipped++; continue; } // Promotion -> tactical
            if (mlen == 4) {
                int ff = mv[0] - 'a', fr = mv[1] - '1', tf = mv[2] - 'a', tr = mv[3] - '1';
                if ((unsigned)ff < 8 && (unsigned)fr < 8 && (unsigned)tf < 8 && (unsigned)tr < 8) {
                    int fsq = fr * 8 + ff, tsq = tr * 8 + tf;
                    if (sqs[tsq] != 0) { skipped++; continue; } // Capture -> tactical
                    // En-passant capture (pawn moves diagonally to empty square)
                    if ((sqs[fsq] == 1 || sqs[fsq] == 7) && ff != tf) { skipped++; continue; }
                }
            }
        }

        TrainSample s{};
        for (int sq = 0; sq < 64; sq += 2) {
            s.board32[sq >> 1] = (uint8_t)(sqs[sq] | (sqs[sq + 1] << 4));
        }
        s.score = (int16_t)std::clamp(white_cp, -30000, 30000);
        s.stm = stm;
        s.result = 1;
        s.ply = 20;
        s.reserved = 0;
        buf.push_back(s);
        kept++;

        if (buf.size() >= 65536) {
            std::fwrite(buf.data(), sizeof(TrainSample), buf.size(), fout);
            buf.clear();
        }
    }
    if (!buf.empty()) std::fwrite(buf.data(), sizeof(TrainSample), buf.size(), fout);
    std::fclose(fout);
    std::cout << "KEPT=" << kept << " SKIPPED=" << skipped << "\n";
    return 0;
}
