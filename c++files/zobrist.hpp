#pragma once
#include <cstdint>
#include <vector>

struct TTEntry {
    uint64_t key = 0;
    int8_t depth = -1;
    uint8_t flag = 0;
    int score = 0;
    int best_move = 0;
};

struct Zobrist {
    uint64_t pieces[13][128];
    uint64_t castle[16];
    uint64_t ep[128];
    uint64_t side;

    void init() {
        uint64_t s = 0x9E3779B97F4A7C15ULL;
        auto rnd = [&]() {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            return s;
        };
        for (int p = 0; p < 13; p++)
            for (int sq = 0; sq < 128; sq++) pieces[p][sq] = rnd();
        for (int c = 0; c < 16; c++) castle[c] = rnd();
        for (int sq = 0; sq < 128; sq++) ep[sq] = rnd();
        side = rnd();
    }
} zobrist;
