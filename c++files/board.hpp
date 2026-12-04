#pragma once
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>

using namespace std;

const int DEFAULT_TIME_MS = 100;
const int MAX_DEPTH = 24;
const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 256;

const int PIECE_VAL[13] = {0, 100, 320, 330, 500, 900, 20000, -100, -320, -330, -500, -900, -20000};
const int KNIGHT_DIRS[8] = {-33, -31, -18, -14, 14, 18, 31, 33};
const int BISHOP_DIRS[4] = {-17, -15, 15, 17};
const int ROOK_DIRS[4] = {-16, -1, 1, 16};
const int KING_DIRS[8] = {-17, -16, -15, -1, 1, 15, 16, 17};

struct NNUE {
    int16_t w1[INPUT_SIZE][HIDDEN_SIZE];
    int16_t b1[HIDDEN_SIZE];
    int16_t w2[HIDDEN_SIZE * 2];
    int32_t b2 = 0;

    void load() {
        ifstream f("custom_net.nnue", ios::binary);
        if (f.good()) {
            f.read((char*)w1, sizeof(w1));
            f.read((char*)b1, sizeof(b1));
            f.read((char*)w2, sizeof(w2));
            f.read((char*)&b2, sizeof(b2));
            if (f.gcount() == sizeof(b2)) return;
        }
        memset(w1, 0, sizeof(w1));
        memset(b1, 0, sizeof(b1));
        memset(w2, 0, sizeof(w2));
        int base[12] = {100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0};
        for (int p = 0; p < 12; p++) {
            for (int sq = 0; sq < 64; sq++) {
                w1[p * 64 + sq][p % HIDDEN_SIZE] = base[p] > 0 ? 64 : -64;
                w2[p % HIDDEN_SIZE] = abs(base[p]) / 2;
                w2[HIDDEN_SIZE + (p % HIDDEN_SIZE)] = -abs(base[p]) / 2;
            }
        }
    }
} nnue;

struct Move {
    int from, to;
    uint8_t promo, flags;
    int score;
};

struct Undo {
    uint8_t cap, castle;
    int ep, wk, bk;
};

struct Board {
    uint8_t sq[128];
    int side = 0, ep = -1, wk = 0x74, bk = 0x04, ply = 0;
    uint8_t castle = 15;
    int16_t acc[64][2][HIDDEN_SIZE];
    uint64_t nodes = 0;
    bool stop = false;
    chrono::steady_clock::time_point t_start;

    int feat_idx(uint8_t p, int s64, int persp) {
        int idx = p - 1;
        if (persp == 1) { idx = idx < 6 ? idx + 6 : idx - 6; s64 ^= 56; }
        return idx * 64 + s64;
    }

    void add_feat(int pl, uint8_t p, int s64) {
        if (!p) return;
        int iw = feat_idx(p, s64, 0), ib = feat_idx(p, s64, 1);
        for (int i = 0; i < HIDDEN_SIZE; i++) {
            acc[pl][0][i] += nnue.w1[iw][i];
            acc[pl][1][i] += nnue.w1[ib][i];
        }
    }

    void sub_feat(int pl, uint8_t p, int s64) {
        if (!p) return;
        int iw = feat_idx(p, s64, 0), ib = feat_idx(p, s64, 1);
        for (int i = 0; i < HIDDEN_SIZE; i++) {
            acc[pl][0][i] -= nnue.w1[iw][i];
            acc[pl][1][i] -= nnue.w1[ib][i];
        }
    }

    void init() {
        memset(sq, 0, sizeof(sq));
        uint8_t bw[8] = {4, 2, 3, 5, 6, 3, 2, 4};
        uint8_t bb[8] = {10, 8, 9, 11, 12, 9, 8, 10};
        for (int i = 0; i < 8; i++) {
            sq[i] = bb[i]; sq[0x10 + i] = 7;
            sq[0x60 + i] = 1; sq[0x70 + i] = bw[i];
        }
        side = 0; castle = 15; ep = -1; wk = 0x74; bk = 0x04; ply = 0;
        memcpy(acc[0][0], nnue.b1, sizeof(nnue.b1));
        memcpy(acc[0][1], nnue.b1, sizeof(nnue.b1));
        for (int r = 0; r < 8; r++)
            for (int f = 0; f < 8; f++)
                if (sq[(r << 4) | f]) add_feat(0, sq[(r << 4) | f], (r << 3) | f);
    }

    int eval() {
        int32_t sum = nnue.b2;
        int us = side, them = side ^ 1;
        for (int i = 0; i < HIDDEN_SIZE; i++) {
            int au = max(0, min(127, (int)acc[ply][us][i]));
            int at = max(0, min(127, (int)acc[ply][them][i]));
            sum += au * nnue.w2[i] + at * nnue.w2[HIDDEN_SIZE + i];
        }
        return sum / 64;
    }

    bool attacked(int s, int by) {
        if (by == 0) {
            if (!((s + 15) & 0x88) && sq[s + 15] == 1) return true;
            if (!((s + 17) & 0x88) && sq[s + 17] == 1) return true;
        } else {
            if (!((s - 15) & 0x88) && sq[s - 15] == 7) return true;
            if (!((s - 17) & 0x88) && sq[s - 17] == 7) return true;
        }
        uint8_t ek = by == 0 ? 2 : 8, eking = by == 0 ? 6 : 12;
        for (int d : KNIGHT_DIRS) if (!((s + d) & 0x88) && sq[s + d] == ek) return true;
        for (int d : KING_DIRS) if (!((s + d) & 0x88) && sq[s + d] == eking) return true;
        uint8_t eb = by == 0 ? 3 : 9, er = by == 0 ? 4 : 10, eq = by == 0 ? 5 : 11;
        for (int d : BISHOP_DIRS) {
            for (int to = s + d; !(to & 0x88); to += d) {
                if (sq[to]) { if (sq[to] == eb || sq[to] == eq) return true; break; }
            }
        }
        for (int d : ROOK_DIRS) {
            for (int to = s + d; !(to & 0x88); to += d) {
                if (sq[to]) { if (sq[to] == er || sq[to] == eq) return true; break; }
            }
        }
        return false;
    }

    Undo make(Move m) {
        Undo u = {sq[m.to], castle, ep, wk, bk};
        uint8_t mv = sq[m.from], pl = m.promo ? m.promo : mv;
        memcpy(acc[ply + 1], acc[ply], sizeof(acc[0]));
        ply++;
        sub_feat(ply, mv, ((m.from >> 4) << 3) | (m.from & 7));
        if (u.cap) sub_feat(ply, u.cap, ((m.to >> 4) << 3) | (m.to & 7));
        add_feat(ply, pl, ((m.to >> 4) << 3) | (m.to & 7));
        sq[m.to] = pl; sq[m.from] = 0;
        if (mv == 6) wk = m.to; else if (mv == 12) bk = m.to;
        if (m.flags == 2) {
            int cs = side == 0 ? m.to + 16 : m.to - 16;
            sub_feat(ply, sq[cs], ((cs >> 4) << 3) | (cs & 7));
            sq[cs] = 0;
        } else if (m.flags == 1) {
            if (m.to == 0x76) { sq[0x75] = 4; sq[0x77] = 0; sub_feat(ply, 4, 63); add_feat(ply, 4, 61); }
            else if (m.to == 0x72) { sq[0x73] = 4; sq[0x70] = 0; sub_feat(ply, 4, 56); add_feat(ply, 4, 59); }
            else if (m.to == 0x06) { sq[0x05] = 10; sq[0x07] = 0; sub_feat(ply, 10, 7); add_feat(ply, 10, 5); }
            else if (m.to == 0x02) { sq[0x03] = 10; sq[0x00] = 0; sub_feat(ply, 10, 0); add_feat(ply, 10, 3); }
        }
        ep = (m.flags == 3) ? (side == 0 ? m.from - 16 : m.from + 16) : -1;
        if (m.from == 0x74) castle &= ~3; if (m.from == 0x04) castle &= ~12;
        if (m.from == 0x77 || m.to == 0x77) castle &= ~1;
        if (m.from == 0x70 || m.to == 0x70) castle &= ~2;
        if (m.from == 0x07 || m.to == 0x07) castle &= ~4;
        if (m.from == 0x00 || m.to == 0x00) castle &= ~8;
        side ^= 1;
        return u;
    }

    void unmake(Move m, Undo u) {
        ply--; side ^= 1; castle = u.castle; ep = u.ep; wk = u.wk; bk = u.bk;
        sq[m.from] = m.promo ? (side == 0 ? 1 : 7) : sq[m.to];
        sq[m.to] = u.cap;
        if (m.flags == 2) sq[side == 0 ? m.to + 16 : m.to - 16] = side == 0 ? 7 : 1;
        else if (m.flags == 1) {
            if (m.to == 0x76) { sq[0x77] = 4; sq[0x75] = 0; }
            else if (m.to == 0x72) { sq[0x70] = 4; sq[0x73] = 0; }
            else if (m.to == 0x06) { sq[0x07] = 10; sq[0x05] = 0; }
            else if (m.to == 0x02) { sq[0x00] = 10; sq[0x03] = 0; }
        }
    }
};
