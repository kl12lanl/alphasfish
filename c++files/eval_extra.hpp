#pragma once
#include "board.hpp"
#include <vector>
#include <sstream>

// Расширенная позиционная и эндшпильная корректировка поверх нейросети NNUE
inline int eval_hybrid_bonus(const Board& b) {
    int bonus = 0;
    int w_mat = 0, b_mat = 0;
    int w_pawns[8] = {0}, b_pawns[8] = {0};

    for (int r = 0; r < 8; r++) {
        for (int f = 0; f < 8; f++) {
            uint8_t p = b.sq[(r << 4) | f];
            if (!p) continue;
            if (p == 1) {
                w_pawns[f]++;
                // Бонус за продвинутую проходную пешку
                if (r <= 3) bonus += (4 - r) * 18;
            } else if (p == 7) {
                b_pawns[f]++;
                if (r >= 4) bonus -= (r - 3) * 18;
            } else if (p >= 2 && p <= 5) {
                w_mat += PIECE_VAL[p];
            } else if (p >= 8 && p <= 11) {
                b_mat += abs(PIECE_VAL[p]);
            }
        }
    }

    // Штраф за сдвоенные и изолированные пешки
    for (int f = 0; f < 8; f++) {
        if (w_pawns[f] > 1) bonus -= (w_pawns[f] - 1) * 15;
        if (b_pawns[f] > 1) bonus += (b_pawns[f] - 1) * 15;

        bool w_iso = (f == 0 || w_pawns[f - 1] == 0) && (f == 7 || w_pawns[f + 1] == 0);
        bool b_iso = (f == 0 || b_pawns[f - 1] == 0) && (f == 7 || b_pawns[f + 1] == 0);
        if (w_pawns[f] > 0 && w_iso) bonus -= 12;
        if (b_pawns[f] > 0 && b_iso) bonus += 12;
    }

    // Эндшпильное оттеснение одинокого короля к краю доски при большом перевесе
    int wk_r = b.wk >> 4, wk_f = b.wk & 7;
    int bk_r = b.bk >> 4, bk_f = b.bk & 7;
    int dist_kings = abs(wk_r - bk_r) + abs(wk_f - bk_f);

    if (b_mat == 0 && w_mat >= 500) {
        int bk_center = abs(3 - bk_r) + abs(3 - bk_f);
        bonus += bk_center * 20 + (14 - dist_kings) * 10;
    } else if (w_mat == 0 && b_mat >= 500) {
        int wk_center = abs(3 - wk_r) + abs(3 - wk_f);
        bonus -= wk_center * 20 + (14 - dist_kings) * 10;
    }

    return b.side == 0 ? bonus : -bonus;
}

// Адаптивный расчет времени на ход для C++ (поддерживает wtime/btime/winc/binc/movetime)
inline int parse_cpp_time(const string& line, int side) {
    stringstream ss(line);
    string tok;
    int wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
    while (ss >> tok) {
        if (tok == "wtime") ss >> wtime;
        else if (tok == "btime") ss >> btime;
        else if (tok == "winc") ss >> winc;
        else if (tok == "binc") ss >> binc;
        else if (tok == "movetime") ss >> movetime;
    }
    if (movetime > 0) return max(20, movetime);
    int my_t = (side == 0) ? wtime : btime;
    int my_inc = (side == 0) ? winc : binc;
    if (my_t > 0) {
        int alloc = (my_t / 25) + (my_inc * 3 / 4);
        return max(50, min(alloc, max(50, my_t / 2)));
    }
    return DEFAULT_TIME_MS;
}
