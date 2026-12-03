#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>

using namespace std;

// === НАСТРОЙКИ ===
const int TIME_LIMIT_MS = 1000;          // 1 секунда на ход
const int MAX_DEPTH = 20;
const string NNUE_FILE = "custom_net.nnue"; // Имя файла нейросети
// =================

enum Piece { EMPTY = 0, wP, wN, wB, wR, wQ, wK, bP, bN, bB, bR, bQ, bK };
enum Castling { WK = 1, WQ = 2, BK = 4, BQ = 8 };

const int PIECE_VAL[13] = {
    0, 100, 320, 330, 500, 900, 20000,
    -100, -320, -330, -500, -900, -20000
};

// === АРХИТЕКТУРА НЕЙРОСЕТИ NNUE (768 -> 256 -> 1) ===
const int INPUT_SIZE = 768;  // 12 фигур * 64 клетки
const int HIDDEN_SIZE = 256; // Размер скрытого слоя (аккумулятора)

struct NNUEWeights {
    int16_t feature_weights[INPUT_SIZE][HIDDEN_SIZE];
    int16_t feature_bias[HIDDEN_SIZE];
    int16_t output_weights[HIDDEN_SIZE * 2];
    int32_t output_bias;
} nnue;

// Аккумулятор хранит состояние нейронов для белых [0] и черных [1]
struct Accumulator {
    int16_t v[2][HIDDEN_SIZE];
};

Accumulator acc_stack[64]; // Стек аккумуляторов для мгновенного отката ходов
int ply = 0;

// Индекс признака (0..767) для стороны perspective (0 = белые, 1 = черные)
inline int get_feature_idx(int piece, int sq64, int perspective) {
    int p_idx = piece - 1; // 0..11
    if (perspective == 1) {
        // Инвертируем цвет фигуры и отражаем доску по вертикали для черных
        p_idx = (p_idx < 6) ? (p_idx + 6) : (p_idx - 6);
        sq64 ^= 56;
    }
    return p_idx * 64 + sq64;
}

// Загрузка весов из файла .nnue или инициализация базовыми шахматными знаниями
void init_nnue() {
    ifstream file(NNUE_FILE, ios::binary);
    if (file.is_open()) {
        file.read(reinterpret_cast<char*>(&nnue), sizeof(NNUEWeights));
        file.close();
        return;
    }

    // Если внешнего файла .nnue нет — формируем встроенные базовые веса
    memset(&nnue, 0, sizeof(NNUEWeights));
    const int base_vals[12] = {100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0};
    for (int p = 0; p < 12; p++) {
        for (int sq = 0; sq < 64; sq++) {
            int feat = p * 64 + sq;
            int rank = 7 - (sq >> 3);
            int file_idx = sq & 7;
            // Бонус за центр и продвижение пешек вшиваем в первые нейроны
            int pos_bonus = (3 - abs(3 - file_idx)) * 4 + ((p == 0) ? rank * 5 : 0);
            int total = base_vals[p] + (p < 6 ? pos_bonus : -pos_bonus);
            
            // Распределяем сигнал по нейронам скрытого слоя
            nnue.feature_weights[feat][p % HIDDEN_SIZE] = (int16_t)(total > 0 ? 64 : -64);
            nnue.output_weights[p % HIDDEN_SIZE] = (int16_t)(abs(total) / 2);
            nnue.output_weights[HIDDEN_SIZE + (p % HIDDEN_SIZE)] = (int16_t)(-abs(total) / 2);
        }
    }
}

// Добавление/удаление фигуры в аккумуляторе (инкрементальное обновление)
inline void nnue_add_feature(Accumulator& acc, int piece, int sq64) {
    if (piece == EMPTY) return;
    int idx_w = get_feature_idx(piece, sq64, 0);
    int idx_b = get_feature_idx(piece, sq64, 1);
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        acc.v[0][i] += nnue.feature_weights[idx_w][i];
        acc.v[1][i] += nnue.feature_weights[idx_b][i];
    }
}

inline void nnue_sub_feature(Accumulator& acc, int piece, int sq64) {
    if (piece == EMPTY) return;
    int idx_w = get_feature_idx(piece, sq64, 0);
    int idx_b = get_feature_idx(piece, sq64, 1);
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        acc.v[0][i] -= nnue.feature_weights[idx_w][i];
        acc.v[1][i] -= nnue.feature_weights[idx_b][i];
    }
}

// Прямой проход выходного слоя нейросети (Forward Pass)
inline int evaluate_nnue(int side_to_move) {
    const Accumulator& acc = acc_stack[ply];
    int32_t sum = nnue.output_bias;
    int us = side_to_move;
    int them = side_to_move ^ 1;

    for (int i = 0; i < HIDDEN_SIZE; i++) {
        // Clipped ReLU: clamp(x, 0, 127)
        int16_t a_us = max<int16_t>(0, min<int16_t>(127, acc.v[us][i]));
        int16_t a_them = max<int16_t>(0, min<int16_t>(127, acc.v[them][i]));
        sum += a_us * nnue.output_weights[i];
        sum += a_them * nnue.output_weights[HIDDEN_SIZE + i];
    }
    return sum / 64; // Масштабируем в сантипешки
}
// ===================================================

struct Move {
    int from, to, promo, flags, score;
};

struct MoveList {
    Move moves[256];
    int count = 0;
    inline void add(int f, int t, int pr, int fl, int sc) {
        moves[count++] = {f, t, pr, fl, sc};
    }
};

struct UndoState {
    int captured, castle_rights, ep_square, wk_sq, bk_sq;
};

int board[128];
int side = 0;
int castle_rights = 15;
int ep_square = -1;
int wk_sq = 0x74, bk_sq = 0x04;
uint64_t nodes = 0;
bool stop_search = false;
int castle_mask[128];
chrono::high_resolution_clock::time_point start_time;

const int KNIGHT_DIRS[8] = {-33, -31, -18, -14, 14, 18, 31, 33};
const int BISHOP_DIRS[4] = {-17, -15, 15, 17};
const int ROOK_DIRS[4]   = {-16, -1, 1, 16};
const int KING_DIRS[8]   = {-17, -16, -15, -1, 1, 15, 16, 17};

inline bool is_white(int p) { return p >= wP && p <= wK; }
inline bool is_black(int p) { return p >= bP && p <= bK; }
inline int to_sq64(int sq128) { return ((sq128 >> 4) << 3) | (sq128 & 7); }

// Полный пересчет аккумулятора с нуля (вызывается только при расстановке доски)
void refresh_accumulator() {
    ply = 0;
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        acc_stack[0].v[0][i] = nnue.feature_bias[i];
        acc_stack[0].v[1][i] = nnue.feature_bias[i];
    }
    for (int r = 0; r < 8; r++) {
        for (int f = 0; f < 8; f++) {
            int sq = (r << 4) | f;
            if (board[sq] != EMPTY) {
                nnue_add_feature(acc_stack[0], board[sq], (r << 3) | f);
            }
        }
    }
}

void init_board() {
    for (int i = 0; i < 128; i++) { board[i] = EMPTY; castle_mask[i] = 15; }
    castle_mask[0x70] &= ~WQ; castle_mask[0x77] &= ~WK; castle_mask[0x74] &= ~(WK | WQ);
    castle_mask[0x00] &= ~BQ; castle_mask[0x07] &= ~BK; castle_mask[0x04] &= ~(BK | BQ);
    int back_w[8] = {wR, wN, wB, wQ, wK, wB, wN, wR};
    int back_b[8] = {bR, bN, bB, bQ, bK, bB, bN, bR};
    for (int i = 0; i < 8; i++) {
        board[0x00 + i] = back_b[i];
        board[0x10 + i] = bP;
        board[0x60 + i] = wP;
        board[0x70 + i] = back_w[i];
    }
    side = 0; castle_rights = 15; ep_square = -1;
    wk_sq = 0x74; bk_sq = 0x04;
    refresh_accumulator();
}

inline bool is_square_attacked(int sq, int by_side) {
    if (by_side == 0) {
        if (!((sq + 15) & 0x88) && board[sq + 15] == wP) return true;
        if (!((sq + 17) & 0x88) && board[sq + 17] == wP) return true;
    } else {
        if (!((sq - 15) & 0x88) && board[sq - 15] == bP) return true;
        if (!((sq - 17) & 0x88) && board[sq - 17] == bP) return true;
    }
    int enemy_knight = (by_side == 0) ? wN : bN;
    for (int i = 0; i < 8; i++) {
        int to = sq + KNIGHT_DIRS[i];
        if (!(to & 0x88) && board[to] == enemy_knight) return true;
    }
    int enemy_king = (by_side == 0) ? wK : bK;
    for (int i = 0; i < 8; i++) {
        int to = sq + KING_DIRS[i];
        if (!(to & 0x88) && board[to] == enemy_king) return true;
    }
    int enemy_bishop = (by_side == 0) ? wB : bB;
    int enemy_queen  = (by_side == 0) ? wQ : bQ;
    for (int i = 0; i < 4; i++) {
        int d = BISHOP_DIRS[i];
        for (int to = sq + d; !(to & 0x88); to += d) {
            int p = board[to];
            if (p != EMPTY) { if (p == enemy_bishop || p == enemy_queen) return true; break; }
        }
    }
    int enemy_rook = (by_side == 0) ? wR : bR;
    for (int i = 0; i < 4; i++) {
        int d = ROOK_DIRS[i];
        for (int to = sq + d; !(to & 0x88); to += d) {
            int p = board[to];
            if (p != EMPTY) { if (p == enemy_rook || p == enemy_queen) return true; break; }
        }
    }
    return false;
}

inline bool in_check(int check_side) {
    return is_square_attacked((check_side == 0) ? wk_sq : bk_sq, check_side ^ 1);
}

inline UndoState make_move(const Move& m) {
    UndoState u = {board[m.to], castle_rights, ep_square, wk_sq, bk_sq};
    int moved = board[m.from];
    int placed = m.promo ? m.promo : moved;

    // Копируем аккумулятор на следующий уровень глубины и инкрементально обновляем
    acc_stack[ply + 1] = acc_stack[ply];
    ply++;
    nnue_sub_feature(acc_stack[ply], moved, to_sq64(m.from));
    if (u.captured != EMPTY) nnue_sub_feature(acc_stack[ply], u.captured, to_sq64(m.to));
    nnue_add_feature(acc_stack[ply], placed, to_sq64(m.to));

    board[m.to] = placed;
    board[m.from] = EMPTY;

    if (moved == wK) wk_sq = m.to;
    else if (moved == bK) bk_sq = m.to;

    if (m.flags == 2) {
        int cap_sq = (side == 0) ? (m.to + 16) : (m.to - 16);
        nnue_sub_feature(acc_stack[ply], board[cap_sq], to_sq64(cap_sq));
        board[cap_sq] = EMPTY;
    }
    if (m.flags == 1) {
        if (m.to == 0x76) {
            board[0x75] = wR; board[0x77] = EMPTY;
            nnue_sub_feature(acc_stack[ply], wR, to_sq64(0x77));
            nnue_add_feature(acc_stack[ply], wR, to_sq64(0x75));
        } else if (m.to == 0x72) {
            board[0x73] = wR; board[0x70] = EMPTY;
            nnue_sub_feature(acc_stack[ply], wR, to_sq64(0x70));
            nnue_add_feature(acc_stack[ply], wR, to_sq64(0x73));
        } else if (m.to == 0x06) {
            board[0x05] = bR; board[0x07] = EMPTY;
            nnue_sub_feature(acc_stack[ply], bR, to_sq64(0x07));
            nnue_add_feature(acc_stack[ply], bR, to_sq64(0x05));
        } else if (m.to == 0x02) {
            board[0x03] = bR; board[0x00] = EMPTY;
            nnue_sub_feature(acc_stack[ply], bR, to_sq64(0x00));
            nnue_add_feature(acc_stack[ply], bR, to_sq64(0x03));
        }
    }
ep_square = (m.flags == 3) ? ((side == 0) ? (m.from - 16) : (m.from + 16)) : -1;
castle_rights &= castle_mask[m.from] & castle_mask[m.to];
side ^= 1;
return u;
}
inline void unmake_move(const Move& m, const UndoState& u) {
ply--; // Мгновенный откат нейросети за O(1) — просто уменьшаем указатель стека!
side ^= 1;
castle_rights = u.castle_rights;
ep_square = u.ep_square;
wk_sq = u.wk_sq;
bk_sq = u.bk_sq;
board[m.from] = m.promo ? (side == 0 ? wP : bP) : board[m.to];
board[m.to] = u.captured;
if (m.flags == 2) {
if (side == 0) board[m.to + 16] = bP;
else board[m.to - 16] = wP;
}
if (m.flags == 1) {
if (m.to == 0x76) { board[0x77] = wR; board[0x75] = EMPTY; }
else if (m.to == 0x72) { board[0x70] = wR; board[0x73] = EMPTY; }
else if (m.to == 0x06) { board[0x07] = bR; board[0x05] = EMPTY; }
else if (m.to == 0x02) { board[0x00] = bR; board[0x03] = EMPTY; }
}
}
void generate_pseudo_moves(MoveList& list) {
for (int r = 0; r < 8; r++) {
int r16 = r << 4;
for (int f = 0; f < 8; f++) {
int sq = r16 | f;
int p = board[sq];
if (p == EMPTY) continue;
if (side == 0) {
if (!is_white(p)) continue;
if (p == wP) {
if (board[sq - 16] == EMPTY) {
if (r == 1) {
list.add(sq, sq - 16, wQ, 0, 900); list.add(sq, sq - 16, wR, 0, 850);
list.add(sq, sq - 16, wB, 0, 800); list.add(sq, sq - 16, wN, 0, 800);
} else {
list.add(sq, sq - 16, 0, 0, 0);
if (r == 6 && board[sq - 32] == EMPTY) list.add(sq, sq - 32, 0, 3, 0);
}
}
int to1 = sq - 17, to2 = sq - 15;
if (!(to1 & 0x88)) {
if (is_black(board[to1])) {
int sc = 1000 - PIECE_VAL[board[to1]];
if (r == 1) { list.add(sq, to1, wQ, 0, sc + 900); list.add(sq, to1, wN, 0, sc + 800); }
else list.add(sq, to1, 0, 0, sc);
} else if (to1 == ep_square) list.add(sq, to1, 0, 2, 1100);
}
if (!(to2 & 0x88)) {
if (is_black(board[to2])) {
int sc = 1000 - PIECE_VAL[board[to2]];
if (r == 1) { list.add(sq, to2, wQ, 0, sc + 900); list.add(sq, to2, wN, 0, sc + 800); }
else list.add(sq, to2, 0, 0, sc);
} else if (to2 == ep_square) list.add(sq, to2, 0, 2, 1100);
}
continue;
}
if (p == wK && sq == 0x74) {
if ((castle_rights & WK) && board[0x75] == EMPTY && board[0x76] == EMPTY)
if (!is_square_attacked(0x74, 1) && !is_square_attacked(0x75, 1) && !is_square_attacked(0x76, 1))
list.add(0x74, 0x76, 0, 1, 500);
if ((castle_rights & WQ) && board[0x73] == EMPTY && board[0x72] == EMPTY && board[0x71] == EMPTY)
if (!is_square_attacked(0x74, 1) && !is_square_attacked(0x73, 1) && !is_square_attacked(0x72, 1))
list.add(0x74, 0x72, 0, 1, 500);
}
} else {
if (!is_black(p)) continue;
if (p == bP) {
if (board[sq + 16] == EMPTY) {
if (r == 6) {
list.add(sq, sq + 16, bQ, 0, 900); list.add(sq, sq + 16, bR, 0, 850);
list.add(sq, sq + 16, bB, 0, 800); list.add(sq, sq + 16, bN, 0, 800);
} else {
list.add(sq, sq + 16, 0, 0, 0);
if (r == 1 && board[sq + 32] == EMPTY) list.add(sq, sq + 32, 0, 3, 0);
}
}
int to1 = sq + 15, to2 = sq + 17;
if (!(to1 & 0x88)) {
if (is_white(board[to1])) {
int sc = 1000 + PIECE_VAL[board[to1]];
if (r == 6) { list.add(sq, to1, bQ, 0, sc + 900); list.add(sq, to1, bN, 0, sc + 800); }
else list.add(sq, to1, 0, 0, sc);
} else if (to1 == ep_square) list.add(sq, to1, 0, 2, 1100);
}
if (!(to2 & 0x88)) {
if (is_white(board[to2])) {
int sc = 1000 + PIECE_VAL[board[to2]];
if (r == 6) { list.add(sq, to2, bQ, 0, sc + 900); list.add(sq, to2, bN, 0, sc + 800); }
else list.add(sq, to2, 0, 0, sc);
} else if (to2 == ep_square) list.add(sq, to2, 0, 2, 1100);
}
continue;
}
if (p == bK && sq == 0x04) {
if ((castle_rights & BK) && board[0x05] == EMPTY && board[0x06] == EMPTY)
if (!is_square_attacked(0x04, 0) && !is_square_attacked(0x05, 0) && !is_square_attacked(0x06, 0))
list.add(0x04, 0x06, 0, 1, 500);
if ((castle_rights & BQ) && board[0x03] == EMPTY && board[0x02] == EMPTY && board[0x01] == EMPTY)
if (!is_square_attacked(0x04, 0) && !is_square_attacked(0x03, 0) && !is_square_attacked(0x02, 0))
list.add(0x04, 0x02, 0, 1, 500);
}
}
if (p == wN || p == bN || p == wK || p == bK) {
const int* dirs = (p == wN || p == bN) ? KNIGHT_DIRS : KING_DIRS;
for (int i = 0; i < 8; i++) {
int to = sq + dirs[i];
if (to & 0x88) continue;
int target = board[to];
if (target == EMPTY) list.add(sq, to, 0, 0, 0);
else if ((side == 0 && is_black(target)) || (side == 1 && is_white(target)))
list.add(sq, to, 0, 0, 1000 + abs(PIECE_VAL[target]));
}
} else {
if (p == wB || p == bB || p == wQ || p == bQ) {
for (int i = 0; i < 4; i++) {
int d = BISHOP_DIRS[i];
for (int to = sq + d; !(to & 0x88); to += d) {
int target = board[to];
if (target == EMPTY) list.add(sq, to, 0, 0, 0);
else {
if ((side == 0 && is_black(target)) || (side == 1 && is_white(target)))
list.add(sq, to, 0, 0, 1000 + abs(PIECE_VAL[target]));
break;
}
}
}
}
if (p == wR || p == bR || p == wQ || p == bQ) {
for (int i = 0; i < 4; i++) {
int d = ROOK_DIRS[i];
for (int to = sq + d; !(to & 0x88); to += d) {
int target = board[to];
if (target == EMPTY) list.add(sq, to, 0, 0, 0);
else {
if ((side == 0 && is_black(target)) || (side == 1 && is_white(target)))
list.add(sq, to, 0, 0, 1000 + abs(PIECE_VAL[target]));
break;
}
}
}
}
}
}
}
sort(list.moves, list.moves + list.count, [](const Move& a, const Move& b) { return a.score > b.score; });
}
int alphabeta(int depth, int alpha, int beta) {
nodes++;
if ((nodes & 4095) == 0) {
auto now = chrono::high_resolution_clock::now();
if (chrono::duration_castchrono::milliseconds(now - start_time).count() >= TIME_LIMIT_MS) {
stop_search = true;
return evaluate_nnue(side);
}
}
if (depth == 0 || ply >= 62) return evaluate_nnue(side);
MoveList list;
generate_pseudo_moves(list);
int legal_moves_count = 0;
int best = -100000;
for (int i = 0; i < list.count; i++) {
const Move& m = list.moves[i];
UndoState u = make_move(m);
if (in_check(side ^ 1)) {
unmake_move(m, u);
continue;
}
legal_moves_count++;
int score = -alphabeta(depth - 1, -beta, -alpha);
unmake_move(m, u);
if (stop_search) return best;
if (score > best) best = score;
if (score > alpha) alpha = score;
if (alpha >= beta) break;
}
if (legal_moves_count == 0) {
if (in_check(side)) return -90000 - depth;
else return 0;
}
return best;
}
string move_to_uci(Move m) {
string s = "";
s += char('a' + (m.from & 7));
s += char('8' - (m.from >> 4));
s += char('a' + (m.to & 7));
s += char('8' - (m.to >> 4));
if (m.promo) {
if (m.promo == wQ || m.promo == bQ) s += 'q';
else if (m.promo == wR || m.promo == bR) s += 'r';
else if (m.promo == wB || m.promo == bB) s += 'b';
else if (m.promo == wN || m.promo == bN) s += 'n';
}
return s;
}
void apply_uci_move(const string& uci) {
MoveList list;
generate_pseudo_moves(list);
for (int i = 0; i < list.count; i++) {
if (move_to_uci(list.moves[i]) == uci) {
UndoState u = make_move(list.moves[i]);
if (!in_check(side ^ 1)) {
// Фиксируем позицию как новый корень (ply = 0)
acc_stack[0] = acc_stack[ply];
ply = 0;
return;
}
unmake_move(list.moves[i], u);
}
}
}
int main() {
ios::sync_with_stdio(false);
cin.tie(nullptr);
init_nnue();
init_board();
string line;
while (getline(cin, line)) {
if (line == "uci") {
cout << "id name CustomFishNNUE\nid author You\nuciok\n" << flush;
} else if (line == "isready") {
cout << "readyok\n" << flush;
} else if (line.rfind("position", 0) == 0) {
init_board();
size_t moves_pos = line.find("moves");
if (moves_pos != string::npos) {
stringstream ss(line.substr(moves_pos + 6));
string m;
while (ss >> m) apply_uci_move(m);
}
} else if (line.rfind("go", 0) == 0) {
nodes = 0;
stop_search = false;
start_time = chrono::high_resolution_clock::now();
MoveList pseudo;
generate_pseudo_moves(pseudo);
MoveList legal_root;
for (int i = 0; i < pseudo.count; i++) {
UndoState u = make_move(pseudo.moves[i]);
if (!in_check(side ^ 1)) legal_root.moves[legal_root.count++] = pseudo.moves[i];
unmake_move(pseudo.moves[i], u);
}
if (legal_root.count == 0) {
cout << "bestmove 0000\n" << flush;
continue;
}
Move best_move = legal_root.moves[0];
for (int d = 1; d <= MAX_DEPTH; d++) {
int alpha = -100000, beta = 100000;
Move current_best = legal_root.moves[0];
for (int i = 0; i < legal_root.count; i++) {
UndoState u = make_move(legal_root.moves[i]);
int score = -alphabeta(d - 1, -beta, -alpha);
unmake_move(legal_root.moves[i], u);
if (stop_search) break;
if (score > alpha) {
alpha = score;
current_best = legal_root.moves[i];
}
}
if (!stop_search) best_move = current_best;
else break;
}
auto t1 = chrono::high_resolution_clock::now();
double sec = chrono::duration(t1 - start_time).count();
uint64_t nps = (sec > 0) ? (uint64_t)(nodes / sec) : nodes;
cout << "info nodes " << nodes << " nps " << nps << "\n";
cout << "bestmove " << move_to_uci(best_move) << "\n" << flush;
} else if (line == "quit") {
break;
}
}
return 0;
}
