#include "board.hpp"
#include "zobrist.hpp"
#include "eval_extra.hpp"
#include <sstream>

const size_t TT_SIZE = 1 << 20;
vector<TTEntry> tt(TT_SIZE);
vector<uint64_t> hash_hist;
int killers[64][2];
int history_tab[13][128];
int active_time_ms = DEFAULT_TIME_MS;

uint64_t calc_hash(const Board& b) {
    uint64_t h = 0;
    for (int r = 0; r < 8; r++)
        for (int f = 0; f < 8; f++) {
            int s = (r << 4) | f;
            if (b.sq[s]) h ^= zobrist.pieces[b.sq[s]][s];
        }
    h ^= zobrist.castle[b.castle];
    if (b.ep != -1) h ^= zobrist.ep[b.ep];
    if (b.side == 1) h ^= zobrist.side;
    return h;
}

bool is_repetition(uint64_t h) {
    int n = (int)hash_hist.size();
    for (int i = n - 3; i >= 0; i -= 2) {
        if (hash_hist[i] == h) return true;
    }
    return false;
}

void gen_moves(Board& b, vector<Move>& mv, bool caps_only, int tt_move = 0) {
    mv.clear();
    for (int r = 0; r < 8; r++) {
        for (int f = 0; f < 8; f++) {
            int s = (r << 4) | f; uint8_t p = b.sq[s];
            if (!p || (b.side == 0 && p > 6) || (b.side == 1 && p < 7)) continue;
            if (p == 1) {
                if (!b.sq[s - 16]) {
                    if (r == 1) mv.push_back({s, s - 16, 5, 0, 15000});
                    else if (!caps_only) {
                        mv.push_back({s, s - 16, 0, 0, history_tab[1][s - 16]});
                        if (r == 6 && !b.sq[s - 32]) mv.push_back({s, s - 32, 0, 3, history_tab[1][s - 32]});
                    }
                }
                for (int d : {-17, -15}) {
                    int to = s + d;
                    if (!(to & 0x88)) {
                        if (b.sq[to] >= 7) mv.push_back({s, to, (uint8_t)(r == 1 ? 5 : 0), 0, 10000 + abs(PIECE_VAL[b.sq[to]]) * 10 - 100});
                        else if (to == b.ep) mv.push_back({s, to, 0, 2, 10500});
                    }
                }
                continue;
            }
            if (p == 7) {
                if (!b.sq[s + 16]) {
                    if (r == 6) mv.push_back({s, s + 16, 11, 0, 15000});
                    else if (!caps_only) {
                        mv.push_back({s, s + 16, 0, 0, history_tab[7][s + 16]});
                        if (r == 1 && !b.sq[s + 32]) mv.push_back({s, s + 32, 0, 3, history_tab[7][s + 32]});
                    }
                }
                for (int d : {15, 17}) {
                    int to = s + d;
                    if (!(to & 0x88)) {
                        if (b.sq[to] >= 1 && b.sq[to] <= 6) mv.push_back({s, to, (uint8_t)(r == 6 ? 11 : 0), 0, 10000 + abs(PIECE_VAL[b.sq[to]]) * 10 - 100});
                        else if (to == b.ep) mv.push_back({s, to, 0, 2, 10500});
                    }
                }
                continue;
            }
            if (!caps_only && p == 6 && s == 0x74) {
                if ((b.castle & 1) && !b.sq[0x75] && !b.sq[0x76] && !b.attacked(0x74, 1) && !b.attacked(0x75, 1) && !b.attacked(0x76, 1)) mv.push_back({0x74, 0x76, 0, 1, 2000});
                if ((b.castle & 2) && !b.sq[0x73] && !b.sq[0x72] && !b.sq[0x71] && !b.attacked(0x74, 1) && !b.attacked(0x73, 1) && !b.attacked(0x72, 1)) mv.push_back({0x74, 0x72, 0, 1, 2000});
            }
            if (!caps_only && p == 12 && s == 0x04) {
                if ((b.castle & 4) && !b.sq[0x05] && !b.sq[0x06] && !b.attacked(0x04, 0) && !b.attacked(0x05, 0) && !b.attacked(0x06, 0)) mv.push_back({0x04, 0x06, 0, 1, 2000});
                if ((b.castle & 8) && !b.sq[0x03] && !b.sq[0x02] && !b.sq[0x01] && !b.attacked(0x04, 0) && !b.attacked(0x03, 0) && !b.attacked(0x02, 0)) mv.push_back({0x04, 0x02, 0, 1, 2000});
            }
            if (p == 2 || p == 8 || p == 6 || p == 12) {
                const int* dirs = (p == 2 || p == 8) ? KNIGHT_DIRS : KING_DIRS;
                for (int i = 0; i < 8; i++) {
                    int to = s + dirs[i];
                    if (to & 0x88) continue;
                    if (!b.sq[to]) { if (!caps_only) mv.push_back({s, to, 0, 0, history_tab[p][to]}); }
                    else if ((b.side == 0 && b.sq[to] >= 7) || (b.side == 1 && b.sq[to] <= 6)) mv.push_back({s, to, 0, 0, 10000 + abs(PIECE_VAL[b.sq[to]]) * 10 - abs(PIECE_VAL[p])});
                }
            } else {
                if (p == 3 || p == 9 || p == 5 || p == 11) {
                    for (int d : BISHOP_DIRS) for (int to = s + d; !(to & 0x88); to += d) {
                        if (!b.sq[to]) { if (!caps_only) mv.push_back({s, to, 0, 0, history_tab[p][to]}); }
                        else { if ((b.side == 0 && b.sq[to] >= 7) || (b.side == 1 && b.sq[to] <= 6)) mv.push_back({s, to, 0, 0, 10000 + abs(PIECE_VAL[b.sq[to]]) * 10 - abs(PIECE_VAL[p])}); break; }
                    }
                }
                if (p == 4 || p == 10 || p == 5 || p == 11) {
                    for (int d : ROOK_DIRS) for (int to = s + d; !(to & 0x88); to += d) {
                        if (!b.sq[to]) { if (!caps_only) mv.push_back({s, to, 0, 0, history_tab[p][to]}); }
                        else { if ((b.side == 0 && b.sq[to] >= 7) || (b.side == 1 && b.sq[to] <= 6)) mv.push_back({s, to, 0, 0, 10000 + abs(PIECE_VAL[b.sq[to]]) * 10 - abs(PIECE_VAL[p])}); break; }
                    }
                }
            }
        }
    }
    for (auto& m : mv) {
        int code = (m.from << 8) | m.to;
        if (code == tt_move) m.score = 100000;
        else if (m.score < 9000 && b.ply < 64) {
            if (code == killers[b.ply][0]) m.score = 9000;
            else if (code == killers[b.ply][1]) m.score = 8500;
        }
    }
    sort(mv.begin(), mv.end(), [](const Move& a, const Move& b) { return a.score > b.score; });
}

int quiesce(Board& b, int alpha, int beta) {
    b.nodes++;
    int sp = b.eval() + eval_hybrid_bonus(b);
    if (sp >= beta) return beta;
    if (sp > alpha) alpha = sp;
    if (b.ply >= 60) return sp;
    vector<Move> mv; gen_moves(b, mv, true);
    for (auto& m : mv) {
        if (!m.promo && sp + abs(PIECE_VAL[b.sq[m.to]]) + 200 < alpha) continue;
        Undo u = b.make(m);
        if (b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) { b.unmake(m, u); continue; }
        int sc = -quiesce(b, -beta, -alpha);
        b.unmake(m, u);
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

int search(Board& b, int depth, int alpha, int beta, bool allow_null) {
    uint64_t h = calc_hash(b);
    if (b.ply > 0 && is_repetition(h)) return 0;

    bool in_chk = b.attacked(b.side == 0 ? b.wk : b.bk, b.side ^ 1);
    if (in_chk) depth++;
    if (depth <= 0 || b.ply >= 60) return quiesce(b, alpha, beta);

    b.nodes++;
    if (!(b.nodes & 4095)) {
        auto ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - b.t_start).count();
        if (ms >= active_time_ms) { b.stop = true; return b.eval() + eval_hybrid_bonus(b); }
    }

    size_t idx = h & (TT_SIZE - 1);
    int tt_move = 0;
    if (tt[idx].key == h) {
        tt_move = tt[idx].best_move;
        if (tt[idx].depth >= depth && b.ply > 0) {
            if (tt[idx].flag == 0) return tt[idx].score;
            if (tt[idx].flag == 1 && tt[idx].score <= alpha) return alpha;
            if (tt[idx].flag == 2 && tt[idx].score >= beta) return beta;
        }
    }

    if (allow_null && !in_chk && depth >= 3 && b.ply > 0) {
        b.side ^= 1; int old_ep = b.ep; b.ep = -1;
        int nsc = -search(b, depth - 3, -beta, -beta + 1, false);
        b.side ^= 1; b.ep = old_ep;
        if (b.stop) return alpha;
        if (nsc >= beta) return beta;
    }

    hash_hist.push_back(h);
    vector<Move> mv; gen_moves(b, mv, false, tt_move);
    int orig_a = alpha, legal = 0, best = -100000, best_code = 0;

    for (auto& m : mv) {
        bool is_cap = b.sq[m.to] != 0 || m.flags == 2;
        uint8_t mp = b.sq[m.from];
        Undo u = b.make(m);
        if (b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) { b.unmake(m, u); continue; }
        legal++;

        int sc;
        if (legal >= 4 && depth >= 3 && !in_chk && !is_cap && !m.promo) {
            sc = -search(b, depth - 2, -alpha - 1, -alpha, true);
            if (sc > alpha) sc = -search(b, depth - 1, -beta, -alpha, true);
        } else if (legal == 1) {
            sc = -search(b, depth - 1, -beta, -alpha, true);
        } else {
            sc = -search(b, depth - 1, -alpha - 1, -alpha, true);
            if (sc > alpha && sc < beta) sc = -search(b, depth - 1, -beta, -alpha, true);
        }
        b.unmake(m, u);
        if (b.stop) { hash_hist.pop_back(); return best; }

        if (sc > best) {
            best = sc;
            best_code = (m.from << 8) | m.to;
            if (sc > alpha) {
                alpha = sc;
                if (alpha >= beta) {
                    if (!is_cap && b.ply < 64) {
                        killers[b.ply][1] = killers[b.ply][0];
                        killers[b.ply][0] = best_code;
                        history_tab[mp][m.to] += depth * depth;
                    }
                    break;
                }
            }
        }
    }
    hash_hist.pop_back();

    if (!legal) return in_chk ? -90000 - depth : 0;

    uint8_t flag = best <= orig_a ? 1 : (best >= beta ? 2 : 0);
    tt[idx] = {h, (int8_t)depth, flag, best, best_code};
    return best;
}

string uci_str(Move m) {
    string s;
    s += char('a' + (m.from & 7)); s += char('8' - (m.from >> 4));
    s += char('a' + (m.to & 7)); s += char('8' - (m.to >> 4));
    if (m.promo == 5 || m.promo == 11) s += 'q';
    return s;
}

int main() {
    zobrist.init();
    nnue.load();
    Board b; b.init();
    string line;
    while (getline(cin, line)) {
        if (line == "uci") cout << "id name CustomFishCpp Hybrid NNUE\nuciok\n" << flush;
        else if (line == "isready") cout << "readyok\n" << flush;
        else if (line == "ucinewgame") {
            fill(tt.begin(), tt.end(), TTEntry());
            memset(killers, 0, sizeof(killers));
memset(history_tab, 0, sizeof(history_tab));
hash_hist.clear();
} else if (line.rfind("position", 0) == 0) {
b.init();
hash_hist.clear();
hash_hist.push_back(calc_hash(b));
size_t pos = line.find("moves");
if (pos != string::npos) {
stringstream ss(line.substr(pos + 6));
string m_str;
while (ss >> m_str) {
vector<Move> mv; gen_moves(b, mv, false);
for (auto& m : mv) if (uci_str(m) == m_str) {
Undo u = b.make(m);
if (!b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) {
b.ply = 0; memcpy(b.acc[0], b.acc[1], sizeof(b.acc[0]));
hash_hist.push_back(calc_hash(b));
break;
}
b.unmake(m, u);
}
}
}
} else if (line.rfind("go", 0) == 0) {
b.nodes = 0; b.stop = false; b.t_start = chrono::steady_clock::now();
active_time_ms = parse_cpp_time(line, b.side);
vector<Move> mv, legal; gen_moves(b, mv, false);
for (auto& m : mv) {
Undo u = b.make(m);
if (!b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) legal.push_back(m);
b.unmake(m, u);
}
if (legal.empty()) { cout << "bestmove 0000\n" << flush; continue; }
Move best = legal[0];
for (int d = 1; d <= MAX_DEPTH; d++) {
int alpha = -100000; Move cur = legal[0];
for (auto& m : legal) {
Undo u = b.make(m);
int sc = -search(b, d - 1, -100000, -alpha, true);
b.unmake(m, u);
if (b.stop) break;
if (sc > alpha) { alpha = sc; cur = m; }
}
if (!b.stop) best = cur; else break;
}
cout << "bestmove " << uci_str(best) << "\n" << flush;
} else if (line == "quit") break;
}
return 0;
}
