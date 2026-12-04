#include "board.hpp"
#include <sstream>

void gen_moves(Board& b, vector<Move>& mv, bool caps_only) {
    mv.clear();
    for (int r = 0; r < 8; r++) {
        for (int f = 0; f < 8; f++) {
            int s = (r << 4) | f; uint8_t p = b.sq[s];
            if (!p || (b.side == 0 && p > 6) || (b.side == 1 && p < 7)) continue;
            if (p == 1) {
                if (!b.sq[s - 16]) {
                    if (r == 1) mv.push_back({s, s - 16, 5, 0, 900});
                    else if (!caps_only) {
                        mv.push_back({s, s - 16, 0, 0, 0});
                        if (r == 6 && !b.sq[s - 32]) mv.push_back({s, s - 32, 0, 3, 0});
                    }
                }
                for (int d : {-17, -15}) {
                    int to = s + d;
                    if (!(to & 0x88)) {
                        if (b.sq[to] >= 7) mv.push_back({s, to, (uint8_t)(r == 1 ? 5 : 0), 0, 1000 - PIECE_VAL[b.sq[to]]});
                        else if (to == b.ep) mv.push_back({s, to, 0, 2, 1050});
                    }
                }
                continue;
            }
            if (p == 7) {
                if (!b.sq[s + 16]) {
                    if (r == 6) mv.push_back({s, s + 16, 11, 0, 900});
                    else if (!caps_only) {
                        mv.push_back({s, s + 16, 0, 0, 0});
                        if (r == 1 && !b.sq[s + 32]) mv.push_back({s, s + 32, 0, 3, 0});
                    }
                }
                for (int d : {15, 17}) {
                    int to = s + d;
                    if (!(to & 0x88)) {
                        if (b.sq[to] >= 1 && b.sq[to] <= 6) mv.push_back({s, to, (uint8_t)(r == 6 ? 11 : 0), 0, 1000 + PIECE_VAL[b.sq[to]]});
                        else if (to == b.ep) mv.push_back({s, to, 0, 2, 1050});
                    }
                }
                continue;
            }
            if (!caps_only && p == 6 && s == 0x74) {
                if ((b.castle & 1) && !b.sq[0x75] && !b.sq[0x76] && !b.attacked(0x74, 1) && !b.attacked(0x75, 1) && !b.attacked(0x76, 1)) mv.push_back({0x74, 0x76, 0, 1, 500});
                if ((b.castle & 2) && !b.sq[0x73] && !b.sq[0x72] && !b.sq[0x71] && !b.attacked(0x74, 1) && !b.attacked(0x73, 1) && !b.attacked(0x72, 1)) mv.push_back({0x74, 0x72, 0, 1, 500});
            }
            if (!caps_only && p == 12 && s == 0x04) {
                if ((b.castle & 4) && !b.sq[0x05] && !b.sq[0x06] && !b.attacked(0x04, 0) && !b.attacked(0x05, 0) && !b.attacked(0x06, 0)) mv.push_back({0x04, 0x06, 0, 1, 500});
                if ((b.castle & 8) && !b.sq[0x03] && !b.sq[0x02] && !b.sq[0x01] && !b.attacked(0x04, 0) && !b.attacked(0x03, 0) && !b.attacked(0x02, 0)) mv.push_back({0x04, 0x02, 0, 1, 500});
            }
            if (p == 2 || p == 8 || p == 6 || p == 12) {
                const int* dirs = (p == 2 || p == 8) ? KNIGHT_DIRS : KING_DIRS;
                for (int i = 0; i < 8; i++) {
                    int to = s + dirs[i];
                    if (to & 0x88) continue;
                    if (!b.sq[to]) { if (!caps_only) mv.push_back({s, to, 0, 0, 0}); }
                    else if ((b.side == 0 && b.sq[to] >= 7) || (b.side == 1 && b.sq[to] <= 6)) mv.push_back({s, to, 0, 0, 1000 + abs(PIECE_VAL[b.sq[to]])});
                }
            } else {
                if (p == 3 || p == 9 || p == 5 || p == 11) {
                    for (int d : BISHOP_DIRS) for (int to = s + d; !(to & 0x88); to += d) {
                        if (!b.sq[to]) { if (!caps_only) mv.push_back({s, to, 0, 0, 0}); }
                        else { if ((b.side == 0 && b.sq[to] >= 7) || (b.side == 1 && b.sq[to] <= 6)) mv.push_back({s, to, 0, 0, 1000 + abs(PIECE_VAL[b.sq[to]])}); break; }
                    }
                }
                if (p == 4 || p == 10 || p == 5 || p == 11) {
                    for (int d : ROOK_DIRS) for (int to = s + d; !(to & 0x88); to += d) {
                        if (!b.sq[to]) { if (!caps_only) mv.push_back({s, to, 0, 0, 0}); }
                        else { if ((b.side == 0 && b.sq[to] >= 7) || (b.side == 1 && b.sq[to] <= 6)) mv.push_back({s, to, 0, 0, 1000 + abs(PIECE_VAL[b.sq[to]])}); break; }
                    }
                }
            }
        }
    }
    sort(mv.begin(), mv.end(), [](const Move& a, const Move& b) { return a.score > b.score; });
}

int quiesce(Board& b, int alpha, int beta) {
    b.nodes++;
    int sp = b.eval();
    if (sp >= beta) return beta;
    if (sp > alpha) alpha = sp;
    if (b.ply >= 60) return sp;
    vector<Move> mv; gen_moves(b, mv, true);
    for (auto& m : mv) {
        Undo u = b.make(m);
        if (b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) { b.unmake(m, u); continue; }
        int sc = -quiesce(b, -beta, -alpha);
        b.unmake(m, u);
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

int search(Board& b, int depth, int alpha, int beta) {
    b.nodes++;
    if (!(b.nodes & 4095)) {
        auto ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - b.t_start).count();
        if (ms >= DEFAULT_TIME_MS) { b.stop = true; return b.eval(); }
    }
    if (depth <= 0 || b.ply >= 60) return quiesce(b, alpha, beta);
    vector<Move> mv; gen_moves(b, mv, false);
    int legal = 0, best = -100000;
    for (auto& m : mv) {
        Undo u = b.make(m);
        if (b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) { b.unmake(m, u); continue; }
        legal++;
        int sc = -search(b, depth - 1, -beta, -alpha);
        b.unmake(m, u);
        if (b.stop) return best;
        if (sc > best) best = sc;
        if (sc > alpha) alpha = sc;
        if (alpha >= beta) break;
    }
    if (!legal) return b.attacked(b.side == 0 ? b.wk : b.bk, b.side ^ 1) ? -90000 - depth : 0;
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
    nnue.load();
    Board b; b.init();
    string line;
    while (getline(cin, line)) {
        if (line == "uci") cout << "id name CustomFishCpp NNUE\nuciok\n" << flush;
        else if (line == "isready") cout << "readyok\n" << flush;
        else if (line.rfind("position", 0) == 0) {
            b.init();
            size_t pos = line.find("moves");
            if (pos != string::npos) {
                stringstream ss(line.substr(pos + 6));
                string m_str;
                while (ss >> m_str) {
                    vector<Move> mv; gen_moves(b, mv, false);
                    for (auto& m : mv) if (uci_str(m) == m_str) {
                        Undo u = b.make(m);
                        if (!b.attacked((b.side ^ 1) == 0 ? b.wk : b.bk, b.side)) { b.ply = 0; memcpy(b.acc[0], b.acc[1], sizeof(b.acc[0])); break; }
                        b.unmake(m, u);
                    }
                }
            }
        } else if (line.rfind("go", 0) == 0) {
            b.nodes = 0; b.stop = false; b.t_start = chrono::steady_clock::now();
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
                    int sc = -search(b, d - 1, -100000, -alpha);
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
