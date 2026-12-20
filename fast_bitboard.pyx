# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.stdint cimport uint64_t, uint32_t, uint16_t, int16_t, int32_t, uint8_t
from libc.string cimport memset

cdef extern from *:
    """
    #if defined(__GNUC__) || defined(__clang__)
    static inline int c_popcount64(unsigned long long x) { return __builtin_popcountll(x); }
    static inline int c_ctz64(unsigned long long x) { return __builtin_ctzll(x); }
    #else
    static inline int c_popcount64(unsigned long long x) {
        int c = 0;
        while (x) { x &= x - 1; c++; }
        return c;
    }
    static inline int c_ctz64(unsigned long long x) {
        int c = 0;
        while ((x & 1ULL) == 0) { x >>= 1; c++; }
        return c;
    }
    #endif
    """
    int c_popcount64(uint64_t x) nogil
    int c_ctz64(uint64_t x) nogil

cdef int[12] PIECE_VALUES = [100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0]

cdef class FastBitboardState:
    cdef public uint64_t[12] pieces
    cdef public int side_to_move

    def __cinit__(self):
        memset(self.pieces, 0, sizeof(self.pieces))
        self.side_to_move = 0

    cpdef void load_fen(self, str fen):
        memset(self.pieces, 0, sizeof(self.pieces))
        cdef list parts = fen.strip().split()
        cdef str board_str = parts[0]
        self.side_to_move = 1 if (len(parts) > 1 and parts[1] == "b") else 0

        cdef int rank = 7
        cdef int file_idx = 0
        cdef Py_UCS4 ch
        cdef int sq, p_idx

        for ch in board_str:
            if ch == ord('/'):
                rank -= 1
                file_idx = 0
            elif ord('1') <= ch <= ord('8'):
                file_idx += (ch - ord('0'))
            else:
                sq = rank * 8 + file_idx
                p_idx = -1
                if ch == ord('P'): p_idx = 0
                elif ch == ord('N'): p_idx = 1
                elif ch == ord('B'): p_idx = 2
                elif ch == ord('R'): p_idx = 3
                elif ch == ord('Q'): p_idx = 4
                elif ch == ord('K'): p_idx = 5
                elif ch == ord('p'): p_idx = 6
                elif ch == ord('n'): p_idx = 7
                elif ch == ord('b'): p_idx = 8
                elif ch == ord('r'): p_idx = 9
                elif ch == ord('q'): p_idx = 10
                elif ch == ord('k'): p_idx = 11

                if p_idx >= 0:
                    self.pieces[p_idx] |= (<uint64_t>1 << sq)
                file_idx += 1

    cpdef int material_balance_cp(self) nogil:
        cdef int total = 0
        cdef int i
        for i in range(12):
            total += c_popcount64(self.pieces[i]) * PIECE_VALUES[i]
        return total if self.side_to_move == 0 else -total

    cpdef int total_pieces(self) nogil:
        cdef int count = 0
        cdef int i
        for i in range(12):
            count += c_popcount64(self.pieces[i])
        return count

    cpdef tuple extract_nnue_indices(self):
        cdef list white_feats = []
        cdef list black_feats = []
        cdef uint64_t bb
        cdef int p, opp_p, sq

        for p in range(12):
            bb = self.pieces[p]
            opp_p = p + 6 if p < 6 else p - 6
            while bb != 0:
                sq = c_ctz64(bb)
                bb &= (bb - 1)
                white_feats.append(p * 64 + (sq ^ 56))
                black_feats.append(opp_p * 64 + sq)

        if self.side_to_move == 0:
            return (white_feats, black_feats)
        return (black_feats, white_feats)

cpdef uint64_t knight_attacks_bb(int sq) nogil:
    cdef uint64_t bb = (<uint64_t>1 << sq)
    cdef uint64_t att = 0
    if (bb & 0xFEFEFEFEFEFEFEFEULL) != 0:
        att |= (bb << 15) | (bb >> 17)
        if (bb & 0xFCFCFCFCFCFCFCFCULL) != 0:
            att |= (bb << 6) | (bb >> 10)
    if (bb & 0x7F7F7F7F7F7F7F7FULL) != 0:
        att |= (bb << 17) | (bb >> 15)
        if (bb & 0x3F3F3F3F3F3F3FULL) != 0:
            att |= (bb << 10) | (bb >> 6)
    return att

cpdef int popcount_u64(uint64_t x) nogil:
    return c_popcount64(x)
