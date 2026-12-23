// The candidate vectors of the phase-correlation set of SplatFps, looked up per ME pixel through the block-to-pixel map
// instead of being stored per pixel by a pass of their own. Included by splat_pcorr.slang (k_pc_cands, the per-pixel
// planes for the test entries) and mvc_splat_kernels.slang (k_dfd, which looks them up and hands them to the
// refinement as planes), so both read the same values.
//
// The map (ints): S, fx, fy, nx, ny, off per group (B2P_G each), the candidates' group and field as bytes (B2P_C each,
// 4 per int), the candidate count, then a word of flags: bit c set where block candidate c's grid differs from the
// previous one's. Candidate c < nbc is the vector of a block of its group's half-overlapping grid that covers the
// pixel: field bit 0 picks the farther block in x, bit 1 the farther one in y. The candidates from nbc on are global
// vectors.
//
// Looked-up vector buffer: the global vectors (2 floats each, CAND_GLOBALS of them), then the block vectors (the map's
// offsets count from there).

// Duplicate candidates: many candidates of the set carry the same vectors over a whole refinement strip (REP_W x REP_H
// ME pixels) and the apron that the refinement and the match errors of the strip read. Everything computed there for
// such a candidate (difference, its box sums, refined vector, match error) would repeat the result of the first of
// them bit by bit, so the kernels leave it out: the planes of a copy stay unwritten in the strip, and every reader
// takes the plane of the first copy of the strip that the pixel it reads lies in. The table (k_cand_rep): per strip
// (row-major) B2P_C ints, entry c = the lowest candidate whose vectors equal those of c over the strip + apron (c
// itself: computed; always so for the entries from the candidate count on).

static const int B2P_G = 12, B2P_C = 32;
static const int REP_W = 32, REP_H = 64;
static const int B2P_INTS = 6 * B2P_G + 2 * (B2P_C / 4) + 2;
static const int CAND_GLOBALS = 2, CAND_BV0 = 2 * CAND_GLOBALS;

// candidate c of a map: its grid (log2 of the half block size, first pixel, block count per axis), the offset of its
// vectors in the looked-up buffer, its field, and whether its grid differs from the previous candidate's. A global
// vector is a grid of one block.
struct CandMap
{
    int sh, fx, fy, nx, ny, off, field;
    bool redo;
}

int cand_tab_byte(StructuredBuffer<int> tab, int base, int c)
{
    const int v = tab[base + (c >> 2)] >> ((c & 3) * 8);
    return (v << 24) >> 24;
}

CandMap cand_map(StructuredBuffer<int> tab, int nbc, int c)
{
    CandMap m;
    if (c >= nbc)
    {
        m.sh = 0;
        m.fx = 0;
        m.fy = 0;
        m.nx = 1;
        m.ny = 1;
        m.off = 2 * (c - nbc);
        m.field = 0;
        m.redo = true;
        return m;
    }
    const int gi = cand_tab_byte(tab, 6 * B2P_G, c);
    m.sh = int(firstbithigh(uint(tab[gi]))) - 1; // block sizes are powers of two
    m.fx = tab[B2P_G + gi];
    m.fy = tab[2 * B2P_G + gi];
    m.nx = tab[3 * B2P_G + gi];
    m.ny = tab[4 * B2P_G + gi];
    m.off = CAND_BV0 + tab[5 * B2P_G + gi];
    m.field = cand_tab_byte(tab, 6 * B2P_G + B2P_C / 4, c);
    m.redo = ((tab[B2P_INTS - 1] >> c) & 1) != 0;
    return m;
}

// the two blocks of a half-overlapping grid (half block size 1 << sh) that contain ME pixel x, clamped: xy = (the one
// whose centre is nearer (ties: the lower index), the other) (splat::block_cover)
int2 cand_cover(int x, int first, int n, int sh)
{
    const int j = (x - first) >> sh;
    int a = j < 0 ? 0 : (j > n - 1 ? n - 1 : j), b = j - 1 < 0 ? 0 : (j - 1 > n - 1 ? n - 1 : j - 1);
    int da = 2 * x + 1 - 2 * first - ((2 * a + 2) << sh), db = 2 * x + 1 - 2 * first - ((2 * b + 2) << sh);
    da = da < 0 ? -da : da;
    db = db < 0 ? -db : db;
    return db < da || (db == da && b < a) ? int2(b, a) : int2(a, b);
}
int2 cand_cover_x(CandMap m, int x) { return cand_cover(x, m.fx, m.nx, m.sh); }
int2 cand_cover_y(CandMap m, int y) { return cand_cover(y, m.fy, m.ny, m.sh); }

// the element index of candidate m's vector (x, x + 1: vx, vy) from the covering blocks of the pixel
int cand_index(CandMap m, int2 cx, int2 cy)
{
    const int bx = (m.field & 1) != 0 ? cx.y : cx.x, by = m.field >= 2 ? cy.y : cy.x;
    return m.off + 2 * (by * m.nx + bx);
}

int cand_rep_strips_x(int w) { return (w + REP_W - 1) / REP_W; }

// the table index of the strip of ME pixel (x, y) (+ c: the entry of candidate c)
int cand_rep_strip(int w, int x, int y) { return ((y / REP_H) * cand_rep_strips_x(w) + x / REP_W) * B2P_C; }

// the first copy of candidate c at ME pixel (x, y); use_rep == 0: no table, every candidate is its own
int cand_rep_at(StructuredBuffer<int> crep, int use_rep, int w, int x, int y, int c)
{
    if (use_rep == 0)
        return c;
    return crep[cand_rep_strip(w, x, y) + c];
}
