"""Extract active feature IDs from raw positions on the GPU, instead of on the loader's CPU threads.

Must produce the same IDs as the extractors in cpp/training_data_loader.cpp; only their order within
a row differs."""

import functools

import torch

from model.cupy_utils import HAS_CUPY, compile_kernel, cupy_stream

if HAS_CUPY:
    import cupy as cp

# Supported features: kernel macro and number of inputs.
_FEATURES = {
    "Full_Threats": ("THREATS", 59808),
    "PP_3Wide": ("PAWN_PAIRS", 4560),
    "K32H3": ("KING_PIECES", 73728),
}

_THREADS_PER_BLOCK = 256

_SRC = r"""
typedef unsigned long long u64;

// The body runs once per set bit, lowest first.
#define FOR_BITS(sq, bits) \
    for (u64 left_##sq = (bits); left_##sq; left_##sq &= left_##sq - 1) \
        if (const int sq = __ffsll(left_##sq) - 1; true)

__device__ __forceinline__ u64 flip_ranks(u64 x) {
    return (u64) __byte_perm((unsigned) x, 0, 0x0123) << 32
         | __byte_perm((unsigned) (x >> 32), 0, 0x0123);
}

// Slider attacks both ways along one line (o ^ (o - 2r)).
__device__ __forceinline__ u64 line_attacks(u64 occupied, int sq, u64 line) {
    const u64 o = occupied & line;
    return ((o - (2ull << sq)) ^ __brevll(__brevll(o) - (2ull << (63 - sq)))) & line;
}

// One thread per row: a position seen from one perspective.
// planes: Board::piecePlanes() of every position.
// out: white rows, black rows (filled with -1 by the caller), layer-stack indices.
extern "C" __global__ void
expand_positions(const u64* planes, const int* stacks, int* out, int batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * batch)
        return;
    const int  row   = i >> 1;
    const bool black = i & 1;

    u64 theirs = planes[4 * row];
    u64 t0 = planes[4 * row + 1], t1 = planes[4 * row + 2], t2 = planes[4 * row + 3];
    if (black)
        theirs = (t0 | t1 | t2) & ~theirs;

    // Orient the board: own side at the bottom, own king on files e-h.
    const bool mirror = (t1 & t2 & ~theirs) & 0x0f0f0f0f0f0f0f0full;
    if (mirror) {
        theirs = __brevll(theirs);
        t0 = __brevll(t0);
        t1 = __brevll(t1);
        t2 = __brevll(t2);
    }
    if (mirror != black) {
        theirs = flip_ranks(theirs);
        t0 = flip_ranks(t0);
        t1 = flip_ranks(t1);
        t2 = flip_ranks(t2);
    }

    const u64 occupied = t0 | t1 | t2;
    const u64 pawns    = t0 & ~t1 & ~t2;
    const u64 knights  = t1 & ~t0 & ~t2;
    const u64 bishops  = t0 & t1;
    const u64 rooks    = t2 & ~t0 & ~t1;
    const u64 queens   = t0 & t2;

    int*       o   = out + ((size_t) black * batch + row) * MAX_ACTIVE;
    int* const end = o + MAX_ACTIVE;

#define BIT(plane, sq) ((int) ((plane) >> (sq)) & 1)
#define TYPE(sq) (BIT(t0, sq) + 2 * BIT(t1, sq) + 4 * BIT(t2, sq) - 1)
#define EMIT(id) do { if (o < end) *o++ = (id); } while (0)

#ifdef THREATS
    for (int c = 0; c < 2; ++c) {
        const u64 side = c ? theirs : ~theirs;

        // Pawns threaten only knights and rooks here.
        FOR_BITS(from, pawns & side) {
            const u64 pseudo = PAWN[c][from];
            FOR_BITS(to, pseudo & (knights | rooks)) {
                const int target = 2 * BIT(theirs, to) + (TYPE(to) >> 1);
                EMIT(THREATS + THREAT_BASE[c * 5] + target * THREAT_SIZE[c * 5]
                     + THREAT_FROM[c ? 5 : 0][from] + __popcll(pseudo & ((1ull << to) - 1)));
            }
        }

        FOR_BITS(from, (knights | bishops | rooks | queens) & side) {
            const int type = TYPE(from);
            u64 pseudo = 0, attacks = 0;
            if (type == 1)
                pseudo = attacks = KNIGHT[from];
            if (type == 2 || type == 4) {
                pseudo |= LINES[2][from] | LINES[3][from];
                attacks |= line_attacks(occupied, from, LINES[2][from])
                         | line_attacks(occupied, from, LINES[3][from]);
            }
            if (type == 3 || type == 4) {
                pseudo |= LINES[0][from] | LINES[1][from];
                attacks |= line_attacks(occupied, from, LINES[0][from])
                         | line_attacks(occupied, from, LINES[1][from]);
            }

            // Only knights and queens threaten queens.
            const int types = type == 1 || type == 4 ? 5 : 4;
            attacks &= pawns | knights | bishops | rooks | (types == 5 ? queens : 0);
            // Two pieces of one type attack each other: counted from the higher square only.
            const u64 same = type == 1 ? knights : type == 2 ? bishops : type == 3 ? rooks : queens;
            attacks &= ~(same & ~((1ull << from) - 1));

            const int size = THREAT_SIZE[c * 5 + type];
            const int base = THREATS + THREAT_BASE[c * 5 + type] + THREAT_FROM[type][from];
            FOR_BITS(to, attacks)
                EMIT(base + (types * BIT(theirs, to) + TYPE(to)) * size
                     + __popcll(pseudo & ((1ull << to) - 1)));
        }
    }
#endif

#ifdef PAWN_PAIRS
    // Pairs of pawns on the same or adjacent files.
    FOR_BITS(a, pawns) {
        const u64 file  = 0x0101010101010101ull << (a & 7);
        const u64 files = file | (file & ~0x0101010101010101ull) >> 1
                        | (file & ~0x8080808080808080ull) << 1;
        const int id_a = 48 * BIT(theirs, a) + a - 8;
        FOR_BITS(b, pawns & files & ((1ull << a) - 1)) {
            const int id_b = 48 * BIT(theirs, b) + b - 8;
            const int hi = max(id_a, id_b), lo = min(id_a, id_b);
            EMIT(PAWN_PAIRS + hi * (hi - 1) / 2 + lo);
        }
    }
#endif

#ifdef KING_PIECES
    {
        const int king   = __ffsll(t1 & t2 & ~theirs) - 1;
        const int state  = (queens & theirs) ? 2 : ((rooks | queens) != 0);
        const int bucket = 32 * state + 4 * (7 - (king >> 3)) + 7 - (king & 7);
        FOR_BITS(sq, occupied)
            EMIT(KING_PIECES + 768 * bucket + 64 * (2 * TYPE(sq) + BIT(theirs, sq)) + sq);
    }
#endif

    if (!black)
        out[2 * (size_t) batch * MAX_ACTIVE + row] = stacks[row];
}
"""


def _targets(square: int, steps: list[tuple[int, int]], slide: bool) -> int:
    """Bitboard reached from ``square`` by (file, rank) steps on an empty board."""
    bits = 0
    for file_step, rank_step in steps:
        file, rank = square % 8 + file_step, square // 8 + rank_step
        while 0 <= file < 8 and 0 <= rank < 8:
            bits |= 1 << (8 * rank + file)
            if not slide:
                break
            file += file_step
            rank += rank_step
    return bits


def _c_array(ctype: str, name: str, rows: list[list[int]]) -> str:
    suffix = "ull" if ctype == "unsigned long long" else ""
    body = ",".join("{" + ",".join(f"{v}{suffix}" for v in row) + "}" for row in rows)
    return f"__constant__ {ctype} {name}[{len(rows)}][{len(rows[0])}] = {{{body}}};\n"


def _tables() -> str:
    """Attack tables and the index layout of Full_Threats, as CUDA constants."""
    squares = range(64)
    axes = [(0, 1), (1, 0), (1, 1), (1, -1)]
    lines = [
        [_targets(sq, [(f, r), (-f, -r)], slide=True) for sq in squares]
        for f, r in axes
    ]
    knight_steps = [(f, r) for f in (-2, -1, 1, 2) for r in (-2, -1, 1, 2)]
    knight_steps = [(f, r) for f, r in knight_steps if abs(f) != abs(r)]
    knight = [_targets(sq, knight_steps, slide=False) for sq in squares]
    pawn = [
        [
            _targets(sq, [(-1, r), (1, r)], slide=False) if 8 <= sq < 56 else 0
            for sq in squares
        ]
        for r in (1, -1)
    ]
    rook = [a | b for a, b in zip(lines[0], lines[1])]
    bishop = [a | b for a, b in zip(lines[2], lines[3])]
    queen = [a | b for a, b in zip(rook, bishop)]

    # Per attacker: how many (from, to) pairs come before each from square, and in total.
    before: list[list[int]] = []
    totals: list[int] = []
    for attacks in (pawn[0], knight, bishop, rook, queen, pawn[1]):
        total = 0
        before.append([])
        for bits in attacks:
            before[-1].append(total)
            total += bits.bit_count()
        totals.append(total)

    # One block of pairs per target piece that the attacker distinguishes.
    base: list[int] = []
    size: list[int] = []
    num_inputs = 0
    for color in range(2):
        for piece_type, num_targets in enumerate((4, 10, 8, 8, 10)):
            base.append(num_inputs)
            size.append(totals[5 if color and piece_type == 0 else piece_type])
            num_inputs += num_targets * size[-1]
    assert num_inputs == _FEATURES["Full_Threats"][1]

    return (
        _c_array("unsigned long long", "LINES", lines)
        + _c_array("unsigned long long", "PAWN", pawn)
        + _c_array("unsigned long long", "KNIGHT_ROWS", [knight])
        + _c_array("int", "THREAT_FROM", before)
        + _c_array("int", "THREAT_ROWS", [base, size])
        + "#define KNIGHT KNIGHT_ROWS[0]\n"
        + "#define THREAT_BASE THREAT_ROWS[0]\n"
        + "#define THREAT_SIZE THREAT_ROWS[1]\n"
    )


@functools.cache
def _source(feature_set: str, max_active: int) -> str:
    defines = [f"#define MAX_ACTIVE {max_active}\n"]
    offset = 0
    for name in feature_set.split("+"):
        macro, num_inputs = _FEATURES[name]
        defines.append(f"#define {macro} {offset}\n")
        offset += num_inputs
    return "".join(defines) + _tables() + _SRC


def supports(feature_set: str) -> bool:
    """Whether expand_positions() can extract every feature of ``feature_set``."""
    names = feature_set.split("+")
    return (
        HAS_CUPY
        and len(set(names)) == len(names)
        and all(name in _FEATURES for name in names)
    )


@torch.compiler.disable
def expand_positions(
    feature_set: str, packed: torch.Tensor, batch_size: int, max_active: int
) -> torch.Tensor:
    """White rows, black rows (padded with -1) and layer-stack indices from the ``packed`` block of
    a raw_positions batch, on the current CUDA stream."""
    if packed.dtype != torch.int32 or packed.shape != (9 * batch_size,):
        raise ValueError("packed must hold 9 int32 values per position")
    output = torch.full(
        (batch_size * (2 * max_active + 1),),
        -1,
        dtype=torch.int32,
        device=packed.device,
    )
    if batch_size:
        planes = packed.data_ptr()
        stacks = planes + 8 * batch_size * packed.element_size()
        with cupy_stream(packed.device):
            kernel = compile_kernel(
                ("expand_positions", feature_set, max_active),
                _source(feature_set, max_active),
                "expand_positions",
                options=("-std=c++17",),
            )
            kernel(
                (-(-2 * batch_size // _THREADS_PER_BLOCK),),
                (_THREADS_PER_BLOCK,),
                (
                    cp.uintp(planes),
                    cp.uintp(stacks),
                    cp.uintp(output.data_ptr()),
                    cp.int32(batch_size),
                ),
            )
    return output
