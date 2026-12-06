import heapq
import struct
from collections.abc import Iterator
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

HUFFMAN_MAGIC = b"COMPRESSED_HUFFMAN"
_HEADER = struct.Struct(f"<{len(HUFFMAN_MAGIC)}siiI")
_BLOCK_SYMBOLS = 1 << 17
_MAX_LENGTH = 16


def _blocks(count: int) -> Iterator[slice]:
    block_size = count // max(1, count // _BLOCK_SYMBOLS)
    start = 0
    while start < count:
        remaining = count - start
        end = count if remaining < 2 * block_size else start + block_size
        yield slice(start, end)
        start = end


def _code_lengths(frequencies: npt.NDArray) -> bytearray:
    used = np.flatnonzero(frequencies).tolist()
    used.sort(key=lambda symbol: -int(frequencies[symbol]))
    lengths = bytearray(len(frequencies))
    if len(used) == 1:
        lengths[used[0]] = 1
        return lengths

    parents = [0] * (2 * len(used) - 1)
    queue = [(int(frequencies[symbol]), node) for node, symbol in enumerate(used)]
    heapq.heapify(queue)
    for parent in range(len(used), len(parents)):
        left_count, left = heapq.heappop(queue)
        right_count, right = heapq.heappop(queue)
        parents[left] = parents[right] = parent
        heapq.heappush(queue, (left_count + right_count, parent))

    depths = [0] * len(parents)
    for node in range(len(parents) - 2, -1, -1):
        depths[node] = depths[parents[node]] + 1

    counts = [0] * (max(depths) + 1)
    for depth in depths[: len(used)]:
        counts[depth] += 1

    for length in range(len(counts) - 1, _MAX_LENGTH, -1):
        while counts[length]:
            shorter = length - 2
            while not counts[shorter]:
                shorter -= 1
            counts[length] -= 2
            counts[length - 1] += 1
            counts[shorter + 1] += 2
            counts[shorter] -= 1

    symbols = iter(used)
    for length, count in enumerate(counts[1 : _MAX_LENGTH + 1], start=1):
        for _ in range(count):
            lengths[next(symbols)] = length
    return lengths


def _canonical_codes(lengths: bytes | bytearray) -> Iterator[tuple[int, int, int]]:
    counts = [0] * (_MAX_LENGTH + 1)
    for length in lengths:
        if length:
            counts[length] += 1

    next_code = [0] * (_MAX_LENGTH + 1)
    for length in range(1, len(next_code)):
        next_code[length] = (next_code[length - 1] + counts[length - 1]) << 1

    for symbol, length in enumerate(lengths):
        if length:
            yield symbol, next_code[length], length
            next_code[length] += 1


def encode_huffman(values: npt.NDArray) -> Iterator[bytes]:
    for block in _blocks(values.size):
        symbols = values[block].astype(np.int32)
        lo = int(symbols.min())
        symbols -= lo
        lengths = _code_lengths(np.bincount(symbols))

        codes = np.zeros(len(lengths), dtype=np.uint16)
        for symbol, code, length in _canonical_codes(lengths):
            codes[symbol] = code << (_MAX_LENGTH - length)

        symbol_lengths = np.frombuffer(lengths, dtype=np.uint8)[symbols]
        code_bytes = codes[symbols].astype(">u2", copy=False).view(np.uint8)
        bits = np.unpackbits(code_bytes).reshape(-1, _MAX_LENGTH)
        payload = np.packbits(bits[np.arange(_MAX_LENGTH) < symbol_lengths[:, None]])

        yield _HEADER.pack(HUFFMAN_MAGIC, lo, lo + len(lengths) - 1, payload.size)
        yield bytes(lengths)
        yield payload.tobytes()


def _read_block(stream: BinaryIO, count: int, bounds: np.iinfo) -> list[int]:
    header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise EOFError("Unexpected end of file in Huffman block header")
    magic, lo, hi, payload_size = _HEADER.unpack(header)
    if magic != HUFFMAN_MAGIC:
        raise ValueError("Invalid Huffman block magic")
    if not bounds.min <= lo <= hi <= bounds.max:
        raise ValueError("Invalid Huffman symbol range")
    if not (count + 7) // 8 <= payload_size <= (count * _MAX_LENGTH + 7) // 8:
        raise ValueError("Invalid Huffman payload size")

    alphabet_size = hi - lo + 1
    lengths = stream.read(alphabet_size)
    if len(lengths) != alphabet_size:
        raise EOFError("Unexpected end of file in Huffman code lengths")
    table_bits = max(lengths)
    if not 1 <= table_bits <= _MAX_LENGTH:
        raise ValueError("Invalid Huffman code length")
    table_size = 1 << table_bits
    occupied = sum(1 << (table_bits - length) for length in lengths if length)
    if occupied != table_size and (table_bits, occupied) != (1, 1):
        raise ValueError("Invalid Huffman code table")

    table = [(0, 0)] * table_size
    for symbol, code, length in _canonical_codes(lengths):
        width = 1 << (table_bits - length)
        start = code * width
        table[start : start + width] = [(lo + symbol, length)] * width

    payload = stream.read(payload_size)
    if len(payload) != payload_size:
        raise EOFError("Unexpected end of file in Huffman payload")

    values = []
    accumulator = 0
    buffered_bits = 0
    pos = 0
    mask = table_size - 1
    for _ in range(count):
        if buffered_bits < table_bits:
            # Lookahead into the final word may include synthetic zero bytes.
            chunk = payload[pos : pos + 8].ljust(8, b"\x00")
            accumulator &= (1 << buffered_bits) - 1
            accumulator = (accumulator << 64) | int.from_bytes(chunk, "big")
            buffered_bits += 64
            pos += 8

        value, length = table[(accumulator >> (buffered_bits - table_bits)) & mask]
        if not length:
            raise ValueError("Invalid Huffman code in payload")
        values.append(value)
        buffered_bits -= length

    unused_bits = (payload_size - pos) * 8 + buffered_bits
    if not 0 <= unused_bits < 8:
        raise ValueError("Huffman payload does not match the expected symbol count")
    return values


def read_huffman(stream: BinaryIO, dtype: np.dtype, count: int) -> npt.NDArray:
    values = np.empty(count, dtype=dtype)
    bounds = np.iinfo(dtype)
    for block in _blocks(count):
        values[block] = _read_block(stream, block.stop - block.start, bounds)
    return values
