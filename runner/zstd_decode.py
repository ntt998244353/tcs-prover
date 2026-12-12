"""Pure-Python Zstandard decoder (RFC 8878), standard library only.

Written for TCS Prover to read the payload shards of Codex rollout traces, but
it is a general decoder for every frame the format allows, except frames that
need a dictionary.

Public API
----------
``ZstdError``
    Raised for corrupt or unsupported data.  A subclass of ``ValueError``.
``decompress(data) -> bytes``
    Decode every frame of ``data``.  Concatenated frames and skippable frames
    are allowed.  Raises ``ZstdError`` if the input is truncated or corrupt, or
    if a content checksum fails.
``decompress_prefix(data) -> (decoded, sealed)``
    Decode a file that may still be being written.  ``decoded`` is the output
    of every complete block; it stops at the first block that is cut off.
    ``sealed`` is True only when every frame ended properly: the last block was
    seen and the checksum, if present, verified.  Truncation at any byte never
    raises; corruption that is not truncation raises ``ZstdError``.
``StreamDecoder``
    Resumable decoder.  ``feed(data)`` appends input and returns the output of
    every block that is now complete; the input of an unfinished block is kept
    until more bytes arrive.  ``sealed`` is True when the input fed so far ends
    exactly at the end of a complete frame.  The decoder keeps the match window
    of the open frame (about the window size), the entropy tables, the repeat
    offsets and the pending bytes of at most one block.

Limits: frames whose window is larger than ``MAX_WINDOW_SIZE`` (2 GiB) are
rejected, and so are frames with a non-zero dictionary ID.

Speed: Huffman-coded literals, most of the work on JSON with base64 payloads,
are decoded with lookup tables that give every whole code in a window of bits
at once (``_Huffman.multi_table``).  The content checksum (XXH64) is computed
with the four lanes packed into one integer.
"""

import struct

__all__ = ["ZstdError", "StreamDecoder", "decompress", "decompress_prefix"]


class ZstdError(ValueError):
    """Corrupt or unsupported Zstandard data."""


# Exceptions that corrupt input could raise from deep inside the decoder if an
# explicit check were missing; feed() reports them as ZstdError.
_DEFENSIVE_ERRORS = (IndexError, KeyError, ValueError, OverflowError,
                     struct.error)


MAX_WINDOW_SIZE = 1 << 31
_BLOCK_SIZE_MAX = 1 << 17           # 128 KiB
_FRAME_MAGIC = 0xFD2FB528
_FRAME_MAGIC_BYTES = b"\x28\xb5\x2f\xfd"
_SKIP_TAIL_BYTES = b"\x2a\x4d\x18"  # bytes 1..3 of a skippable-frame magic

# ---------------------------------------------------------------------------
# Sequence code tables (RFC 8878 section 3.1.1.3.2.1.1)

_LL_BASE = list(range(16)) + [
    16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096,
    8192, 16384, 32768, 65536]
_LL_BITS = [0] * 16 + [1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12,
                       13, 14, 15, 16]
_ML_BASE = list(range(3, 35)) + [
    35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051,
    4099, 8195, 16387, 32771, 65539]
_ML_BITS = [0] * 32 + [1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12,
                       13, 14, 15, 16]
_OF_BASE = [1 << c for c in range(32)]
_OF_BITS = list(range(32))

# Indexed by kind: 0 = literal lengths, 1 = offsets, 2 = match lengths.
_KIND_BASE = (_LL_BASE, _OF_BASE, _ML_BASE)
_KIND_BITS = (_LL_BITS, _OF_BITS, _ML_BITS)
_KIND_MAX_SYMBOL = (35, 31, 52)
_KIND_MAX_LOG = (9, 8, 9)
_KIND_NAME = ("literal length", "offset", "match length")

_LL_DEFAULT = [4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2,
               2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1]
_ML_DEFAULT = [1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1]
_OF_DEFAULT = [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, -1, -1, -1, -1, -1]

_BYTE = [bytes((i,)) for i in range(256)]
_MASKS = [(1 << i) - 1 for i in range(128)]


# ---------------------------------------------------------------------------
# FSE tables (RFC 8878 section 4.1)

def _read_ncount(src, pos, end, max_symbol, max_log):
    """Parse an FSE table description at src[pos:end].

    Returns (normalized counts, accuracy log, position after the description).
    The description is a forward little-endian bit stream.
    """
    avail = end - pos
    if avail <= 0:
        raise ZstdError("truncated FSE table description")
    take = avail if avail < 256 else 256
    v = int.from_bytes(src[pos:pos + take], "little")
    log = (v & 15) + 5
    if log > max_log:
        raise ZstdError("FSE accuracy log too large")
    bp = 4
    size = 1 << log
    remaining = size + 1
    threshold = size
    nbits = log + 1
    limit = max_symbol + 1
    norm = []
    prev0 = False
    while True:
        if prev0:
            while True:
                r = (v >> bp) & 3
                bp += 2
                if r:
                    norm.extend([0] * r)
                if r != 3:
                    break
                if len(norm) > limit:
                    break
            if len(norm) >= limit:
                break
        mx = 2 * threshold - 1 - remaining
        low = (v >> bp) & (threshold - 1)
        if low < mx:
            count = low
            bp += nbits - 1
        else:
            count = (v >> bp) & (2 * threshold - 1)
            if count >= threshold:
                count -= mx
            bp += nbits
        count -= 1
        if count >= 0:
            remaining -= count
        else:
            remaining += count
        norm.append(count)
        prev0 = not count
        if remaining < threshold:
            if remaining <= 1:
                break
            nbits = remaining.bit_length()
            threshold = 1 << (nbits - 1)
        if len(norm) >= limit:
            break
    if remaining != 1 or len(norm) > limit:
        raise ZstdError("corrupt FSE table description")
    used = (bp + 7) >> 3
    if used > avail:
        raise ZstdError("truncated FSE table description")
    return norm, log, pos + used


_spread_cache = {}


def _spread_positions(log, high):
    key = (log, high)
    order = _spread_cache.get(key)
    if order is None:
        size = 1 << log
        mask = size - 1
        step = (size >> 1) + (size >> 3) + 3
        order = []
        p = 0
        for _ in range(high + 1):
            order.append(p)
            p = (p + step) & mask
            while p > high:
                p = (p + step) & mask
        if p != 0:
            raise ZstdError("corrupt FSE table")
        _spread_cache[key] = order
    return order


def _fse_build(norm, log):
    """Decoding table: (symbol, number of bits, next-state base) per state."""
    size = 1 << log
    high = size - 1
    syms = [0] * size
    nxt = list(norm)
    for s, c in enumerate(norm):
        if c == -1:
            syms[high] = s
            high -= 1
            nxt[s] = 1
    seq = []
    for s, c in enumerate(norm):
        if c > 0:
            seq += [s] * c
    order = _spread_positions(log, high)
    if len(seq) != len(order):
        raise ZstdError("corrupt FSE table")
    for p, s in zip(order, seq):
        syms[p] = s
    nbits = [0] * size
    bases = [0] * size
    for u in range(size):
        s = syms[u]
        x = nxt[s]
        nxt[s] = x + 1
        nb = log + 1 - x.bit_length()
        nbits[u] = nb
        bases[u] = (x << nb) - size
    return syms, nbits, bases


def _seq_table(kind, norm, log):
    """Sequence decoding table for one kind.

    Each state maps to (value base, value extra bits, value mask,
    state bits, state mask, next-state base, value bits + state bits).
    """
    base_t = _KIND_BASE[kind]
    bits_t = _KIND_BITS[kind]
    syms, nbits, bases = _fse_build(norm, log)
    table = []
    for s, nb, nbase in zip(syms, nbits, bases):
        x = bits_t[s]
        table.append((base_t[s], x, (1 << x) - 1, nb, (1 << nb) - 1, nbase,
                      x + nb))
    return table


_seq_cache = {}


def _cached_seq_table(kind, norm, log):
    key = (kind, log, tuple(norm))
    table = _seq_cache.get(key)
    if table is None:
        table = _seq_table(kind, norm, log)
        if len(_seq_cache) >= 64:
            _seq_cache.clear()
        _seq_cache[key] = table
    return table


def _rle_seq_table(kind, sym):
    x = _KIND_BITS[kind][sym]
    return [(_KIND_BASE[kind][sym], x, (1 << x) - 1, 0, 0, 0, x)]


_RLE_TABLES = tuple(tuple(_rle_seq_table(k, s)
                          for s in range(_KIND_MAX_SYMBOL[k] + 1))
                    for k in range(3))
_PREDEFINED = (
    (_seq_table(0, _LL_DEFAULT, 6), 6),
    (_seq_table(1, _OF_DEFAULT, 5), 5),
    (_seq_table(2, _ML_DEFAULT, 6), 6),
)


# ---------------------------------------------------------------------------
# Huffman literals (RFC 8878 section 4.2)

class _Huffman:
    """A literals prefix code.

    ``single`` has 2**max_bits entries (symbol byte, code length).  ``multi``
    has the same width but each entry holds every whole code that fits in it
    (bytes, bits used); it is built on first use and reused by treeless
    blocks.
    """

    __slots__ = ("max_bits", "single", "by_len", "multi")

    def __init__(self, weights):
        if len(weights) > 255:
            raise ZstdError("too many Huffman weights")
        total = 0
        for w in weights:
            if w > 12:
                raise ZstdError("Huffman weight too large")
            if w:
                total += 1 << (w - 1)
        if not total:
            raise ZstdError("corrupt Huffman weights")
        max_bits = total.bit_length()
        if max_bits > 12:
            raise ZstdError("Huffman code too long")
        rest = (1 << max_bits) - total
        if rest & (rest - 1):
            raise ZstdError("corrupt Huffman weights")
        weights = list(weights)
        weights.append(rest.bit_length())
        by_len = [[] for _ in range(max_bits + 1)]
        for s, w in enumerate(weights):
            if w:
                by_len[max_bits + 1 - w].append(s)
        n1 = len(by_len[max_bits])
        if n1 < 2 or n1 & 1:
            raise ZstdError("corrupt Huffman weights")
        single = []
        for length in range(max_bits, 0, -1):
            span = 1 << (max_bits - length)
            for s in by_len[length]:
                single += [(_BYTE[s], length)] * span
        self.max_bits = max_bits
        self.single = single
        self.by_len = by_len
        self.multi = None

    def multi_table(self):
        table = self.multi
        if table is None:
            table = self.multi = self._build_multi()
        return table

    def _build_multi(self):
        # tabs[w][x] decodes every whole code at the top of the w-bit window x.
        # Codes come in code order (longest first, then by symbol), so the
        # table for width w is a run of empty entries for the codes longer
        # than w, followed by one block per shorter code.
        m = self.max_bits
        by_len = self.by_len
        empty = (b"", 0)
        tabs = [[empty]]
        for w in range(1, m + 1):
            # Codes longer than w cover the first `longer` entries of the
            # m-bit table, a multiple of 2**(m - w).
            longer = 0
            for length in range(w + 1, m + 1):
                longer += len(by_len[length]) << (m - length)
            t = [empty] * (longer >> (m - w))
            for length in range(w, 0, -1):
                syms = by_len[length]
                if syms:
                    if w == length:
                        t += [(_BYTE[s], length) for s in syms]
                    else:
                        sub = tabs[w - length]
                        t += [(_BYTE[s] + b, length + k)
                              for s in syms for b, k in sub]
            tabs.append(t)
        return tabs[m]

def _read_huffman(src, pos, end):
    """Parse a Huffman tree description; return (_Huffman, new position)."""
    if pos >= end:
        raise ZstdError("truncated Huffman tree description")
    hb = src[pos]
    pos += 1
    if hb >= 128:
        count = hb - 127
        nbytes = (count + 1) >> 1
        if pos + nbytes > end:
            raise ZstdError("truncated Huffman weights")
        weights = []
        for b in src[pos:pos + nbytes]:
            weights.append(b >> 4)
            weights.append(b & 15)
        del weights[count:]
        pos += nbytes
    else:
        if pos + hb > end:
            raise ZstdError("truncated Huffman weights")
        weights = _fse_weights(src, pos, pos + hb)
        pos += hb
    return _Huffman(weights), pos


def _fse_weights(src, pos, end):
    """Decode FSE-compressed Huffman weights at src[pos:end].

    Two interleaved states share one table; decoding stops when a state
    update reads past the start of the bit stream, after emitting the other
    state's symbol (RFC 8878 section 4.2.1.2).
    """
    if end <= pos:
        raise ZstdError("empty Huffman weights")
    norm, log, p = _read_ncount(src, pos, end, 255, 6)
    syms, nbits, bases = _fse_build(norm, log)
    if p >= end:
        raise ZstdError("missing Huffman weights bit stream")
    last = src[end - 1]
    if not last:
        raise ZstdError("Huffman weights bit stream has no end mark")
    pad = 32
    v = int.from_bytes(src[p:end], "little") << pad
    bp = ((end - p) << 3) - 9 + last.bit_length() + pad
    mask = (1 << log) - 1
    bp -= log
    s1 = (v >> bp) & mask
    bp -= log
    s2 = (v >> bp) & mask
    out = []
    while True:
        out.append(syms[s1])
        k = nbits[s1]
        bp -= k
        s1 = bases[s1] + ((v >> bp) & ((1 << k) - 1))
        if bp < pad:
            out.append(syms[s2])
            break
        out.append(syms[s2])
        k = nbits[s2]
        bp -= k
        s2 = bases[s2] + ((v >> bp) & ((1 << k) - 1))
        if bp < pad:
            out.append(syms[s1])
            break
        if len(out) > 255:
            break
    if len(out) > 255:
        raise ZstdError("too many Huffman weights")
    return out


# Literal sections shorter than this decode with the one-symbol table; longer
# ones build (or reuse) the multi-symbol table.
_MULTI_MIN_LITERALS = 1024
_REFILL_BYTES = 16


def _huf_stream(src, start, end, huf, table, count):
    """Decode one Huffman stream src[start:end] holding ``count`` symbols."""
    if end <= start:
        raise ZstdError("empty Huffman stream")
    last = src[end - 1]
    if not last:
        raise ZstdError("Huffman stream has no end mark")
    skip = 9 - last.bit_length()              # zero padding and the end mark
    return _huf_stream_py(src, start, end, huf, table, count, skip)


def _huf_stream_py(src, start, end, huf, table, count, skip):
    """Pure-Python decoding of a Huffman stream from reading bit `skip` on.

    The stream is read backwards: reading bit i is bit (8 * len - 1 - i) of
    the little-endian integer src[start:end].  `table` is huf.single or
    huf.multi_table(); both are max_bits wide.
    """
    width = huf.max_bits
    unread = ((end - start) << 3) - skip
    parts = []
    if unread > 0:
        top = start + ((unread - 1) >> 3) + 1  # end of the bytes still needed
        bi = top - _REFILL_BYTES
        if bi < start:
            bi = start
        acc = int.from_bytes(src[bi:top], "little")
        nb = unread - ((bi - start) << 3)
        mask = (1 << width) - 1
        ap = parts.append
        from_bytes = int.from_bytes
        while True:
            if bi > start and nb < 64:
                k = bi - start
                if k > _REFILL_BYTES:
                    k = _REFILL_BYTES
                acc = ((acc & ((1 << nb) - 1)) << (k << 3)) | from_bytes(
                    src[bi - k:bi], "little")
                bi -= k
                nb += k << 3
            it = nb // width
            if not it:
                break
            sh = nb - width
            for _ in range(it):
                c, b = table[(acc >> sh) & mask]
                sh -= b
                ap(c)
            nb = sh + width
        # Fewer than `width` bits remain: finish one code at a time.
        if nb:
            single = huf.single
            acc &= (1 << nb) - 1
            while nb > 0:
                c, b = single[acc << (width - nb)]
                if b > nb:
                    raise ZstdError("Huffman stream overrun")
                ap(c)
                nb -= b
                acc &= (1 << nb) - 1
    data = b"".join(parts)
    if len(data) != count:
        raise ZstdError("Huffman stream size mismatch")
    return data


def _huf_literals(src, pos, end, huf, regen, streams):
    if regen >= _MULTI_MIN_LITERALS:
        table = huf.multi_table()
    else:
        table = huf.single
    if streams == 1:
        return _huf_stream(src, pos, end, huf, table, regen)
    if regen < 6 or end - pos < 10:
        raise ZstdError("corrupt 4-stream literals")
    s1 = src[pos] | (src[pos + 1] << 8)
    s2 = src[pos + 2] | (src[pos + 3] << 8)
    s3 = src[pos + 4] | (src[pos + 5] << 8)
    seg = (regen + 3) >> 2
    e0 = pos + 6
    e1 = e0 + s1
    e2 = e1 + s2
    e3 = e2 + s3
    if e3 >= end:
        raise ZstdError("corrupt 4-stream jump table")
    return b"".join((
        _huf_stream(src, e0, e1, huf, table, seg),
        _huf_stream(src, e1, e2, huf, table, seg),
        _huf_stream(src, e2, e3, huf, table, seg),
        _huf_stream(src, e3, end, huf, table, regen - 3 * seg),
    ))


# ---------------------------------------------------------------------------
# Blocks

class _Frame:
    """State of one open zstd frame."""

    __slots__ = ("window", "content_size", "has_checksum", "block_max",
                 "trim_at", "hist", "base", "produced", "hashed", "xxh",
                 "huf", "tables", "reps", "last_seen")

    def __init__(self, window, content_size, has_checksum):
        self.window = window
        self.content_size = content_size
        self.has_checksum = has_checksum
        self.block_max = min(window, _BLOCK_SIZE_MAX)
        # The history is trimmed back to `window` bytes once it exceeds
        # `trim_at`, so a trim moves at most 1/16 of the window per window.
        self.trim_at = window + max(4 * _BLOCK_SIZE_MAX, window >> 4)
        self.hist = bytearray()   # last bytes of the frame's output
        self.base = 0             # frame position of hist[0]
        self.produced = 0         # frame output so far
        self.hashed = 0           # frame bytes already fed to the checksum
        self.xxh = None
        self.huf = None
        self.tables = [None, None, None]
        self.reps = (1, 4, 8)
        self.last_seen = False


def _seq_tab(blk, p, n, mode, kind, fr):
    if mode == 0:
        entry = _PREDEFINED[kind]
    elif mode == 1:
        if p >= n:
            raise ZstdError("truncated RLE sequence table")
        s = blk[p]
        p += 1
        if s > _KIND_MAX_SYMBOL[kind]:
            raise ZstdError("bad %s code" % _KIND_NAME[kind])
        entry = (_RLE_TABLES[kind][s], 0)
    elif mode == 2:
        norm, log, p = _read_ncount(blk, p, n, _KIND_MAX_SYMBOL[kind],
                                    _KIND_MAX_LOG[kind])
        entry = (_cached_seq_table(kind, norm, log), log)
    else:
        entry = fr.tables[kind]
        if entry is None:
            raise ZstdError("repeat %s table with no previous table"
                            % _KIND_NAME[kind])
    fr.tables[kind] = entry
    return entry[0], entry[1], p


def _decode_compressed_block(blk, fr):
    """Decode a compressed block (bytes) and append its output to fr.hist."""
    n = len(blk)
    hist = fr.hist
    bmax = fr.block_max
    if n < 2:
        raise ZstdError("compressed block too small")
    b0 = blk[0]
    ltype = b0 & 3
    sf = (b0 >> 2) & 3
    # -- literals section
    if ltype < 2:
        if not sf & 1:
            lsize = b0 >> 3
            p = 1
        elif sf == 1:
            lsize = (b0 >> 4) | (blk[1] << 4)
            p = 2
        else:
            if n < 3:
                raise ZstdError("truncated literals header")
            lsize = (b0 >> 4) | (blk[1] << 4) | (blk[2] << 12)
            p = 3
        if lsize > bmax:
            raise ZstdError("literals larger than a block")
        if ltype == 0:
            if p + lsize > n:
                raise ZstdError("truncated raw literals")
            lit = blk[p:p + lsize]
            p += lsize
        else:
            if p >= n:
                raise ZstdError("truncated RLE literals")
            lit = blk[p:p + 1] * lsize
            p += 1
    else:
        hl = 3 if sf < 2 else sf + 2
        if n < hl:
            raise ZstdError("truncated literals header")
        hv = int.from_bytes(blk[:hl], "little")
        if hl == 3:
            regen = (hv >> 4) & 0x3FF
            csize = (hv >> 14) & 0x3FF
        elif hl == 4:
            regen = (hv >> 4) & 0x3FFF
            csize = (hv >> 18) & 0x3FFF
        else:
            regen = (hv >> 4) & 0x3FFFF
            csize = (hv >> 22) & 0x3FFFF
        if regen > bmax:
            raise ZstdError("literals larger than a block")
        p = hl
        lend = p + csize
        if lend > n:
            raise ZstdError("literals exceed the block")
        if ltype == 2:
            huf, p = _read_huffman(blk, p, lend)
            fr.huf = huf
        else:
            huf = fr.huf
            if huf is None:
                raise ZstdError("treeless literals with no previous Huffman table")
        lit = _huf_literals(blk, p, lend, huf, regen, 1 if sf == 0 else 4)
        p = lend
    # -- sequences section header
    if p >= n:
        raise ZstdError("missing sequences section")
    b0 = blk[p]
    if b0 < 128:
        nseq = b0
        p += 1
    elif b0 < 255:
        if p + 2 > n:
            raise ZstdError("truncated sequences header")
        nseq = ((b0 - 128) << 8) + blk[p + 1]
        p += 2
    else:
        if p + 3 > n:
            raise ZstdError("truncated sequences header")
        nseq = blk[p + 1] + (blk[p + 2] << 8) + 0x7F00
        p += 3
    if not nseq:
        if p != n:
            raise ZstdError("data after an empty sequences section")
        hist += lit
        return
    if p >= n:
        raise ZstdError("truncated sequences header")
    modes = blk[p]
    p += 1
    if modes & 3:
        raise ZstdError("reserved bits set in sequences header")
    llt, llog, p = _seq_tab(blk, p, n, modes >> 6, 0, fr)
    oft, olog, p = _seq_tab(blk, p, n, (modes >> 4) & 3, 1, fr)
    mlt, mlog, p = _seq_tab(blk, p, n, (modes >> 2) & 3, 2, fr)
    # -- sequences bit stream: blk[p:n], read backwards
    if p >= n:
        raise ZstdError("missing sequences bit stream")
    last = blk[n - 1]
    if not last:
        raise ZstdError("sequences bit stream has no end mark")
    from_bytes = int.from_bytes
    k = n - p
    if k > 32:
        k = 32
    bi = n - k
    acc = from_bytes(blk[bi:n], "little")
    nb = (k << 3) - 9 + last.bit_length()
    pad = 0
    if nb < 96:
        if bi > p:
            k = bi - p
            acc = (((acc & ((1 << nb) - 1)) << (k << 3))
                   | from_bytes(blk[p:bi], "little"))
            nb += k << 3
            bi = p
        if nb < 96:
            acc <<= 256
            nb += 256
            pad += 256
    nb -= llog
    sl = (acc >> nb) & ((1 << llog) - 1)
    nb -= olog
    so = (acc >> nb) & ((1 << olog) - 1)
    nb -= mlog
    sm = (acc >> nb) & ((1 << mlog) - 1)

    window = fr.window
    r1, r2, r3 = fr.reps
    lp = 0
    blim = len(hist) + bmax
    masks = _MASKS
    for _ in range(nseq):
        if nb < 96:
            if bi - p >= 32:
                acc = (((acc & ((1 << nb) - 1)) << 256)
                       | from_bytes(blk[bi - 32:bi], "little"))
                bi -= 32
                nb += 256
            else:
                k = bi - p
                acc = ((((acc & ((1 << nb) - 1)) << (k << 3))
                        | from_bytes(blk[p:bi], "little")) << 256)
                nb += (k << 3) + 256
                pad += 256
                bi = p
        llb, llx, llm, lln, llnm, lls, llt_ = llt[sl]
        mlb, mlx, mlm, mln, mlnm, mls, mlt_ = mlt[sm]
        ofb, ofx, ofm, ofn, ofnm, ofs, oft_ = oft[so]
        t = llt_ + mlt_ + oft_
        nb -= t
        x = (acc >> nb) & masks[t]
        so = ofs + (x & ofnm)
        x >>= ofn
        sm = mls + (x & mlnm)
        x >>= mln
        sl = lls + (x & llnm)
        x >>= lln
        ll = llb + (x & llm)
        x >>= llx
        ml = mlb + (x & mlm)
        off = ofb + (x >> mlx)
        if off > 3:
            off -= 3
            if off > window:
                raise ZstdError("offset beyond the window")
            r3 = r2
            r2 = r1
            r1 = off
        elif ll:
            if off == 1:
                off = r1
            elif off == 2:
                off = r2
                r2 = r1
                r1 = off
            else:
                off = r3
                r3 = r2
                r2 = r1
                r1 = off
        elif off == 1:
            off = r2
            r2 = r1
            r1 = off
        elif off == 2:
            off = r3
            r3 = r2
            r2 = r1
            r1 = off
        else:
            off = r1 - 1
            if not off:
                raise ZstdError("zero repeat offset")
            r3 = r2
            r2 = r1
            r1 = off
        if ll:
            hist += lit[lp:lp + ll]
            lp += ll
        e = len(hist)
        s = e - off
        if s < 0 or e > blim:
            raise ZstdError("offset beyond the decoded data"
                            if s < 0 else "block output too large")
        if ml <= off:
            hist += hist[s:s + ml]
        elif off == 1:
            hist += hist[s:e] * ml
        else:
            q, r = divmod(ml, off)
            piece = hist[s:e]
            hist += piece * q
            if r:
                hist += piece[:r]
    # The last sequence read state bits it should not have; they came from
    # the zero padding.  Every real bit must have been consumed exactly.
    if bi != p or nb + lln + mln + ofn != pad:
        raise ZstdError("corrupt sequences bit stream")
    if lp > len(lit):
        raise ZstdError("sequences use more literals than decoded")
    if lp < len(lit):
        hist += lit[lp:]
    if len(hist) > blim:
        raise ZstdError("block output too large")
    fr.reps = (r1, r2, r3)


# ---------------------------------------------------------------------------
# XXH64 (content checksum)

_P1 = 0x9E3779B185EBCA87
_P2 = 0xC2B2AE3D27D4EB4F
_P3 = 0x165667B19E3779F9
_P4 = 0x85EBCA77C2B2AE63
_P5 = 0x27D4EB2F165667C5
_M64 = 0xFFFFFFFFFFFFFFFF
_SWAR_MASK = sum(_M64 << (160 * i) for i in range(4))
_SWAR_LOW = sum(((1 << 31) - 1) << (160 * i) for i in range(4))


class _XXH64:
    """Streaming XXH64 with seed 0."""

    __slots__ = ("v1", "v2", "v3", "v4", "total", "mem")

    def __init__(self):
        self.v1 = (_P1 + _P2) & _M64
        self.v2 = _P2
        self.v3 = 0
        self.v4 = (-_P1) & _M64
        self.total = 0
        self.mem = b""

    def update(self, data):
        data = memoryview(data).cast("B")
        n = len(data)
        if not n:
            return
        self.total += n
        mem = self.mem
        if mem:
            need = 32 - len(mem)
            if n < need:
                self.mem = mem + bytes(data)
                return
            self._stripes(mem + bytes(data[:need]))
            data = data[need:]
            n -= need
        full = n & ~31
        if full:
            self._stripes(data[:full])
        self.mem = bytes(data[full:])

    def _stripes(self, buf):
        """Process the stripes of buf (len(buf) is a multiple of 32).

        The four lanes run side by side in one integer, lane i in bits
        [160 i, 160 i + 160): every intermediate value fits in 160 bits
        (rotated value < 2**95, times P1 < 2**159, plus a product < 2**128),
        so the lanes never carry into each other.  The input words are
        multiplied by P2 a whole chunk at a time.
        """
        mask = _SWAR_MASK
        low = _SWAR_LOW
        p1 = _P1
        p2 = _P2
        from_bytes = int.from_bytes
        v = (self.v1 | (self.v2 << 160) | (self.v3 << 320)
             | (self.v4 << 480))
        n = len(buf)
        chunk = 1 << 16
        for off in range(0, n, chunk):
            k = n - off
            if k > chunk:
                k = chunk
            seg = buf[off:off + k]
            spread = bytearray((k >> 3) * 20)    # each word in a 20-byte field
            for j in range(8):
                spread[j::20] = seg[j::8]
            prod = (from_bytes(spread, "little") * p2).to_bytes(
                len(spread), "little")
            for o in range(0, len(prod), 80):
                v = (v + from_bytes(prod[o:o + 80], "little")) & mask
                v = ((v << 31) | ((v >> 33) & low)) * p1
        m = _M64
        self.v1 = v & m
        self.v2 = (v >> 160) & m
        self.v3 = (v >> 320) & m
        self.v4 = (v >> 480) & m

    def digest(self):
        mask = _M64
        if self.total >= 32:
            v1, v2, v3, v4 = self.v1, self.v2, self.v3, self.v4
            h = (((v1 << 1) | (v1 >> 63)) + ((v2 << 7) | (v2 >> 57))
                 + ((v3 << 12) | (v3 >> 52)) + ((v4 << 18) | (v4 >> 46))) & mask
            for v in (v1, v2, v3, v4):
                v = (v * _P2) & mask
                v = (((v << 31) | (v >> 33)) * _P1) & mask
                h = ((h ^ v) * _P1 + _P4) & mask
        else:
            h = _P5
        h = (h + self.total) & mask
        mem = self.mem
        i = 0
        n = len(mem)
        while i + 8 <= n:
            k = int.from_bytes(mem[i:i + 8], "little")
            k = (k * _P2) & mask
            k = (((k << 31) | (k >> 33)) * _P1) & mask
            h ^= k
            h = ((((h << 27) | (h >> 37)) & mask) * _P1 + _P4) & mask
            i += 8
        if i + 4 <= n:
            h ^= (int.from_bytes(mem[i:i + 4], "little") * _P1) & mask
            h = ((((h << 23) | (h >> 41)) & mask) * _P2 + _P3) & mask
            i += 4
        while i < n:
            h ^= (mem[i] * _P5) & mask
            h = ((((h << 11) | (h >> 53)) & mask) * _P1) & mask
            i += 1
        h ^= h >> 33
        h = (h * _P2) & mask
        h ^= h >> 29
        h = (h * _P3) & mask
        h ^= h >> 32
        return h


def _xxh64(data):
    x = _XXH64()
    x.update(data)
    return x.digest()


# ---------------------------------------------------------------------------
# Frames and the streaming decoder

def _check_magic_prefix(part):
    """Raise unless `part` (fewer than 4 bytes) can start a frame magic."""
    if not part:
        return
    if _FRAME_MAGIC_BYTES.startswith(part):
        return
    if (part[0] & 0xF0) == 0x50 and _SKIP_TAIL_BYTES.startswith(part[1:]):
        return
    raise ZstdError("unknown frame magic")


def _window_size(wd):
    exponent = wd >> 3
    log = 10 + exponent
    base = 1 << log
    return base + (base >> 3) * (wd & 7)


def _parse_frame_header(src, pos, n):
    """Parse the frame header after the magic at src[pos:].

    Returns (position after header, window size, content size or None,
    has checksum), or None when the header is cut off.
    """
    if pos >= n:
        return None
    fhd = src[pos]
    if fhd & 0x08:
        raise ZstdError("reserved bit set in frame header")
    single = (fhd >> 5) & 1
    did_size = (0, 1, 2, 4)[fhd & 3]
    fcs_size = (single, 2, 4, 8)[fhd >> 6]
    p = pos + 1
    if not single and p < n:
        window = _window_size(src[p])
        if window > MAX_WINDOW_SIZE:
            raise ZstdError("window size too large")
    if p + (0 if single else 1) + did_size + fcs_size > n:
        return None
    window = None
    if not single:
        window = _window_size(src[p])
        p += 1
    if did_size:
        if int.from_bytes(src[p:p + did_size], "little"):
            raise ZstdError("dictionaries not supported")
        p += did_size
    fcs = None
    if fcs_size:
        fcs = int.from_bytes(src[p:p + fcs_size], "little")
        if fcs_size == 2:
            fcs += 256
        p += fcs_size
    if single:
        window = fcs
        if window > MAX_WINDOW_SIZE:
            raise ZstdError("window size too large")
    return p, window, fcs, bool(fhd & 4)


class StreamDecoder:
    """Resumable Zstandard decoder.

    ``feed(data)`` appends input and returns the output of every block that
    is now complete.  An unfinished frame header, block or checksum is kept
    until more input arrives, so feeding a file in pieces of any size gives
    the same output as one call.  ``sealed`` is True when the input fed so
    far ends exactly at the end of a complete frame (last block seen, and
    checksum verified if present).  Corruption raises ``ZstdError`` and
    leaves the decoder unusable; truncation never raises.

    Memory held: the pending input of at most one block, plus the open
    frame's history, which is trimmed to the window size whenever it grows
    past window + max(512 KiB, window / 16).

    ``verify_checksum=False`` skips the XXH64 check of the content checksum
    (the frame is then sealed once the 4 checksum bytes have arrived).
    """

    def __init__(self, *, verify_checksum=True):
        self._verify = verify_checksum
        self._pending = bytearray()
        self._frame = None
        self._skip = 0                 # bytes left in a skippable frame
        self._error = None
        self.sealed = False

    def feed(self, data):
        if self._error is not None:
            raise ZstdError("decoder failed earlier: %s" % self._error)
        try:
            return self._feed(data)
        except ZstdError as exc:
            self._error = str(exc)
            raise
        except _DEFENSIVE_ERRORS as exc:
            # Defensive: corrupt input that slipped past an explicit check.
            self._error = "corrupt data (%s: %s)" % (type(exc).__name__, exc)
            raise ZstdError(self._error) from exc

    def _feed(self, data):
        if self._pending:
            self._pending += data
            src = self._pending
        elif isinstance(data, bytes):
            src = data
        else:
            src = bytes(data)
        n = len(src)
        pos = 0
        out = bytearray()
        while pos < n:
            if self._skip:
                k = min(self._skip, n - pos)
                pos += k
                self._skip -= k
                if not self._skip:
                    self.sealed = True
                continue
            fr = self._frame
            if fr is None:
                if n - pos < 4:
                    _check_magic_prefix(bytes(src[pos:n]))
                    break
                magic = int.from_bytes(src[pos:pos + 4], "little")
                if (magic & 0xFFFFFFF0) == 0x184D2A50:
                    if n - pos < 8:
                        break
                    self._skip = int.from_bytes(src[pos + 4:pos + 8], "little")
                    pos += 8
                    self.sealed = not self._skip
                    continue
                if magic != _FRAME_MAGIC:
                    raise ZstdError("unknown frame magic")
                hdr = _parse_frame_header(src, pos + 4, n)
                if hdr is None:
                    break
                pos, window, fcs, has_checksum = hdr
                self._frame = fr = _Frame(window, fcs, has_checksum)
                self.sealed = False
                continue
            if not fr.last_seen:
                if n - pos < 3:
                    if ((src[pos] >> 1) & 3) == 3:
                        raise ZstdError("reserved block type")
                    break
                bh = src[pos] | (src[pos + 1] << 8) | (src[pos + 2] << 16)
                btype = (bh >> 1) & 3
                bsize = bh >> 3
                if btype == 3:
                    raise ZstdError("reserved block type")
                if bsize > fr.block_max:
                    raise ZstdError("block larger than the maximum block size")
                end = pos + 3 + (1 if btype == 1 else bsize)
                if end > n:
                    break
                hist = fr.hist
                start = len(hist)
                if btype == 0:
                    hist += src[pos + 3:end]
                elif btype == 1:
                    hist += src[pos + 3:end] * bsize
                else:
                    blk = src[pos + 3:end]
                    if not isinstance(blk, bytes):
                        blk = bytes(blk)
                    _decode_compressed_block(blk, fr)
                pos = end
                size = len(hist) - start
                if size:
                    out += memoryview(hist)[start:]
                    fr.produced += size
                    if (fr.content_size is not None
                            and fr.produced > fr.content_size):
                        raise ZstdError("frame larger than its content size")
                    if len(hist) > fr.trim_at:
                        self._trim(fr)
                if bh & 1:
                    fr.last_seen = True
                    if (fr.content_size is not None
                            and fr.produced != fr.content_size):
                        raise ZstdError("frame smaller than its content size")
                    if not fr.has_checksum:
                        self._frame = None
                        self.sealed = True
                continue
            # Last block seen; the 4-byte content checksum follows.
            if n - pos < 4:
                break
            if self._verify:
                self._hash_upto(fr, fr.produced)
                if fr.xxh is None:
                    fr.xxh = _XXH64()
                if (fr.xxh.digest() & 0xFFFFFFFF) != int.from_bytes(
                        src[pos:pos + 4], "little"):
                    raise ZstdError("content checksum mismatch")
            pos += 4
            self._frame = None
            self.sealed = True
        if pos < n:
            self.sealed = False
        if src is self._pending:
            del src[:pos]
        elif pos < n:
            self._pending = bytearray(src[pos:])
        return bytes(out)

    def _hash_upto(self, fr, upto):
        """Feed frame bytes [fr.hashed, upto) to the checksum."""
        if not fr.has_checksum or not self._verify or upto <= fr.hashed:
            return
        if fr.xxh is None:
            fr.xxh = _XXH64()
        with memoryview(fr.hist) as mv:
            fr.xxh.update(mv[fr.hashed - fr.base:upto - fr.base])
        fr.hashed = upto

    def _trim(self, fr):
        cut = len(fr.hist) - fr.window
        self._hash_upto(fr, fr.base + cut)
        del fr.hist[:cut]
        fr.base += cut


def decompress_prefix(data):
    """Decode the complete blocks of `data`; return (decoded, sealed)."""
    dec = StreamDecoder()
    out = dec.feed(data)
    return out, dec.sealed


def decompress(data):
    """Decode every frame of `data`; raise ZstdError if truncated or corrupt."""
    dec = StreamDecoder()
    out = dec.feed(data)
    if not dec.sealed:
        raise ZstdError("truncated input")
    return out
