"""
Minimal read-only LevelDB reader (enough for Chromium/Electron "Local Storage").
Reads .log (write-ahead log) and .ldb (sorted tables) files and returns the live key -> value map.
"""
import struct
from pathlib import Path

import cramjam


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


# ------------------------------------------------------------------ .log files
def _log_records(data):
    """Yield reassembled physical records from a LevelDB log file."""
    BLOCK = 32768
    buf = b""
    pos = 0
    while pos + 7 <= len(data):
        left = BLOCK - pos % BLOCK
        if left < 7:  # trailer padding
            pos += left
            continue
        length, rtype = struct.unpack_from("<HB", data, pos + 4)
        payload = data[pos + 7: pos + 7 + length]
        pos += 7 + length
        if rtype == 0 and length == 0:
            pos += BLOCK - pos % BLOCK if pos % BLOCK else 0
            continue
        if rtype == 1:  # FULL
            yield payload
        elif rtype == 2:  # FIRST
            buf = payload
        elif rtype == 3:  # MIDDLE
            buf += payload
        elif rtype == 4:  # LAST
            yield buf + payload
            buf = b""


def _read_log(path, out):
    data = path.read_bytes()
    for rec in _log_records(data):
        if len(rec) < 12:
            continue
        seq, count = struct.unpack_from("<QI", rec, 0)
        i = 12
        for n in range(count):
            tag = rec[i]
            i += 1
            klen, i = _varint(rec, i)
            key = rec[i:i + klen]
            i += klen
            if tag == 1:
                vlen, i = _varint(rec, i)
                val = rec[i:i + vlen]
                i += vlen
            else:
                val = None
            s = seq + n
            if key not in out or out[key][0] <= s:
                out[key] = (s, val)


# ------------------------------------------------------------------ .ldb files
def _block(data, off, size):
    raw = data[off: off + size]
    ctype = data[off + size]
    if ctype == 1:
        raw = bytes(cramjam.snappy.decompress_raw(raw))
    return raw


def _block_entries(blk):
    nrest = struct.unpack_from("<I", blk, len(blk) - 4)[0]
    end = len(blk) - 4 - 4 * nrest
    i, key = 0, b""
    while i < end:
        shared, i = _varint(blk, i)
        unshared, i = _varint(blk, i)
        vlen, i = _varint(blk, i)
        key = key[:shared] + blk[i:i + unshared]
        i += unshared
        yield key, blk[i:i + vlen]
        i += vlen


def _read_table(path, out):
    data = path.read_bytes()
    footer = data[-48:]
    i = 0
    _, i = _varint(footer, i)  # metaindex offset
    _, i = _varint(footer, i)  # metaindex size
    idx_off, i = _varint(footer, i)
    idx_size, i = _varint(footer, i)
    for _, handle in _block_entries(_block(data, idx_off, idx_size)):
        off, j = _varint(handle, 0)
        size, j = _varint(handle, j)
        for ikey, val in _block_entries(_block(data, off, size)):
            user_key, tail = ikey[:-8], struct.unpack("<Q", ikey[-8:])[0]
            seq, kind = tail >> 8, tail & 0xFF
            if user_key not in out or out[user_key][0] <= seq:
                out[user_key] = (seq, val if kind == 1 else None)


def read_db(folder):
    """Return {key: value} for every live (non-deleted) key."""
    folder = Path(folder)
    out = {}
    for p in sorted(folder.glob("*.ldb")) + sorted(folder.glob("*.sst")):
        _read_table(p, out)
    for p in sorted(folder.glob("*.log")):
        _read_log(p, out)
    return {k: v for k, (s, v) in out.items() if v is not None}
