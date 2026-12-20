"""Read the central directory and single members of a remote ZIP file.

Uses HTTP range requests only, so the multi-GB HANDAL category archives can
be inspected (file lists) and partially extracted (one scene) without
downloading them in full. Supports ZIP64 (archives larger than 4 GB).
"""
import struct
import time
import urllib.request
import zlib

USER_AGENT = "handal-replication-demo"


def gdrive_url(file_id):
    """Direct-download URL of a public Google Drive file."""
    return ("https://drive.usercontent.google.com/download?id="
            f"{file_id}&export=download&confirm=t")


def http_range(url, start, end, retries=5):
    """Return (bytes, total_size) for the inclusive byte range [start, end]."""
    if not url.startswith("https://"):
        raise ValueError("only https URLs are supported")
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:  # nosec B310 (https only)
                data = resp.read()
                total = int(resp.headers["Content-Range"].split("/")[1])
                return data, total
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


class Entry:
    __slots__ = ("name", "method", "csize", "usize", "offset")

    def __init__(self, name, method, csize, usize, offset):
        self.name, self.method = name, method
        self.csize, self.usize, self.offset = csize, usize, offset


def _zip64_extra(extra, usize, csize, offset):
    pos = 0
    while pos + 4 <= len(extra):
        hid, hlen = struct.unpack("<HH", extra[pos:pos + 4])
        if hid == 1:
            vals, k = extra[pos + 4:pos + 4 + hlen], 0
            if usize == 0xFFFFFFFF:
                usize = struct.unpack("<Q", vals[k:k + 8])[0]
                k += 8
            if csize == 0xFFFFFFFF:
                csize = struct.unpack("<Q", vals[k:k + 8])[0]
                k += 8
            if offset == 0xFFFFFFFF:
                offset = struct.unpack("<Q", vals[k:k + 8])[0]
        pos += 4 + hlen
    return usize, csize, offset


def list_entries(url):
    """Return (archive_size, [Entry, ...]) of a remote ZIP archive."""
    _, size = http_range(url, 0, 0)
    tail, _ = http_range(url, max(0, size - 65558), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("end of central directory not found")
    count, cd_size, cd_off = struct.unpack("<HII", tail[eocd + 10:eocd + 20])
    loc = tail.rfind(b"PK\x06\x07")
    if loc >= 0:
        z64_off = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
        z64, _ = http_range(url, z64_off, z64_off + 55)
        count, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])
    cdir, _ = http_range(url, cd_off, cd_off + cd_size - 1)
    entries, pos = [], 0
    while pos < len(cdir) and cdir[pos:pos + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cdir[pos + 10:pos + 12])[0]
        csize, usize = struct.unpack("<II", cdir[pos + 20:pos + 28])
        nlen, elen, clen = struct.unpack("<HHH", cdir[pos + 28:pos + 34])
        offset = struct.unpack("<I", cdir[pos + 42:pos + 46])[0]
        name = cdir[pos + 46:pos + 46 + nlen].decode("utf-8", "replace")
        extra = cdir[pos + 46 + nlen:pos + 46 + nlen + elen]
        usize, csize, offset = _zip64_extra(extra, usize, csize, offset)
        entries.append(Entry(name, method, csize, usize, offset))
        pos += 46 + nlen + elen + clen
    if len(entries) != count:
        raise ValueError(f"expected {count} entries, parsed {len(entries)}")
    return size, entries


def read_member(url, entry):
    """Download and decompress one member (stored or deflated)."""
    hdr, _ = http_range(url, entry.offset, entry.offset + 29)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {entry.name}")
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = entry.offset + 30 + nlen + elen
    if entry.csize == 0:
        return b""
    data, _ = http_range(url, start, start + entry.csize - 1)
    if entry.method == 0:
        return data
    if entry.method == 8:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported compression method {entry.method}")


def read_members(url, entries, max_gap=1 << 20):
    """Yield (entry, bytes) for many members, merging nearby ranges."""
    entries = sorted(entries, key=lambda e: e.offset)
    i = 0
    while i < len(entries):
        j, end = i, entries[i].offset + entries[i].csize + 30 + 1024
        while (j + 1 < len(entries) and entries[j + 1].offset - end < max_gap
               and entries[j + 1].offset + entries[j + 1].csize - entries[i].offset < 64 << 20):
            j += 1
            end = entries[j].offset + entries[j].csize + 30 + 1024
        base = entries[i].offset
        blob, _ = http_range(url, base, end)
        for ent in entries[i:j + 1]:
            rel = ent.offset - base
            nlen, elen = struct.unpack("<HH", blob[rel + 26:rel + 30])
            start = rel + 30 + nlen + elen
            raw = blob[start:start + ent.csize]
            yield ent, raw if ent.method == 0 else zlib.decompress(raw, -15)
        i = j + 1
