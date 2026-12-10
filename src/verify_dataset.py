"""Check that the Hugging Face mirror of modelnet40_ply_hdf5_2048.zip holds the
same data as the original Stanford file, as archived by the Wayback Machine.

The original URL used by the official PointNet code (provider.py) is dead, so
the Stanford copy is read from its Wayback Machine snapshot. Neither zip is
downloaded in full: HTTP range requests fetch only the parts that are needed.

Two checks are run for every data file in the zip:
  1. CRC-32 and uncompressed size, read from each zip's central directory.
  2. The first bytes of each file are decompressed from both sources and their
     SHA-256 hashes are compared. Small files (txt, json) are compared in full.

Usage:
    python src/verify_dataset.py | tee results/dataset_verification.txt
"""

import hashlib
import struct
import time
import urllib.request
import zlib

ARCHIVE_URL = (
    "https://web.archive.org/web/20200917100927id_/"
    "https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip"
)
MIRROR_URL = (
    "https://huggingface.co/datasets/zhangtao-whu/point_cloud_datasets/"
    "resolve/main/pcm/modelnet40_ply_hdf5_2048.zip"
)
PREFIX_BYTES = 256 * 1024  # uncompressed bytes compared for each large file


class RemoteZip:
    def __init__(self, url):
        self.url = url
        self.size = self._total_size()
        self.entries = self._read_central_directory()

    def fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    if r.status != 206:
                        raise RuntimeError(f"range request not honoured (HTTP {r.status})")
                    return r.read()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5)

    def _total_size(self):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return int(r.headers["Content-Range"].split("/")[1])

    def _read_central_directory(self):
        tail = self.fetch(max(0, self.size - 65536), self.size - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12:eocd + 20])
        cd = self.fetch(cd_offset, cd_offset + cd_size - 1)
        entries, i = {}, 0
        while cd[i:i + 4] == b"PK\x01\x02":
            method, = struct.unpack("<H", cd[i + 10:i + 12])
            crc, csize, usize, nlen, elen, clen = struct.unpack("<IIIHHH", cd[i + 16:i + 34])
            offset, = struct.unpack("<I", cd[i + 42:i + 46])
            name = cd[i + 46:i + 46 + nlen].decode()
            entries[name] = dict(crc=crc, csize=csize, usize=usize, method=method, offset=offset)
            i += 46 + nlen + elen + clen
        return entries

    def read_prefix(self, name, n):
        """Return the first n uncompressed bytes of an entry."""
        e = self.entries[name]
        header = self.fetch(e["offset"], e["offset"] + 29)
        nlen, elen = struct.unpack("<HH", header[26:30])
        start = e["offset"] + 30 + nlen + elen
        want = min(e["csize"], n + 64 * 1024) if e["method"] == 8 else min(e["csize"], n)
        raw = self.fetch(start, start + want - 1)
        if e["method"] == 0:
            return raw[:n]
        return zlib.decompressobj(-15).decompress(raw)[:n]


def data_files(z):
    return {n for n in z.entries if not n.endswith("/") and not n.startswith("__MACOSX")}


def main():
    print("Archive (Stanford, Wayback 2020-09-17):", ARCHIVE_URL)
    print("Mirror  (Hugging Face):                ", MIRROR_URL)
    archive, mirror = RemoteZip(ARCHIVE_URL), RemoteZip(MIRROR_URL)
    print(f"Zip size: archive {archive.size:,} bytes, mirror {mirror.size:,} bytes")

    a_files, m_files = data_files(archive), data_files(mirror)
    extra = sorted(n for n in mirror.entries if n.startswith("__MACOSX"))
    print(f"Data files: archive {len(a_files)}, mirror {len(m_files)}")
    print(f"Extra __MACOSX entries in mirror: {len(extra)}")
    print(f"Files missing from mirror: {sorted(a_files - m_files) or 'none'}")
    print(f"Files only in mirror:      {sorted(m_files - a_files) or 'none'}")
    print()

    all_ok = a_files == m_files
    print(f"{'file':<55}{'size':>11}  {'crc32':>8}  crc  prefix-sha256")
    for name in sorted(a_files & m_files):
        a, m = archive.entries[name], mirror.entries[name]
        crc_ok = a["crc"] == m["crc"] and a["usize"] == m["usize"]
        n = min(a["usize"], PREFIX_BYTES)
        ha = hashlib.sha256(archive.read_prefix(name, n)).hexdigest()
        hm = hashlib.sha256(mirror.read_prefix(name, n)).hexdigest()
        prefix_ok = ha == hm
        all_ok &= crc_ok and prefix_ok
        scope = "full" if n == a["usize"] else f"{n // 1024}KB"
        print(f"{name:<55}{a['usize']:>11,}  {a['crc']:08x}  {'OK ' if crc_ok else 'BAD'}  "
              f"{'OK' if prefix_ok else 'BAD'} ({scope}) {ha[:12]}")

    print()
    print("RESULT:", "data files are identical" if all_ok else "MISMATCH FOUND")


if __name__ == "__main__":
    main()
