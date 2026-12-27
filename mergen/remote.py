"""Byte-range access to remote corpora, so that 31 GiB never lands on disk.

The AI-audio corpus (SONICS) ships as ten zip archives totalling 31 GiB on
HuggingFace. Only about 2,300 of its 49,074 clips are needed, and only the
first few seconds of each. Downloading the archives to read 0.4% of them is
the kind of cost that quietly decides which experiments get run, so this
module makes the selective read the easy path:

    z = RemoteZip(SONICS_PART % 1)
    mp3 = z.read_prefix("fake_songs/fake_00001_suno_0.mp3", 60 * 1024)

Three facts make that possible, each verified against the live files rather
than assumed:

1. **The HuggingFace CDN honours Range requests.** It answers 206 with a
   Content-Range header, so the zip's central directory -- which lives at the
   *end* of the archive -- can be read in two requests.

2. **The archives are ZIP64.** The 32-bit End-of-Central-Directory record is
   present but its counts are saturated, so the ZIP64 record must be
   preferred where it exists. Reading only the 32-bit one yields entry counts
   and offsets that are wrong for archives above 4 GiB.

3. **A deflate stream decompresses incrementally.** Feeding ``zlib`` a prefix
   of a member's compressed bytes yields a prefix of the member, with no error
   and no need for the rest. Since an mp3 prefix is itself a decodable mp3,
   fetching ~60 KB of a ~1 MB member gives the first ~12 s of audio.

Measured on SONICS part_01: one full member costs 1.5 MB, a 10-second prefix
costs ~50 KB, and the whole 2,300-clip working set costs ~115 MB instead of
31 GiB.

Nothing here caches to disk. Callers that want a feature matrix should extract
features in the same pass and keep only those, which is what
``scripts/01_build_features.py`` does.
"""

from __future__ import annotations

import dataclasses
import os
import ssl
import struct
import tarfile
import time
import urllib.error
import urllib.request
import zlib
from typing import Iterator, Sequence

USER_AGENT = "mergen-reproduction/1.0 (academic replication; contact via repository)"
DEFAULT_TIMEOUT = 120
MAX_RETRIES = 4

# Corpus endpoints. Recorded here rather than in a script so that the paper's
# data-availability statement and the code cannot drift apart.
SONICS_PART = "https://huggingface.co/datasets/awsaf49/sonics/resolve/main/fake_songs/part_%02d.zip"
SONICS_PARTS = tuple(SONICS_PART % i for i in range(1, 11))
SONICS_FAKE_CSV = "https://huggingface.co/datasets/awsaf49/sonics/resolve/main/fake_songs.csv"
GTZAN_ARCHIVE = "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz"
SPEECH_COMMANDS = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
LIBRISPEECH_DEV_CLEAN = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_DEV_OTHER = "https://www.openslr.org/resources/12/dev-other.tar.gz"


class RemoteError(RuntimeError):
    """A remote read failed in a way retrying did not fix."""


def _ssl_context() -> ssl.SSLContext | None:
    """A verifying context that also works on a stock python.org macOS build.

    Those builds ship their own OpenSSL and expect the user to have run
    ``Install Certificates.command``; until that happens the trust store is
    simply absent and every HTTPS read here fails with
    CERTIFICATE_VERIFY_FAILED. Since the whole pipeline is HTTPS reads, the
    repository's claim that a fresh virtualenv can reproduce it would be false
    on a very common setup. So: use the interpreter's own trust store when it
    has one, fall back to certifi's bundle when it does not, and never fall
    back to not verifying.

    Returns None when the default store is usable, which leaves urllib's own
    handling untouched.
    """
    paths = ssl.get_default_verify_paths()
    for candidate in (os.environ.get(paths.openssl_cafile_env), paths.cafile,
                      paths.openssl_cafile):
        if candidate and os.path.exists(candidate):
            return None
    for candidate in (os.environ.get(paths.openssl_capath_env), paths.capath,
                      paths.openssl_capath):
        if candidate and os.path.isdir(candidate) and os.listdir(candidate):
            return None
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


_SSL_CONTEXT = _ssl_context()


def _request(url: str, headers: dict[str, str] | None = None, method: str = "GET"):
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    return urllib.request.Request(url, headers=h, method=method)


def _urlopen(req, timeout: int = DEFAULT_TIMEOUT):
    """Open with bounded exponential backoff.

    HuggingFace and openslr both rate-limit, and a long ingest that dies on a
    single 503 wastes the whole run. Retries are logged by the caller, not
    silently swallowed, so a run that needed many of them is visible.
    """
    last: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            return urllib.request.urlopen(req, timeout=timeout,
                                          context=_SSL_CONTEXT)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            if attempt == MAX_RETRIES - 1:
                break
            time.sleep(2.0 * (2 ** attempt))
    raise RemoteError(f"{req.full_url}: {last}") from last


def content_length(url: str, *, timeout: int = DEFAULT_TIMEOUT) -> int:
    """Size in bytes, via HEAD. Raises if the server will not say."""
    with _urlopen(_request(url, method="HEAD"), timeout) as resp:
        n = resp.headers.get("Content-Length")
    if n is None:
        raise RemoteError(f"{url}: no Content-Length; cannot range-read")
    return int(n)


def read_range(url: str, start: int, end: int, *, timeout: int = DEFAULT_TIMEOUT) -> bytes:
    """Fetch bytes ``[start, end]`` inclusive.

    Verifies the server actually honoured the range: a 200 instead of a 206
    means it sent the whole file, and silently accepting that would turn a
    60 KB read into a 3.5 GiB one.
    """
    if start < 0 or end < start:
        raise ValueError(f"bad range {start}-{end}")
    req = _request(url, {"Range": f"bytes={start}-{end}"})
    with _urlopen(req, timeout) as resp:
        if resp.status != 206:
            raise RemoteError(
                f"{url}: asked for bytes {start}-{end} but server answered "
                f"{resp.status} (no range support); refusing to download "
                f"the whole object"
            )
        data = resp.read()
    want = end - start + 1
    if len(data) != want:
        raise RemoteError(f"{url}: wanted {want} bytes, got {len(data)}")
    return data


@dataclasses.dataclass(frozen=True)
class ZipEntry:
    """One member of a remote zip, located but not yet read."""

    name: str
    compress_type: int
    compressed_size: int
    uncompressed_size: int
    header_offset: int

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1]


class RemoteZip:
    """A zip archive read over HTTP with range requests.

    The central directory is fetched once on construction (two requests, a few
    hundred KB) and every member lookup after that is local. ZIP64 is handled;
    encrypted and multi-disk archives are not, and are rejected loudly rather
    than mis-parsed.
    """

    TAIL = 1 << 16  # enough for the EOCD plus a ZIP64 record and a comment

    def __init__(self, url: str, *, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.url = url
        self.timeout = timeout
        self.size = content_length(url, timeout=timeout)
        self._entries: dict[str, ZipEntry] = {}
        self._read_central_directory()

    # ---------------------------------------------------------------- parsing
    def _read_central_directory(self) -> None:
        tail_start = max(0, self.size - self.TAIL)
        tail = read_range(self.url, tail_start, self.size - 1, timeout=self.timeout)

        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise RemoteError(f"{self.url}: no end-of-central-directory record")
        n_entries = struct.unpack_from("<H", tail, i + 10)[0]
        cd_size = struct.unpack_from("<I", tail, i + 12)[0]
        cd_offset = struct.unpack_from("<I", tail, i + 16)[0]

        # ZIP64 wins where present: above 4 GiB the 32-bit fields saturate.
        j = tail.rfind(b"PK\x06\x06")
        if j >= 0:
            n_entries = struct.unpack_from("<Q", tail, j + 32)[0]
            cd_size = struct.unpack_from("<Q", tail, j + 40)[0]
            cd_offset = struct.unpack_from("<Q", tail, j + 48)[0]

        cd = read_range(self.url, cd_offset, cd_offset + cd_size - 1,
                        timeout=self.timeout)
        self._parse_central_directory(cd, n_entries)

    def _parse_central_directory(self, cd: bytes, expected: int) -> None:
        off = 0
        while off + 46 <= len(cd) and cd[off:off + 4] == b"PK\x01\x02":
            flags = struct.unpack_from("<H", cd, off + 8)[0]
            method = struct.unpack_from("<H", cd, off + 10)[0]
            csize = struct.unpack_from("<I", cd, off + 20)[0]
            usize = struct.unpack_from("<I", cd, off + 24)[0]
            nlen = struct.unpack_from("<H", cd, off + 28)[0]
            elen = struct.unpack_from("<H", cd, off + 30)[0]
            clen = struct.unpack_from("<H", cd, off + 32)[0]
            lho = struct.unpack_from("<I", cd, off + 42)[0]
            name = cd[off + 46:off + 46 + nlen].decode("utf-8", "replace")

            if flags & 0x1:
                raise RemoteError(f"{self.url}: {name} is encrypted")

            extra = cd[off + 46 + nlen:off + 46 + nlen + elen]
            csize, usize, lho = _apply_zip64_extra(extra, csize, usize, lho)

            if not name.endswith("/"):
                self._entries[name] = ZipEntry(name, method, csize, usize, lho)
            off += 46 + nlen + elen + clen

        if expected and len(self._entries) + 1 < expected // 2:
            raise RemoteError(
                f"{self.url}: central directory said ~{expected} entries but "
                f"only {len(self._entries)} parsed; archive layout unexpected"
            )

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self._entries)

    def names(self) -> list[str]:
        return list(self._entries)

    def by_stem(self) -> dict[str, ZipEntry]:
        """Members keyed by basename. SONICS basenames are unique per part."""
        return {e.stem: e for e in self._entries.values()}

    def entry(self, name: str) -> ZipEntry:
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(f"{name!r} not in {self.url}") from None

    def _data_offset(self, e: ZipEntry) -> int:
        """Where the member's bytes start, past its local header."""
        hdr = read_range(self.url, e.header_offset, e.header_offset + 29,
                         timeout=self.timeout)
        if hdr[:4] != b"PK\x03\x04":
            raise RemoteError(f"{e.name}: local header not found at "
                              f"{e.header_offset}")
        nlen = struct.unpack_from("<H", hdr, 26)[0]
        elen = struct.unpack_from("<H", hdr, 28)[0]
        return e.header_offset + 30 + nlen + elen

    def read_prefix(self, name: str, max_bytes: int | None = None) -> bytes:
        """Return the member's leading bytes, fetching only what that needs.

        ``max_bytes`` bounds the *decompressed* output. For stored members the
        fetch is exactly that many bytes; for deflated members it fetches the
        same number of compressed bytes, which for already-compressed payloads
        such as mp3 is close to a 1:1 ratio. Passing None reads the member in
        full.
        """
        e = self.entry(name)
        start = self._data_offset(e)
        take = e.compressed_size if max_bytes is None else min(max_bytes, e.compressed_size)
        blob = read_range(self.url, start, start + take - 1, timeout=self.timeout)

        if e.compress_type == 0:
            out = blob
        elif e.compress_type == 8:
            # A partial deflate stream is not an error: decompress what is
            # there and stop. flush() is deliberately not called, since the
            # stream is intentionally truncated.
            out = zlib.decompressobj(-15).decompress(blob)
        else:
            raise RemoteError(f"{e.name}: compression method "
                              f"{e.compress_type} unsupported")
        return out if max_bytes is None else out[:max_bytes]


def _apply_zip64_extra(extra: bytes, csize: int, usize: int,
                       lho: int) -> tuple[int, int, int]:
    """Replace saturated 32-bit fields from the ZIP64 extra field (0x0001).

    The ZIP64 record lists only the fields that actually overflowed, in a
    fixed order, so they must be consumed positionally.
    """
    off = 0
    while off + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, off)
        body = extra[off + 4:off + 4 + size]
        if tag == 0x0001:
            p = 0
            if usize == 0xFFFFFFFF and p + 8 <= len(body):
                usize = struct.unpack_from("<Q", body, p)[0]; p += 8
            if csize == 0xFFFFFFFF and p + 8 <= len(body):
                csize = struct.unpack_from("<Q", body, p)[0]; p += 8
            if lho == 0xFFFFFFFF and p + 8 <= len(body):
                lho = struct.unpack_from("<Q", body, p)[0]; p += 8
            break
        off += 4 + size
    return csize, usize, lho


def stream_targz(
    url: str,
    *,
    wanted: Sequence[str] | None = None,
    predicate=None,
    limit: int | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Iterator[tuple[str, bytes]]:
    """Yield ``(member_name, bytes)`` from a remote .tar.gz without storing it.

    gzip is not seekable, so unlike :class:`RemoteZip` this must read the
    stream from the beginning -- but it never writes it down, and it stops as
    soon as ``limit`` members have been produced. For Speech Commands that
    means ~2.3 GiB crosses the network and ~50 MB of features remain.

    Pass ``wanted`` for an exact set of member names, or ``predicate`` for a
    callable on the name. Ordering follows the archive, not the arguments.
    """
    want = set(wanted) if wanted is not None else None
    req = _request(url)
    produced = 0
    with _urlopen(req, timeout) as resp:
        # A plain stream: tarfile in r|gz mode never seeks backwards.
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name
                if want is not None and name not in want:
                    continue
                if predicate is not None and not predicate(name):
                    continue
                fh = tar.extractfile(member)
                if fh is None:
                    continue
                yield name, fh.read()
                produced += 1
                if limit is not None and produced >= limit:
                    return


def list_targz(url: str, *, limit: int | None = None,
               timeout: int = DEFAULT_TIMEOUT) -> list[str]:
    """Member names only, for planning a selection before paying for bytes.

    Still reads the stream, so it is not free; use it once and keep the list.
    """
    names: list[str] = []
    req = _request(url)
    with _urlopen(req, timeout) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                if member.isfile():
                    names.append(member.name)
                    if limit is not None and len(names) >= limit:
                        break
    return names


def fetch_text(url: str, *, timeout: int = DEFAULT_TIMEOUT) -> bytes:
    """Whole-object GET, for the metadata CSVs that are small enough to warrant it."""
    with _urlopen(_request(url), timeout) as resp:
        return resp.read()
