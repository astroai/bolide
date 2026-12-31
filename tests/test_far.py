"""Files on servers, everything else that fsspec knows, and files that are open in Python: the crate bolide-far."""

import asyncio
import collections
import concurrent.futures
import gzip
import io
import os
import pathlib
import random
import shutil
import subprocess
import sys
import threading
import time

import pytest

from servers import BYTES

fsspec = pytest.importorskip("fsspec")


def test_a_file_on_a_server(far, server):
    file = far.File(server / "numbers")
    assert (file.kind, file.name, file.size) == ("store", server / "numbers", len(BYTES))
    assert server.take() == []
    ranges = [(5, 9), (200_000, 299_999), (0, 0), (7, 1000), (290_000, 300_000)]
    assert file.read_many(ranges) == [BYTES[start:end] for start, end in ranges]
    assert server.take() == [("numbers", "bytes=5-999"), ("numbers", "bytes=200000-299999")]
    # Small steps take what is behind them along.
    assert all(file.read(at, at + 100) == BYTES[at : at + 100] for at in range(0, 60_000, 100))
    assert server.take() == [("numbers", "bytes=0-65535")]
    with pytest.raises(OSError, match="is it complete"):
        file.read(299_999, 300_001)


def in_time(server, trips, call):
    """What `call` returns, if it takes less time than so many answers one after the other. Other tests need the processor
    as well, so one of a few tries has to be quick enough."""
    for _ in range(5):
        begin = time.perf_counter()
        found = call()
        took = time.perf_counter() - begin
        if took < trips * server.delay:
            return found
    pytest.fail(f"it took {took:.2f} seconds, and one answer takes {server.delay}")


def test_all_questions_are_on_their_way_together(far, server):
    ranges = [(at, at + 10) for at in range(0, 299_000, 100_000)]
    (server.folder / "long").write_bytes(BYTES * 10)
    many = [(at, at + 10) for at in range(0, 3_000_000, 100_000)]
    server.delay = 0.2

    def read():
        file = far.File(server / "numbers")
        file.begin(ranges)
        return [file.read(start, end) for start, end in ranges]

    # One for the size, and one for all of them.
    assert in_time(server, 3, read) == [BYTES[start:end] for start, end in ranges]
    file = far.File(server / "long")
    server.most = 0
    assert in_time(server, 2, lambda: file.read_many(many)) == [(BYTES * 10)[start:end] for start, end in many]
    assert server.most > 20


def test_files_of_a_folder(far, server):
    (server.folder / "folder/inner").mkdir(parents=True)
    for name in ("folder/a", "folder/inner/b"):
        (server.folder / name).write_bytes(name.encode())
    (server.folder / "folder/empty").write_bytes(b"")
    folder = far.Folder(server / "folder/")
    assert folder.name == server / "folder"
    found = folder.read(["a", "nothing", "inner/b", "empty"], 100)
    assert found == [b"folder/a", None, b"folder/inner/b", b""]
    assert (folder.last("a", 3), folder.last("nothing", 3)) == (b"r/a", None)
    with pytest.raises(OSError, match="more than 7 bytes"):
        folder.read(["a"], 7)
    with pytest.raises(OSError, match="and not the 9"):
        folder.last("a", 9)
    # This server has no page with its files, and nothing would be a wrong answer.
    with pytest.raises(OSError, match="does not list"):
        folder.folders("")


def test_everything_that_fsspec_knows(far, tmp_path):
    (tmp_path / "folder/inner").mkdir(parents=True)
    (tmp_path / "folder/numbers").write_bytes(BYTES)
    (tmp_path / "folder/inner/b").write_bytes(b"b")
    memory, name = fsspec.filesystem("memory"), f"/{tmp_path.name}"
    memory.put(str(tmp_path / "folder"), name, recursive=True)
    shutil.make_archive(tmp_path / "a", "zip", tmp_path / "folder")
    try:
        files = [
            f"memory:/{name}/numbers",
            fsspec.open(f"memory:/{name}/numbers"),
            memory.open(f"{name}/numbers"),
            f"zip://numbers::{tmp_path / 'a.zip'}",
        ]
        for source in files:
            file = far.File(source)
            assert (file.kind, file.size, file.read(5, 1000)) == ("store", len(BYTES), BYTES[5:1000])
            assert file.name.endswith("numbers") or "zip" in file.name
            assert file.read_many([(299_990, 300_000), (0, 3)]) == [BYTES[-10:], BYTES[:3]]
        for source in f"memory:/{name}", memory.get_mapper(name), f"zip://::{tmp_path / 'a.zip'}":
            folder = far.Folder(source)
            assert folder.folders("") == ["inner"] and folder.read(["inner/b", "c"], 10) == [b"b", None]
        with pytest.raises(FileNotFoundError, match="nothing"):
            far.File(f"memory:/{name}/nothing")
    finally:
        memory.rm(name, recursive=True)


def buckets(server):
    """The same server for S3, whose only bucket has all of its files."""
    pytest.importorskip("s3fs")
    if not (server.folder / "bucket").exists():
        (server.folder / "bucket").symlink_to(server.folder)
    # Somebody who has no names of files yet, and forgets what they have learnt about others.
    options = {"key": "a", "secret": "b", "endpoint_url": server / "", "use_listings_cache": False}
    return fsspec.filesystem("s3", skip_instance_cache=True, **options)


@pytest.mark.parametrize("kind", ["memory", "s3"])
def test_files_come_and_go(far, server, tmp_path, kind):
    name = f"bucket/{tmp_path.name}"
    system = fsspec.filesystem("memory") if kind == "memory" else buckets(server)
    folder = far.Folder(system.get_mapper(name))
    files = {"a": b"a" * 10, "inner/b": b"bb", "inner/empty": b"", "long": BYTES}
    try:
        folder.put(list(files.items()))
        assert folder.read([*files, "c"], 1 << 20) == [*files.values(), None]
        assert folder.sizes([*files, "c", "inner/c"]) == [10, 2, 0, len(BYTES), None, None]
        # What somebody has read before is no answer any more.
        folder.put([("a", b"new"), ("c", b"c")])
        assert folder.read(["a", "c"], 10) == [b"new", b"c"] and folder.last("a", 2) == b"ew"
        folder.delete(["a", "nothing", "inner/b"])
        assert folder.read(["a", "c", "inner/b"], 10) == [None, b"c", None]
        assert folder.sizes(["a", "c", "inner/b"]) == [None, 1, None]
        folder.delete(["a", "c"])
        assert folder.read(["c"], 10) == [None]
        folder.put([])
        folder.delete([])
        assert folder.sizes([]) == []
    finally:
        if kind == "memory":
            system.rm(f"/{name}", recursive=True)


def test_a_folder_is_no_file(far):
    memory = fsspec.filesystem("memory")
    memory.pipe_file("/some/folder/a", b"a")
    try:
        assert far.Folder(memory.get_mapper("/some")).sizes(["folder", "folder/a"]) == [None, 1]
        with pytest.raises(FileNotFoundError, match="there is no file memory:///some/folder"):
            far.File("memory:///some/folder")
    finally:
        memory.rm("/some", recursive=True)


def test_folders_that_have_to_be_made(far, tmp_path):
    """Most file systems that do one thing after the other have real folders."""
    from fsspec.implementations.local import LocalFileSystem

    class Plain(LocalFileSystem):
        protocol = "plain"

        def _strip_protocol(self, path):
            return str(path).removeprefix("plain://")

    folder = far.Folder(fsspec.FSMap(str(tmp_path), Plain()))
    folder.put([("a/b/c", b"c"), ("a/d", b"d"), ("e", b"e")])
    assert (tmp_path / "a/b/c").read_bytes() == b"c"
    assert folder.read(["a/b/c", "a/d", "e", "a/b"], 10) == [b"c", b"d", b"e", None]
    assert folder.sizes(["a/b/c", "a/b", "f"]) == [1, None, None]
    folder.delete(["a/b/c", "a/b/c"])
    assert not (tmp_path / "a/b/c").exists()


def test_all_files_are_written_together(far, server):
    folder, files = far.Folder(server / "folder"), [(str(i), bytes([i]) * i) for i in range(40)]
    server.delay, server.most = 0.2, 0
    in_time(server, 3, lambda: folder.put(files))
    assert server.most > 20 and (server.folder / "folder/39").read_bytes() == files[39][1]
    paths = [path for path, _ in files]
    assert in_time(server, 3, lambda: folder.sizes([*paths, "x"])) == [*range(40), None]


def test_what_nobody_can_write(far, server):
    for source in io.BytesIO(BYTES), Own():
        folder = far.Folder(source)
        assert folder.sizes(["", "a"]) == [len(BYTES), None]
        with pytest.raises(NotImplementedError, match="open for reading"):
            folder.put([("a", b"a")])
        with pytest.raises(NotImplementedError, match="open for reading"):
            folder.delete(["a"])
    # fsspec knows no way to delete a file from such a server.
    with pytest.raises(NotImplementedError):
        far.Folder(server / "").delete(["numbers"])


def test_a_file_on_a_disk_takes_the_short_way(far, tmp_path):
    path = tmp_path / "numbers"
    path.write_bytes(BYTES)
    for source in str(path), path, f"file://{path}", fsspec.open(str(path)), fsspec.open(f"file://{path}").open():
        assert far.path_of(source) == path, source
    file = far.File(path)
    assert (file.kind, file.size, file.read(7, 9)) == ("path", len(BYTES), BYTES[7:9])
    for name in tmp_path / "nothing", f"file://{tmp_path}/nothing":
        with pytest.raises(FileNotFoundError):
            far.File(name)


class Slow(io.RawIOBase):
    """A file that gives a few bytes at once, and takes its time."""

    name = "slow"

    def __init__(self, data):
        self.data, self.at = data, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, at, whence=0):
        self.at = at + (len(self.data) if whence == 2 else 0)
        return self.at

    def readinto(self, out):
        time.sleep(0)
        part = self.data[self.at : self.at + min(len(out), 1000)]
        out[: len(part)] = part
        self.at += len(part)
        return len(part)


def test_files_that_are_open(far, tmp_path):
    path = tmp_path / "numbers"
    path.write_bytes(BYTES)
    with gzip.open(tmp_path / "numbers.gz", "wb") as file:
        file.write(BYTES)
    sources = [
        open(path, "rb"),
        open(path, "rb", buffering=0),
        io.BytesIO(BYTES),
        Slow(BYTES),
        gzip.open(tmp_path / "numbers.gz"),
    ]
    ranges = [(at, at + 5000) for at in range(0, 290_000, 7000)]
    for source in sources:
        file = far.File(source)
        assert (file.kind, file.size) == ("store", len(BYTES))
        assert file.read_many([(5, 9), (200_000, 299_999)]) == [BYTES[5:9], BYTES[200_000:299_999]]
        # From several threads, that all need another place.
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            assert list(pool.map(file.read, *zip(*ranges))) == [BYTES[a:b] for a, b in ranges]
    assert far.File(sources[0]).name == str(path) and far.File(sources[2]).name == "<BytesIO>"
    # Nobody else notices that we read from a usual file.
    with open(path, "rb") as file:
        file.seek(7)
        assert far.File(file).read(100, 200) == BYTES[100:200] and file.tell() == 7
        with open(path) as text, pytest.raises(TypeError, match="mode 'rb'"):
            far.File(text)


def test_bytes_in_memory(far):
    import array

    for source in BYTES, bytearray(BYTES), memoryview(BYTES), array.array("B", BYTES):
        file = far.File(source)
        assert (file.kind, file.size, file.read(3, 9)) == ("bytes", len(BYTES), BYTES[3:9])


class Own:
    """Somebody has an own way to get bytes, and it can lose some of them."""

    def __init__(self, lost=0, short=0):
        self.size, self.lost, self.short = len(BYTES), lost, short

    def read_many(self, ranges):
        parts = [memoryview(BYTES)[start : end - self.short] for start, end in ranges]
        return parts[: len(parts) - self.lost]


def test_an_own_way_to_get_bytes(far):
    file = far.File(Own())
    assert (file.name, file.kind, file.read(5, 70_000)) == ("<Own>", "store", BYTES[5:70_000])
    with pytest.raises(OSError, match="fewer bytes"):
        far.File(Own(lost=1)).read(0, 5)
    with pytest.raises(OSError, match="has sent 65535 bytes, and not the 65536"):
        far.File(Own(short=1)).read(0, 5)


def test_what_is_no_file(far, monkeypatch):
    for source in 3, None, object(), ["a"]:
        with pytest.raises(TypeError, match="address such as"):
            far.File(source)
    monkeypatch.setitem(sys.modules, "fsspec.core", None)
    with pytest.raises(ImportError, match="install fsspec"):
        far.File("s3://bucket/numbers")


# ---- what goes wrong ----


def test_a_server_that_is_busy(far, server):
    server.change = lambda path, times, body: (503, b"") if times == 1 and body else None
    assert far.File(server / "numbers").read(5, 9) == BYTES[5:9]


def test_a_server_that_is_busy_with_files_that_come(far, server):
    server.change = lambda path, times, body: (503, b"") if times == 1 else None
    folder = far.Folder(server / "")
    folder.put([("a", b"a"), ("b", b"b")])
    assert (server.folder / "a").read_bytes() == b"a"
    # The size takes two questions if the first one has no answer.
    server.times.clear()
    assert folder.sizes(["a", "nothing", "numbers"]) == [1, None, len(BYTES)]
    server.times.clear()
    assert far.File(server / "numbers").size == len(BYTES)


@pytest.mark.parametrize("status", [403, 500])
def test_nobody_says_that_something_was_written_if_it_was_not(far, server, status):
    folder = far.Folder(server / "")
    assert folder.read(["b", "numbers"], 1 << 20) == [None, BYTES]
    server.change = lambda path, times, body: (status, b"") if path in ("b", "numbers") else None
    changes = [
        lambda: folder.put([("a", b"a"), ("b", b"b"), ("numbers", b"c")]),
        lambda: folder.sizes(["a", "numbers"]),
        lambda: far.File(server / "numbers"),
    ]
    for change in changes:
        with pytest.raises(OSError, match=str(status)) as caught:
            change()
        assert not isinstance(caught.value, FileNotFoundError)
    server.change = lambda path, times, body: None
    server.take()
    assert folder.read(["a", "b", "numbers"], 1 << 20) == [b"a", None, BYTES]
    assert len(server.take()) == 3


@pytest.mark.parametrize("status", [401, 403, 500])
def test_an_error_is_no_missing_file(far, server, status):
    (server.folder / "a").write_bytes(b"a")
    file, folder = far.File(server / "numbers"), far.Folder(server / "")
    server.change = lambda path, times, body: (status, b"")
    for read in lambda: file.read(5, 9), lambda: folder.read(["a"], 5):
        with pytest.raises(OSError, match=str(status)) as caught:
            read()
        assert not isinstance(caught.value, FileNotFoundError)
    # What went wrong once is asked for again.
    server.change = lambda path, times, body: None
    assert file.read(5, 9) == BYTES[5:9] and folder.read(["a"], 5) == [b"a"]


def test_a_server_without_parts(far, server):
    """It sends the whole file, whatever one asks for. Nobody gets the bytes of another place then."""
    server.change = lambda path, times, body: (200, BYTES) if body else None
    file = far.File(server / "numbers", 1000)
    for part in (0, 9), (100, 200), (299_000, 300_000), (100_000, 280_000):
        with pytest.raises(OSError, match="the server has sent 300000 bytes"):
            file.read(*part)
    assert file.read(0, 300_000) == BYTES and far.Folder(server / "").read(["numbers"], 1 << 20) == [BYTES]


@pytest.mark.parametrize("protocol", ["http", "s3"])
@pytest.mark.parametrize("knows", ["the last bytes", "no last bytes"])
def test_a_server_that_refuses_parts_behind_the_end(far, server, protocol, knows):
    """The standard says that a server sends what there is, but that of ESA's Sentinel-2 samples says that there is no
    such part. This is about whole files, of which nobody knows the length before."""
    refused = []

    def find(file, part):
        start, _, end = (part or "").removeprefix("bytes=").partition("-")
        is_behind = start and end and file.is_file() and int(end) >= file.stat().st_size
        if is_behind or knows == "no last bytes" and part and not start:
            refused.append(file.name)
            return 416, b""
        return None

    server.find = find
    source = server / ""
    if protocol == "s3":
        pytest.importorskip("s3fs")
        (server.folder / "bucket").symlink_to(server.folder)
        options = {"anon": True, "endpoint_url": source, "skip_instance_cache": True}
        source = fsspec.filesystem("s3", **options).get_mapper("bucket")
    folder = far.Folder(source)
    for _ in range(20):
        assert folder.read(["numbers"], 1 << 20) == [BYTES]
    # Once is enough to learn it.
    assert len(refused) == (1 if knows == "the last bytes" else 2)


def test_files_with_nothing_in_them(far, server):
    """No server has a part of them, which is no reason to ask for others in another way."""
    (server.folder / "empty").write_bytes(b"")
    server.find = lambda file, part: (416, b"") if part and file.is_file() and not file.stat().st_size else None
    folder = far.Folder(server / "")
    assert folder.read(["empty"], 10) == [b""]
    server.take()
    assert folder.read(["numbers"], 1 << 20) == [BYTES]
    assert [part[:8] for _, part in server.take()] == ["bytes=0-"]


def test_a_key_stops_it(far, server, key):
    file = far.File(server / "numbers")
    server.delay = 5
    begin = time.perf_counter()
    key(0.5)
    with pytest.raises(KeyboardInterrupt):
        file.read(0, 10)
    assert time.perf_counter() - begin < 4
    server.delay = 0
    assert file.read(0, 10) == BYTES[:10]


def test_a_key_at_the_wrong_moment(far):
    """A lock of Python can be in disorder then. This is the error about that."""

    class Source:
        size = 10

        def read_many(self, ranges):
            try:
                raise KeyboardInterrupt
            finally:
                threading.Lock().release()

    with pytest.raises(KeyboardInterrupt):
        far.File(Source()).read(0, 10)


def test_nobody_waits_for_what_nobody_wants(far, server):
    far.File(server / "numbers").read(0, 1)
    server.delay, server.late = 2, {"GET"}
    begin = time.perf_counter()
    far.ask_and_leave(server / "numbers")
    assert time.perf_counter() - begin < 1


# ---- threads, loops and processes ----


def test_several_threads(far, server):
    file = far.File(server / "numbers")
    ranges = [(at, at + 40_000) for at in range(0, 250_000, 9000)] * 5
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert list(pool.map(file.read, *zip(*ranges))) == [BYTES[a:b] for a, b in ranges]


def test_the_file_system_of_a_program_with_a_loop(far, server):
    async def inside():
        system = fsspec.filesystem("http", asynchronous=True)
        return far.Folder(fsspec.FSMap(server / "", system)).read(["numbers"], 1 << 20)

    assert asyncio.run(asyncio.wait_for(inside(), 60)) == [BYTES]


# A program of its own, because it can wait for ever.
FORKS = """
import gc, os, sys
sys.path.insert(0, sys.argv[1])
from from_afar import File

address, bytes_, goes_on = sys.argv[2], open(sys.argv[3], "rb").read(), sys.argv[4] == "True"

def is_right(file):
    return file.read_many([(5, 9), (100_000, 300_000)]) == [bytes_[5:9], bytes_[100_000:]] and file.read(7, 9) == bytes_[7:9]

file, opened = File(address), File(open(sys.argv[3], "rb"))
assert is_right(file)
for _ in range(4):
    # This was asked for before the fork, and only the parent gets the answer.
    if file:
        file.begin([(120_000, 130_000)])
    if not goes_on:
        # Only fsspec knows the connections now. It forgets them in a new process, and then they could be closed.
        file = None
    if child := os.fork():
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    else:
        code = 1
        try:
            found = is_right(file or File(address)) and is_right(opened)
            found = found and (file is None or file.read(120_000, 130_000) == bytes_[120_000:130_000])
            file = None
            gc.collect()
            code = 0 if found else 2
        finally:
            os._exit(code)
    # The connections of this process are still what it waits for.
    assert is_right(file or File(address)) and is_right(opened)
print("done")
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
@pytest.mark.parametrize("goes_on", [True, False])
def test_after_a_fork(far, server, goes_on):
    """A child must not close what its parent waits for."""
    folder = pathlib.Path(far.__file__).parent
    command = [
        sys.executable,
        "-W",
        "ignore",
        "-c",
        FORKS,
        folder,
        server / "numbers",
        server.folder / "numbers",
        str(goes_on),
    ]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert done.stdout == "done\n", done.stderr[-2000:]


def test_damaged_answers(far, server):
    """Bytes that are missing give an error."""
    rng = random.Random(3)

    def change(path, times, body):
        if not body or rng.random() > 0.3:
            return None
        return 206, body[: rng.randrange(len(body))] if rng.random() < 0.5 else body + b"more"

    results = collections.Counter()
    for i in range(200):
        if i % 5 == 0:  # What has come stays, and nobody asks for it again.
            server.change = lambda path, times, body: None
            file = far.File(server / "numbers")
            server.change = change
        start = rng.randrange(299_000)
        end = rng.randrange(start, 300_000)
        try:
            assert file.read(start, end) == BYTES[start:end]
            results["read"] += 1
        except OSError as error:
            assert "the server has sent" in str(error)
            results["error"] += 1
    assert results["error"] > 5 and results["read"] > 5


def test_the_beginning_comes_with_the_size(far, server):
    server.delay = 0.2

    def read():
        return far.File(server / "numbers", 1000).read(0, 1000)

    assert in_time(server, 2, read) == BYTES[:1000]
    # A shorter file is as usual.
    (server.folder / "short").write_bytes(BYTES[:10])
    server.delay, file = 0, far.File(server / "short", 1000)
    assert (file.size, file.read(0, 10)) == (10, BYTES[:10])
