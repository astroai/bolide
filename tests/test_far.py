"""Files on servers, everything else that fsspec knows, and files that are open in Python: the crate bolide-far."""

import asyncio
import collections
import concurrent.futures
import gzip
import http.server
import io
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

fsspec = pytest.importorskip("fsspec")

BYTES = random.Random(1).randbytes(300_000)


@pytest.fixture(scope="module")
def far(load):
    return load("bolide-far", "from_afar")


class Server(http.server.ThreadingHTTPServer):
    """The files of a folder over HTTP."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self, folder):
        self.folder, self.delay = pathlib.Path(folder), 0
        # The path and the range of everything that somebody has asked for, and how many answers were due at most.
        self.questions, self.busy, self.most = [], 0, 0
        # What to say instead of the right answer, or None: from the path, how often it was asked for, and the bytes.
        self.change = lambda path, times, body: None
        # The status and the bytes for a file and a range, or None if this server is like others.
        self.find = lambda path, part: None
        self.times, self.lock = collections.Counter(), threading.Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def __truediv__(self, name):
        return f"http://127.0.0.1:{self.server_port}/{name}"

    def take(self):
        """The questions since the last time, without those that only ask for the size of a file."""
        questions, self.questions = self.questions, []
        return [(name, part) for command, name, part in questions if command == "GET"]


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        server, name, part = self.server, self.path.lstrip("/"), self.headers.get("Range")
        with server.lock:
            server.questions.append((self.command, name, part))
            server.times[name, part] += 1
            times = server.times[name, part]
            server.busy += 1
            server.most = max(server.most, server.busy)
        time.sleep(server.delay)
        status, body = server.find(server.folder / name, part) or self.find(server.folder / name, part)
        status, body = server.change(name, times, body) or (status, body)
        with server.lock:
            server.busy -= 1
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_HEAD = do_GET

    def find(self, path, part):
        if not path.is_file():
            return 404, b""
        body = path.read_bytes()
        if part is None:
            return 200, body
        start, end = part.removeprefix("bytes=").split("-")
        body = body[-int(end) :] if not start else body[int(start) : int(end) + 1 if end else None]
        return 206, body

    def log_message(self, *text):
        pass


@pytest.fixture
def server(tmp_path):
    pytest.importorskip("aiohttp")
    (tmp_path / "numbers").write_bytes(BYTES)
    server = Server(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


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


@pytest.mark.parametrize("status", [401, 403, 500])
def test_an_error_is_no_missing_file(far, server, status):
    (server.folder / "a").write_bytes(b"a")
    file, folder = far.File(server / "numbers"), far.Folder(server / "")
    server.change = lambda path, times, body: (status, b"")
    for read in lambda: file.read(5, 9), lambda: folder.read(["a"], 5):
        with pytest.raises(OSError, match=str(status)):
            read()
    # What went wrong once is asked for again.
    server.change = lambda path, times, body: None
    assert file.read(5, 9) == BYTES[5:9] and folder.read(["a"], 5) == [b"a"]


def test_a_server_without_parts(far, server):
    """It sends the whole file, whatever one asks for. Nobody gets the bytes of another place then."""
    server.change = lambda path, times, body: (200, BYTES) if body else None
    file = far.File(server / "numbers")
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


def test_a_key_stops_it(far, server):
    file = far.File(server / "numbers")
    server.delay = 5
    begin = time.perf_counter()
    threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        file.read(0, 10)
    assert time.perf_counter() - begin < 4
    server.delay = 0
    assert file.read(0, 10) == BYTES[:10]


def test_nobody_waits_for_what_nobody_wants(far, server):
    far.File(server / "numbers").read(0, 1)
    server.delay = 2
    begin = time.perf_counter()
    source = fsspec.open(server / "numbers")
    source.fs.size = lambda path: len(BYTES)
    try:
        far.ask_and_leave(source)
    finally:
        del source.fs.size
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

    file = far.File(server / "numbers")
    server.change, results = change, collections.Counter()
    for _ in range(200):
        start = rng.randrange(299_000)
        end = rng.randrange(start, 300_000)
        try:
            assert file.read(start, end) == BYTES[start:end]
            results["read"] += 1
        except OSError as error:
            assert "the server has sent" in str(error)
            results["error"] += 1
    assert results["error"] > 5 and results["read"] > 5
