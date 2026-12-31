"""Files of servers that stay on a disk: the cache of the crate bolide-far."""

import hashlib
import multiprocessing
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from servers import BYTES
from test_far import buckets

OTHER = bytes(byte ^ 255 for byte in BYTES)
LONG = random.Random(2).randbytes((1 << 24) + 300_000)
PART = 1 << 16


def tagged(command, path, body):
    return {"ETag": f'"{hashlib.md5(body).hexdigest()}"'}


@pytest.fixture
def cache(tmp_path_factory, monkeypatch, server):
    folder = tmp_path_factory.mktemp("cache") / "a" / "b"
    monkeypatch.setenv("BOLIDE_CACHE", str(folder))
    monkeypatch.delenv("BOLIDE_CACHE_GB", raising=False)
    server.say = tagged
    return folder


def shares(cache):
    return sorted(path for path in cache.glob("*/*") if not path.name.startswith("."))


def sent(server):
    """The bytes that have gone out since the last time."""
    bytes_, server.sent = server.sent, 0
    return bytes_


@pytest.mark.parametrize("protocol", ["http", "s3"])
@pytest.mark.parametrize("first", [0, 1000])
def test_a_file_comes_once(far, server, cache, protocol, first):
    (server.folder / "long").write_bytes(LONG)
    source = buckets(server).open("bucket/long") if protocol == "s3" else server / "long"
    end = 1 << 24
    ranges = [
        (0, 1000),
        (200_000, 200_010),
        (end - 10, end + 10),
        (end - 200_000, end + 200_000),
        (len(LONG) - 9, len(LONG)),
    ]
    file = far.File(source, first)
    assert file.read_soon(ranges) == [LONG[slice(*part)] for part in ranges]
    # What comes with the parts that somebody wants is less than one part on both sides.
    assert 0 < sent(server) < 400_000 + 9 * PART
    server.take()
    file = far.File(source, first)
    assert file.read_soon(ranges) == [LONG[slice(*part)] for part in ranges]
    assert file.read_many(ranges) == [LONG[slice(*part)] for part in ranges]
    assert (sent(server), len(server.take())) == (0, 1 if first else 0)
    # Only what is missing between two parts that are there.
    assert file.read(0, 300_000) == LONG[:300_000]
    assert sent(server) <= 300_000
    assert far.File(source, first).read(0, len(LONG)) == LONG
    sent(server)
    assert far.File(source, first).read(0, len(LONG)) == LONG
    assert sent(server) == 0
    assert len(shares(cache)) == 2


@pytest.mark.parametrize("protocol", ["http", "s3"])
def test_nobody_gets_old_bytes(far, server, cache, protocol):
    source = buckets(server).open("bucket/numbers") if protocol == "s3" else server / "numbers"
    old = far.File(source)
    assert old.read(0, 100_000) == BYTES[:100_000]
    (server.folder / "numbers").write_bytes(OTHER)
    file = far.File(source, 1000)
    assert file.read(0, 100_000) == OTHER[:100_000]
    # Whoever has the old one open does not get bytes of the new one.
    with pytest.raises(OSError, match="replaced this file on the server"):
        old.read(200_000, 200_010)
    assert far.File(source).read(0, len(OTHER)) == OTHER
    (server.folder / "numbers").unlink()
    with pytest.raises(FileNotFoundError):
        far.File(source, 1000)


def test_a_file_that_is_replaced_within_a_second(far, server, cache):
    """The time that the server says is the same, and so is the length."""
    time = {"Last-Modified": "Thu, 31 Dec 2026 15:00:00 GMT"}
    server.say = lambda command, path, body: {**tagged(command, path, body), **time}
    for bytes_ in (BYTES, OTHER, BYTES):
        (server.folder / "numbers").write_bytes(bytes_)
        for _ in range(2):
            assert far.File(server / "numbers", 1000).read(0, 200_000) == bytes_[:200_000]
            assert far.Folder(server / "").read(["numbers"], 1 << 20) == [bytes_]


@pytest.mark.parametrize("protocol", ["http", "s3"])
def test_many_small_files(far, server, cache, protocol):
    files = {f"chunks/{i}": random.Random(i).randbytes(i * i * 40) for i in range(50)}
    (server.folder / "chunks").mkdir()
    for path, bytes_ in files.items():
        (server.folder / path).write_bytes(bytes_)
    folder = far.Folder(buckets(server).get_mapper("bucket") if protocol == "s3" else server / "")
    names = [*files, "chunks/none"]
    for turn in range(3):
        assert folder.read(names, 1 << 20) == [*files.values(), None]
        assert (sent(server) > 0) == (turn == 0)
        assert folder.last("chunks/49", 1000) == files["chunks/49"][-1000:]
        assert sent(server) == 0
    files["chunks/7"] = b"other"
    folder.put([("chunks/7", b"other")])
    (server.folder / "chunks/8").unlink()
    assert folder.read(names, 1 << 20) == [None if path.endswith("/8") else files[path] for path in files] + [None]
    assert sent(server) == len(files["chunks/7"])
    # A part of a file that nobody has asked for before, and one of a file that is not as long.
    (server.folder / "chunks/new").write_bytes(BYTES)
    for _ in range(2):
        assert folder.last("chunks/new", 70_000) == BYTES[-70_000:]
        with pytest.raises(OSError, match="the server has sent 5 bytes"):
            folder.last("chunks/7", 6)
    # The same file by another way.
    source = buckets(server).open("bucket/chunks/new") if protocol == "s3" else server / "chunks/new"
    sent(server)
    assert far.File(source).read(290_000, 300_000) == BYTES[290_000:]
    assert sent(server) == 0


@pytest.mark.parametrize("status, body", [(416, b""), (403, b"no"), (200, None)])
def test_a_server_that_knows_only_some_parts(far, server, cache, status, body):
    """It refuses a part that ends behind the end of the file, or sends all of the file then."""

    def find(path, part):
        whole = path.read_bytes()
        start, end = (part or "bytes=0-0").removeprefix("bytes=").split("-")
        return (status, whole if body is None else body) if start and int(end) >= len(whole) else None

    server.find = find
    (server.folder / "small").write_bytes(BYTES[:100])
    for _ in range(2):
        assert far.File(server / "small", 50).read(0, 100) == BYTES[:100]
        assert far.File(server / "numbers", 1000).read(290_000, 300_000) == BYTES[290_000:]


def test_a_server_that_refuses_a_question_about_a_tag(far, server, cache):
    """What is on the disk may not make anything fail that works without it."""
    has_tag = []
    server.listen = lambda headers: has_tag.append("If-None-Match" in headers)
    server.find = lambda path, part: (400, b"") if has_tag[-1] else None
    folder = far.Folder(server / "")
    for _ in range(2):
        assert folder.read(["numbers"], 1 << 20) == [BYTES]
        assert folder.last("numbers", 10) == BYTES[-10:]
        assert far.File(server / "numbers", 1000).read(0, len(BYTES)) == BYTES
    assert any(has_tag)


def test_files_that_are_too_long(far, server, cache):
    folder = far.Folder(server / "")
    assert folder.read(["numbers"], len(BYTES)) == [BYTES]
    for _ in range(2):
        with pytest.raises(OSError, match="it has more than 299999 bytes"):
            folder.read(["numbers"], len(BYTES) - 1)


def flip(path):
    bytes_ = bytearray(path.read_bytes())
    bytes_[random.Random(3).randrange(4096, len(bytes_))] ^= 1
    path.write_bytes(bytes_)


@pytest.mark.parametrize(
    "damage",
    [
        flip,
        lambda path: path.write_bytes(path.read_bytes()[:-1]),
        lambda path: path.write_bytes(path.read_bytes()[:4096] + bytes(len(BYTES))),
        lambda path: path.write_bytes(bytes(path.stat().st_size)),
        lambda path: path.write_bytes(b""),
        lambda path: path.write_bytes(path.read_bytes()[:10] + b"?" + path.read_bytes()[11:]),
        Path.unlink,
    ],
)
def test_what_a_disk_can_do(far, server, cache, damage):
    """Whatever is not as it was written is not there."""
    folder = far.Folder(server / "")
    assert folder.read(["numbers"], 1 << 20) == [BYTES]
    for read in (
        lambda: folder.read(["numbers"], 1 << 20)[0],
        lambda: far.File(server / "numbers", 1000).read(0, len(BYTES)),
        lambda: b"".join(far.File(server / "numbers").read_many([(0, 150_000), (150_000, len(BYTES))])),
    ):
        damage(shares(cache)[0])
        # After the first one, the damage is gone, and after the second one, all of it is there.
        assert read() == BYTES and read() == BYTES
        sent(server)
        assert read() == BYTES
        assert sent(server) == 0


def test_a_disk_that_changes_while_somebody_waits(far, server, cache, monkeypatch):
    """Between the question and the answer, another process has deleted the file."""
    folder = far.Folder(server / "")
    assert folder.read(["numbers"], 1 << 20) == [BYTES]
    server.listen = lambda headers: [path.unlink() for path in shares(cache)] if "If-None-Match" in headers else None
    assert folder.read(["numbers"], 1 << 20) == [BYTES]


def test_files_without_a_tag_do_not_stay(far, server, cache):
    server.say = lambda command, path, body: {"Last-Modified": "Thu, 31 Dec 2026 15:00:00 GMT"}
    for _ in range(2):
        assert far.File(server / "numbers").read(0, 10) == BYTES[:10]
        assert far.Folder(server / "").read(["numbers"], 1 << 20) == [BYTES]
        assert sent(server) > len(BYTES)
    assert shares(cache) == []


@pytest.mark.parametrize("first", [0, 1000])
def test_a_server_that_says_the_tag_only_without_bytes(far, server, cache, first):
    server.say = lambda command, path, body: tagged(command, path, body) if command == "HEAD" else {}
    for bytes_ in (BYTES, OTHER):
        (server.folder / "numbers").write_bytes(bytes_)
        assert far.File(server / "numbers", first).read(PART, len(BYTES)) == bytes_[PART:]
        assert sent(server) > 200_000
        # Only the first bytes come each time, because nobody can say of them which version they are from.
        assert far.File(server / "numbers", first).read(PART, len(BYTES)) == bytes_[PART:]
        assert sent(server) == (PART if first else 0)


def test_there_is_never_too_much(far, server, cache, monkeypatch):
    monkeypatch.setenv("BOLIDE_CACHE_GB", "0.002")
    names = [f"file{i}" for i in range(60)]
    for name in names:
        (server.folder / name).write_bytes(hashlib.md5(name.encode()).digest() * 6000)
    folder = far.Folder(server / "")
    for name in names:
        # The first one is always in use.
        for path in shares(cache):
            os.utime(path, (path.stat().st_atime, path.stat().st_mtime - 100))
        found = folder.read([names[0], name], 1 << 20)
        assert found == [(server.folder / each).read_bytes() for each in (names[0], name)]
        assert sum(path.stat().st_size for path in shares(cache)) < 2_300_000
    assert len(shares(cache)) > 10
    sent(server)
    folder.read([names[0], names[-1]], 1 << 20)
    assert sent(server) == 0
    folder.read([names[1]], 1 << 20)
    assert sent(server) == 96_000


def test_a_folder_that_nobody_can_make(far, server, cache, monkeypatch, tmp_path):
    (tmp_path / "file").write_bytes(b"")
    monkeypatch.setenv("BOLIDE_CACHE", str(tmp_path / "file" / "cache"))
    with pytest.raises(OSError, match="file"):
        far.File(server / "numbers")
    monkeypatch.setenv("BOLIDE_CACHE", "")
    assert far.File(server / "numbers").read(0, 10) == BYTES[:10]
    # A folder at home, which a shell would have found.
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("BOLIDE_CACHE", "~/mine")
    assert far.File(server / "numbers").read(0, 10) == BYTES[:10]
    assert len(shares(tmp_path / "mine")) == 1


@pytest.mark.skipif(os.name == "nt", reason="this is about the permissions of other systems")
def test_nobody_else_can_read_it(far, server, cache):
    far.File(server / "numbers").read(0, 10)
    assert cache.stat().st_mode & 0o777 == 0o700
    assert (cache / "CACHEDIR.TAG").read_text().startswith("Signature: 8a477f597d28d172789f06886806bc55")


READER = """
import importlib.machinery, importlib.util, random, sys

path, source, seed = sys.argv[1:]
loader = importlib.machinery.ExtensionFileLoader("from_afar", path)
far = importlib.util.module_from_spec(importlib.util.spec_from_loader("from_afar", loader))
loader.exec_module(far)
chance, replaced = random.Random(int(seed)), 0
for _ in range(60):
    file, pieces = far.File(source, chance.choice([0, 1000])), []
    try:
        for _ in range(5):
            start = chance.randrange(file.size - 100_000)
            pieces.append(file.read(start, start + chance.choice([10, 100_000])))
    except OSError as error:
        assert "replaced this file on the server" in str(error), error
        replaced += 1
    # All bytes of a version are the same.
    assert len(set(b"".join(pieces))) <= 1, "bytes of two versions"
print("fine", replaced)
"""


def test_several_processes_with_one_folder(far, server, cache, monkeypatch):
    """They write the same parts at the same time, there is not enough room, and somebody replaces the file."""
    monkeypatch.setenv("BOLIDE_CACHE_GB", "0.004")
    numbers = server.folder / "numbers"
    numbers.write_bytes(bytes(1_000_000))
    command = [sys.executable, "-c", READER, far.__file__, server / "numbers"]
    readers = [subprocess.Popen([*command, str(i)], stdout=subprocess.PIPE, text=True) for i in range(6)]
    version = 0
    while any(reader.poll() is None for reader in readers):
        version = version % 255 + 1
        new = server.folder / "new"
        new.write_bytes(bytes([version]) * 1_000_000)
        with server.lock:
            os.replace(new, numbers)
        try:
            readers[0].wait(0.05)
        except subprocess.TimeoutExpired:
            pass
    answers = [reader.communicate()[0] for reader in readers]
    assert all(answer.startswith("fine") for answer in answers), answers


def read_in_child(far, source, answers):
    answers.put(far.File(source).read(0, len(BYTES)) == BYTES)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_a_child_uses_the_same_folder(far, server, cache):
    assert far.File(server / "numbers").read(0, len(BYTES)) == BYTES
    sent(server)
    fork = multiprocessing.get_context("fork")
    answers = fork.SimpleQueue()
    child = fork.Process(target=read_in_child, args=(far, server / "numbers", answers))
    child.start()
    assert answers.get()
    child.join()
    assert sent(server) == 0
