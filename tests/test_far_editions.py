"""Files on servers that somebody replaces, and other habits of real servers: the crate bolide-far."""

import gzip
import hashlib
import time

import pytest

from servers import BYTES
from test_far import buckets

OTHER = bytes(byte ^ 255 for byte in BYTES)


def tagged(command, path, body):
    """What most servers say with each answer."""
    return {"ETag": f'"{hashlib.md5(body).hexdigest()}"'}


def timed(command, path, body):
    return {"Last-Modified": f"Thu, 31 Dec 2026 15:00:{body[0] % 60:02} GMT"}


def both(command, path, body):
    return {**tagged(command, path, body), **timed(command, path, body)}


def place(server, protocol):
    return buckets(server).open("bucket/numbers") if protocol == "s3" else server / "numbers"


@pytest.mark.parametrize("protocol, say", [("http", tagged), ("http", timed), ("http", both), ("s3", tagged)])
@pytest.mark.parametrize("first", [0, 1000])
def test_nobody_mixes_two_versions(far, server, protocol, say, first):
    server.say = say
    source = place(server, protocol)
    file = far.File(source, first)
    assert file.read(0, 10) == BYTES[:10]
    (server.folder / "numbers").write_bytes(OTHER)
    # What has come already is of the first version.
    assert file.read(0, 10) == BYTES[:10]
    for read in (lambda: file.read(200_000, 200_010), lambda: file.read_many([(200_000, 200_010), (5, 9)])):
        server.take()
        with pytest.raises(OSError, match="replaced this file on the server"):
            read()
    # Nobody asks for more of it.
    assert server.take() == []
    file = far.File(source, first)
    assert (file.read(0, 10), file.read(200_000, 200_010)) == (OTHER[:10], OTHER[200_000:200_010])


def test_a_version_of_another_length(far, server):
    """This server says no more than it has to."""
    file = far.File(server / "numbers")
    (server.folder / "numbers").write_bytes(OTHER + b"more")
    with pytest.raises(OSError, match="replaced this file on the server"):
        file.read(0, 10)
    assert far.File(server / "numbers").size == len(BYTES) + 4


@pytest.mark.parametrize("protocol", ["http", "s3"])
def test_a_file_that_is_replaced_while_it_is_opened(far, server, protocol):
    """The size comes in front of the first bytes or behind them."""
    server.say = tagged
    source = place(server, protocol)
    for replaced in ("HEAD", "GET"):
        (server.folder / "numbers").write_bytes(BYTES)

        def say(command, path, body, replaced=replaced):
            if command == replaced:
                server.replace("numbers", OTHER)
            return tagged(command, path, body)

        server.say = say
        for _ in range(2):
            file = far.File(source, 1000)
            assert file.size == len(BYTES)
            try:
                found = file.read(0, 1000) + file.read(200_000, 200_010)
            except OSError as error:
                assert "replaced this file on the server" in str(error)
            else:
                assert found in (BYTES[:1000] + BYTES[200_000:200_010], OTHER[:1000] + OTHER[200_000:200_010])
        assert found == OTHER[:1000] + OTHER[200_000:200_010]


def test_several_machines_with_one_address(far, server):
    """Each of them has a tag of its own for the same file."""
    tags = iter(range(1000))
    server.say = lambda command, path, body: {**timed(command, path, body), "ETag": f'"{next(tags)}"'}
    file = far.File(server / "numbers", 1000)
    for at in range(0, 299_000, 80_000):
        assert file.read(at, at + 10) == BYTES[at : at + 10]


@pytest.mark.parametrize("name", ["gzip", "x-gzip"])
def test_a_file_that_the_server_calls_packed(far, server, name):
    """Web servers say this of all files whose names end with `.gz`. The bytes are those of the file for all that."""
    packed = gzip.compress(BYTES)
    (server.folder / "a.gz").write_bytes(packed)
    server.say = lambda command, path, body: {"Content-Encoding": name}
    file = far.File(server / "a.gz", 100)
    assert (file.size, file.read(0, len(packed))) == (len(packed), packed)
    assert far.File(server / "a.gz").read(5000, 5010) == packed[5000:5010]
    assert far.Folder(server / "").read(["a.gz"], 1 << 20) == [packed]


def test_a_server_that_packs_files_on_their_way(far, server):
    asked = []
    server.say = lambda command, path, body: {}
    server.listen = lambda headers: asked.append(headers.get("Accept-Encoding"))
    file = far.File(server / "numbers")
    assert file.read(200_000, 200_010) == BYTES[200_000:200_010]
    assert set(asked) == {"identity"}


def test_a_server_that_says_nothing_without_bytes(far, server):
    """Some know no `HEAD`, or allow only one kind of question for an address with a signature."""
    for status in (405, 403, 501):
        server.find = lambda path, part, status=status: None if part else (status, b"")
        file = far.File(server / "numbers")
        assert (file.size, file.read(5, 1000)) == (len(BYTES), BYTES[5:1000])
        assert server.take()[0] == ("numbers", "bytes=0-0")
    (server.folder / "empty").write_bytes(b"")
    server.find = lambda path, part: (416, b"") if part else (405, b"")
    assert far.File(server / "empty").size == 0
    # Chunks without a length.
    server.find = lambda path, part: None
    server.say = lambda command, path, body: {"Content-Length": None} if command == "HEAD" else {}
    assert far.File(server / "numbers").size == len(BYTES)


def test_a_server_that_says_how_long_to_wait(far, server):
    server.change = lambda path, times, body: (429, b"") if times == 1 else None
    server.say = lambda command, path, body: {"Retry-After": 2}
    file = far.File(server / "numbers")
    begin = time.perf_counter()
    assert file.read(5, 1000) == BYTES[5:1000]
    assert 2 <= time.perf_counter() - begin < 10
    # Nobody waits for hours.
    server.change = lambda path, times, body: (429, b"")
    server.say = lambda command, path, body: {"Retry-After": 4000}
    begin = time.perf_counter()
    with pytest.raises(OSError, match="429"):
        file.read(200_000, 200_010)
    assert time.perf_counter() - begin < 1
