"""Files that somebody closes, child processes, odd file systems, and questions without an answer: bolide-far again."""

import asyncio
import concurrent.futures
import gc
import gzip
import io
import json
import os
import random
import signal
import tempfile
import threading
import time

import pytest

from servers import BYTES

fsspec = pytest.importorskip("fsspec")
from fsspec.asyn import AsyncFileSystem  # noqa: E402
from fsspec.spec import AbstractFileSystem  # noqa: E402

MB = 1 << 20


class Plain(AbstractFileSystem):
    """A file system without async, as fsspec has them for sftp, smb, zip and GitHub."""

    protocol, cachable, size_, busy, pause = "plain", False, 100, 0, 0

    def info(self, path, **_):
        return {"name": path, "size": self.size_, "type": "file"}

    def cat_file(self, path, start=None, end=None, **_):
        time.sleep(self.pause)
        if self.busy:
            self.busy -= 1
            raise OSError("503 Slow Down")
        return bytes(end - start)


class Source:
    def __init__(self, system, path):
        self.fs, self.path = system, path


def in_time(seconds, call):
    """What it returns, or an error if somebody waits for ever."""
    found = concurrent.futures.Future()
    threading.Thread(target=lambda: found.set_result(call()), daemon=True).start()
    return found.result(seconds)


def test_nobody_waits_for_ever_after_a_question_that_nobody_needs(far):
    system = Plain()
    system.size_, system.pause = 100 * MB, 0.2
    file = far.File(Source(system, "x"))
    # More than 64 MB in all, so the first range goes again while the server still sends it.
    file.begin([(0, 40 * MB), (41 * MB, 60 * MB)])
    file.begin([(61 * MB, 90 * MB)])
    assert in_time(5, lambda: file.read(41 * MB, 41 * MB + 5)) == bytes(5)


def test_what_nobody_needs_does_not_have_to_come(far):
    class Slow(AsyncFileSystem):
        protocol, cachable, begun, ended = "slow", False, 0, 0

        async def _info(self, path, **_):
            return {"name": path, "size": 100, "type": "file"}

        async def _cat_file(self, path, start=None, end=None, **_):
            self.begun += 1
            try:
                await asyncio.sleep(60)
            finally:
                self.ended += 1

    system = Slow()
    far.ask_and_leave(Source(system, "x"))
    # The question has begun before this one, or never will.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), system.loop).result(10)
    end = time.monotonic() + 10
    while system.ended < system.begun and time.monotonic() < end:
        time.sleep(0.01)
    assert system.ended == system.begun, "it is still asleep"


@pytest.mark.parametrize("wrong", ["too few", "panic"])
def test_nobody_waits_for_ever_for_a_broken_file_system(far, wrong):
    class Panic(BaseException):
        """As pyo3_runtime.PanicException and asyncio.CancelledError, which are no Exception either."""

    class Broken(Plain):
        def cat_ranges(self, *_, **__):
            if wrong == "panic":
                raise Panic
            return []

    def read():
        with pytest.raises(OSError):
            far.File(Source(Broken(), "x")).read(0, 5)
        return True

    assert in_time(5, read)


def test_a_file_that_somebody_has_closed(far, tmp_path):
    (tmp_path / "a").write_bytes(b"a" * 100)
    (tmp_path / "b").write_bytes(b"b" * 100)
    with open(tmp_path / "a", "rb") as opened:
        file = far.File(opened)
    with open(tmp_path / "b", "rb"):  # it gets the same number
        assert file.read(0, 5) == b"aaaaa"
    many = [far.File(open(tmp_path / "a", "rb")) for _ in range(3)]
    numbers = len(os.listdir("/proc/self/fd")) if os.path.exists("/proc/self/fd") else 0
    del many, file
    gc.collect()
    assert not numbers or len(os.listdir("/proc/self/fd")) <= numbers - 4


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
@pytest.mark.parametrize("kind", ["r+b", "TemporaryFile", "NamedTemporaryFile", "gzip"])
def test_an_open_file_in_many_children(far, tmp_path, kind):
    data = b"".join(i.to_bytes(4, "little") for i in range(MB // 4))
    if "Temporary" in kind:
        opened = getattr(tempfile, kind)()
        opened.write(data)
    else:
        path = tmp_path / "numbers"
        with (gzip.open if kind == "gzip" else open)(path, "wb") as file:
            file.write(data)
        opened = gzip.open(path) if kind == "gzip" else open(path, "r+b")
    file = far.File(opened)
    assert file.size == len(data)
    children = []
    for seed in range(4):
        child = os.fork()
        if not child:
            rng, wrong, errors = random.Random(seed), 0, 0
            for _ in range(100):
                at = rng.randrange(len(data) - 70_000)
                try:
                    wrong += file.read(at, at + 70_000) != data[at : at + 70_000]
                except OSError as error:
                    errors += "another process has opened this file" in str(error)
            os._exit(1 if wrong else 2 if errors == 100 else 3 if errors else 0)
        children.append(child)
    # Nobody can read a packed file at several places at once. So a child says that, instead of giving other bytes.
    codes = [os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) for child in children]
    assert codes == [2 if kind == "gzip" else 0] * 4
    assert file.read(0, len(data)) == data


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_bytes_that_are_open_in_a_child(far):
    file = far.File(io.BytesIO(BYTES))
    if not (child := os.fork()):
        os._exit(file.read(5, 1000) != BYTES[5:1000])
    assert os.waitpid(child, 0)[1] == 0


@pytest.mark.parametrize("where", ["memory", "disk"])
def test_an_address_with_a_compression(far, tmp_path, where):
    address = f"memory://{tmp_path.name}.gz" if where == "memory" else f"file://{tmp_path}/a.gz"
    with fsspec.open(address, "wb", compression="gzip") as file:
        file.write(b"numbers")
    source = fsspec.open(address, "rb", compression="gzip")
    with pytest.raises(TypeError, match="packed with gzip"):
        far.File(source)
    with source as unpacked:
        file = far.File(unpacked)
        assert file.read(0, file.size) == b"numbers"


def test_files_at_the_root_of_a_file_system(far, tmp_path):
    """kerchunk and VirtualiZarr make such folders, and nobody has a file with the name "/a" there."""
    (tmp_path / "refs.json").write_text(json.dumps({"version": 1, "refs": {"a": "text"}}))
    folder = fsspec.get_mapper("reference://", fo=str(tmp_path / "refs.json"))
    assert folder["a"] == b"text"
    assert far.Folder(folder).read(["a"], 100) == [b"text"]


def test_an_address_that_ends_with_a_slash(far, server):
    server.find = lambda path, part: (200, b"numbers")
    server.change = lambda path, times, body: None if path.endswith("/") else (404, b"")
    assert far.File(server / "api/files/7/content/").read(0, 7) == b"numbers"


def test_what_went_wrong_is_asked_for_again(far, server):
    file = far.File(server / "numbers")
    server.delay = 1
    # Both come with one question.
    file.begin([(0, 70_000), (80_000, 160_000)])
    threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        file.read(0, 70_000)
    server.delay = 0
    assert file.read(0, 70_000) == BYTES[:70_000]


def test_after_a_key_nobody_asks_for_more(far):
    """A reader that only asks ahead of time ignores what goes wrong then, and would go on to the end of the file."""

    class Interrupted:
        size, asked = 1_000_000, 0

        def read_many(self, ranges):
            self.asked += 1
            if self.asked == 1:
                raise KeyboardInterrupt
            return [bytes(end - start) for start, end in ranges]

    source = Interrupted()
    file = far.File(source)
    with pytest.raises(KeyboardInterrupt):
        file.read_soon([(0, 10), (500_000, 500_010)])
    assert source.asked == 1
    assert file.read_soon([(0, 10), (500_000, 500_010)]) == [bytes(10)] * 2


def test_a_busy_server_behind_a_file_system_without_async(far):
    system = Plain()
    file = far.File(Source(system, "x"))
    system.busy = 1
    assert file.read(0, 5) == bytes(5)


def test_what_is_wrong_for_good_is_not_asked_again(far):
    class Odd(Plain):
        def cat_file(self, *_, **__):
            raise self.error

    class Answer:
        status_code = 404

    for error, text in ((KeyError("x"), "KeyError"), (OSError("not here"), "not here")):
        error.response = Answer()
        system = Odd()
        system.error = error
        begin = time.monotonic()
        with pytest.raises(OSError, match=text):
            far.File(Source(system, "x")).read(0, 5)
        assert time.monotonic() - begin < 0.4


def test_a_file_system_without_async_does_one_thing_at_a_time(far):
    class Alone(Plain):
        others = threading.Lock()

        def cat_file(self, *given, **named):
            assert self.others.acquire(blocking=False)
            try:
                return super().cat_file(*given, **named)
            finally:
                self.others.release()

        def info(self, path, **_):
            assert self.others.acquire(blocking=False)
            time.sleep(self.pause)
            self.others.release()
            return super().info(path)

    system = Alone()
    system.pause = 0.05
    file = far.File(Source(system, "x"), 10)
    assert (file.size, file.read(0, 10)) == (100, bytes(10))


@pytest.mark.parametrize("kind", [PermissionError, FileNotFoundError, MemoryError, ValueError])
def test_an_error_stays_of_its_kind(far, kind):
    class Odd(Plain):
        def cat_file(self, *_, **__):
            raise kind("no")

    file = far.File(Source(Odd(), "x"))
    with pytest.raises((OSError, MemoryError)) as caught:
        file.read(0, 5)
    # What Python has no better word for is an OSError. Nobody may take it for a file that is not there.
    assert type(caught.value) is (OSError if kind is ValueError else kind)


def test_there_is_no_file_in_a_file(far):
    assert far.Folder(io.BytesIO(b"numbers")).read(["a", "", "b"], 100) == [None, b"numbers", None]


def test_a_folder_of_a_file_system_without_async(far, tmp_path):
    memory = fsspec.filesystem("memory")
    memory.pipe(f"/{tmp_path.name}/a", b"text")
    folder = fsspec.filesystem("dir", path=f"/{tmp_path.name}", fs=memory)
    assert folder.cat_file("a") == b"text"
    assert far.Folder(folder.get_mapper("")).read(["a"], 100) == [b"text"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_a_child_with_a_file_system_in_another_one(far, server):
    (server.folder / "a").write_bytes(b"text")
    system = fsspec.filesystem("dir", path=server / "", fs=fsspec.filesystem("http"))
    folder = far.Folder(system.get_mapper(""))
    assert folder.read(["a"], 100) == [b"text"]
    child = os.fork()
    if not child:
        try:
            os._exit(0 if folder.read(["a"], 100) == [b"text"] else 1)
        finally:
            os._exit(2)
    end = time.monotonic() + 10
    while not (done := os.waitpid(child, os.WNOHANG))[0] and time.monotonic() < end:
        time.sleep(0.05)
    if not done[0]:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        pytest.fail("the child waits for ever")
    assert os.waitstatus_to_exitcode(done[1]) == 0


def test_the_last_bytes_can_be_none(far, server):
    assert far.Folder(server / "").last("numbers", 0) == b""


def test_a_pipe_is_no_file_without_bytes(far):
    end, other = os.pipe()
    os.write(other, b"numbers")
    os.close(other)
    with os.fdopen(end, "rb") as file, pytest.raises(OSError, match="is a stream"):
        far.File(file)
