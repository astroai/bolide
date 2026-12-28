"""Files that only Python can read: those on servers, which fsspec gets, and those that somebody has opened."""

import asyncio
import errno
import io
import os
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor

# So often does a server get the same question, if it has no answer that is worth something.
TRIES = 4
# So many answers of S3 can come at the same time. Its library allows 10 if nobody says more.
CONNECTIONS = 64

# Ways to ask for all of a file, but for no more than so many bytes. s3fs looks up the size of a file before it asks for
# all of it, so the first way is a part. A few servers refuse one that ends behind the end of its file, although RFC 9110
# says that they send what there is. They send the last bytes of a file, even if there are fewer. And nobody has a part
# of an empty file, so the last way is to ask for no part.
WHOLE = (lambda most: (0, most), lambda most: (-most, None), lambda most: (None, None))

NOBODY = (FileNotFoundError, IsADirectoryError, NotADirectoryError)

# The file systems of this process, and those of the processes that it was forked from. A child has the connections of
# its parent as well. If such a file system lost its last user there, it would close them, and take them out of the list
# of what the parent waits for, which both share. Then the parent would wait for its server for ever.
OURS, INHERITED = weakref.WeakValueDictionary(), []
# The files whose locks another thread may have had during a fork.
OPENED = weakref.WeakSet()


def begin_as_child():
    OURS.clear()
    for opened in list(OPENED):
        opened.lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    # The file systems get another user before the fork, because fsspec forgets them right after it.
    os.register_at_fork(
        before=lambda: INHERITED.append([system() for system in OURS.valuerefs()]),
        after_in_parent=INHERITED.pop,
        after_in_child=begin_as_child,
    )


def find(source):
    """Who gets the bytes of `source`, or the path of a file on a disk.

    It is an address such as `s3://bucket/numbers`, or anything with a file system of fsspec and a path in it: what
    `get_mapper` or `open` give, a `UPath`, a store of Zarr. It can also be a file that is open for reading, or an object
    with a `size` and a function `read_many`, which gets pairs of numbers and returns the bytes between each two.
    """
    if hasattr(source, "read_many"):
        return Given(source)
    if not isinstance(source, str) and not has_system(source):
        if isinstance(source, io.TextIOBase):
            raise TypeError("this file gives text. Open it with the mode 'rb'")
        if hasattr(source, "read") and hasattr(source, "seek"):
            return Opened(source)
        text = "it takes a path, an address such as s3://bucket/numbers, or a file that is open for reading"
        raise TypeError(f"{text}, and not {type(source).__name__}")
    store = Store(source)
    # There is a shorter way to a file on a disk.
    is_near = "file" in (
        store.system.protocol if isinstance(store.system.protocol, tuple) else (store.system.protocol,)
    )
    return store.path if is_near else store


def has_system(source):
    path = getattr(source, "path", None) or getattr(source, "root", None)
    return hasattr(getattr(source, "fs", None), "cat_ranges") and isinstance(path, str)


class Store:
    """All files of a folder, or one file."""

    def __init__(self, source):
        if isinstance(source, str):
            try:
                from fsspec.core import url_to_fs
            except ImportError:
                raise ImportError(f"to read {source}, install fsspec and what it needs for this address") from None
            self.system, path = url_to_fs(source, **options(source))
            self.name = source.rstrip("/")
        else:
            self.system = source.fs
            path = getattr(source, "path", None) or source.root
            self.name = self.system.unstrip_protocol(path).rstrip("/")
        self.path = path.rstrip("/")
        self.process = None
        # The first of the ways that this server may understand.
        self.way = 0
        OURS[id(self.system)] = self.system

    def begin(self):
        """Get ready in this process. A child process can use nothing that has threads of its parent."""
        if self.process == os.getpid():
            return
        old = self.system
        # One that belongs to a program with an event loop would wait for us, and we for it.
        is_foreign = getattr(old, "asynchronous", False)
        if self.process is not None or is_foreign or getattr(old, "_pid", os.getpid()) != os.getpid():
            changes = {"asynchronous": False} if is_foreign else {}
            self.system = type(old)(*old.storage_args, **{**old.storage_options, **changes})
            OURS[id(self.system)] = self.system
        # Nobody knows which of the others can do several things at the same time.
        self.worker = None if self.system.async_impl else ThreadPoolExecutor(1)
        self.process = os.getpid()

    def join(self, path):
        return f"{self.path}/{path}" if path else self.path

    def ask(self, wanted):
        """Ask for parts of files, from the first byte up to the last one. Without a first one, it is all of a file, but
        no more than so many bytes. Each answer is bytes, or None without a file."""
        self.begin()
        wanted = [(self.join(path), start, end) for path, start, end in wanted]
        if self.worker is None:
            loop = self.system.loop
            return [asyncio.run_coroutine_threadsafe(self.get(self.system, *part), loop) for part in wanted]
        futures = [Future() for _ in wanted]
        self.worker.submit(self.get_all, wanted, futures)
        return futures

    async def get(self, system, path, start, end):
        if start is not None:
            return await get(system, path, start, end)
        for way in range(self.way, len(WHOLE)):
            try:
                found = await get(system, path, *WHOLE[way](end))
            except Exception as error:
                if way + 1 == len(WHOLE) or not is_refused(error):
                    raise
            else:
                # What a server says about an empty file is no reason to ask for the others in another way.
                if found:
                    self.way = max(self.way, way)
                return found

    def get_all(self, wanted, futures):
        paths, starts, ends = (list(some) for some in zip(*wanted))
        starts = [start or 0 for start in starts]
        try:
            answers = self.system.cat_ranges(paths, starts, ends, on_error="return")
        except Exception as error:
            answers = [error] * len(futures)
        for future, answer in zip(futures, answers):
            if isinstance(answer, NOBODY):
                future.set_result(None)
            elif isinstance(answer, Exception):
                future.set_exception(answer)
            else:
                future.set_result(answer)

    def size(self):
        self.begin()
        return self.system.size(self.path)

    def folders(self, path):
        """The names of the folders in a folder."""
        self.begin()
        try:
            found = self.system.ls(self.join(path), detail=True)
        except NOBODY:
            found = []
        # Who asks this has seen a file in it.
        if not found:
            raise OSError("the server does not list its files. What has a known name can be opened")
        return [entry["name"].rstrip("/").rsplit("/", 1)[-1] for entry in found if entry["type"] == "directory"]


async def get(system, path, start, end):
    for left in reversed(range(TRIES)):
        try:
            return await system._cat_file(path, start=start, end=end)
        except NOBODY:
            return None
        except Exception as error:
            if left == 0 or not is_passing(error):
                raise
        await asyncio.sleep(0.25 * 2 ** (TRIES - left))


def is_passing(error):
    """Whether the same question may have an answer a little later."""
    if is_refused(error) or isinstance(error, (PermissionError, ValueError, TypeError, NotImplementedError)):
        return False
    status = getattr(error, "status", None)
    return status is None or status >= 500 or status in (408, 429)


def is_refused(error):
    """Whether the server says that the file does not have this part. s3fs makes an error of the system of that."""
    return getattr(error, "status", None) == 416 or getattr(error, "errno", None) == errno.EINVAL


def options(address):
    """What makes it quicker to read from this address, unless somebody has set it up."""
    from fsspec.config import conf

    protocol = address.split("://", 1)[0]
    if protocol in ("s3", "s3a") and "config_kwargs" not in {**conf.get("s3", {}), **conf.get("s3a", {})}:
        return {"config_kwargs": {"max_pool_connections": CONNECTIONS}}
    return {}


class Single:
    """One file whose bytes come at once, from some function of Python."""

    def ask(self, wanted):
        ranges = []
        for path, start, end in wanted:
            if path:
                raise ValueError(f"this is a file, and there is no {path} in it")
            start, end = (
                (0, end) if start is None else (max(start + self.size(), 0), None) if start < 0 else (start, end)
            )
            ranges.append((start, self.size() if end is None else min(end, self.size())))
        futures = [Future() for _ in wanted]
        try:
            answers = [part if isinstance(part, bytes) else bytes(memoryview(part)) for part in self.read_many(ranges)]
            if len(answers) != len(ranges):
                raise OSError(
                    f"{len(answers)} parts have come instead of {len(ranges)}, which are fewer bytes than there are"
                )
        except Exception as error:
            for future in futures:
                future.set_exception(error)
        else:
            for future, answer in zip(futures, answers):
                future.set_result(answer)
        return futures

    def folders(self, path):
        raise NotADirectoryError("this is a file, and not a folder")


class Opened(Single):
    """A file that is open in Python, of which one thread reads at a time."""

    def __init__(self, file):
        self.file, self.lock = file, threading.Lock()
        self.name = str(getattr(file, "name", None) or f"<{type(file).__name__}>")
        # The system can read at any place of these, so nobody has to wait, and a child process does not move the place
        # of its parent. Others can also have a number, such as gzip.GzipFile, but that is of the file behind them.
        self.number = file.fileno() if type(file) is io.FileIO or is_buffered(file) else None
        self.bytes = self.length()
        OPENED.add(self)

    def length(self):
        if self.number is not None:
            return os.fstat(self.number).st_size
        with self.lock:
            return self.file.seek(0, io.SEEK_END)

    def size(self):
        return self.bytes

    def read_many(self, ranges):
        if self.number is not None and hasattr(os, "pread"):
            return [self.read_all(lambda n, at: os.pread(self.number, n, at), *part) for part in ranges]
        with self.lock:
            return [self.read_all(self.read_there, *part) for part in ranges]

    def read_there(self, n, at):
        self.file.seek(at)
        return self.file.read(n)

    def read_all(self, read, start, end):
        part = read(end - start, start) if start < end else b""
        # A file without a buffer may give less than it was asked for.
        while len(part) < end - start and (more := read(end - start - len(part), start + len(part))):
            part += more
        return part


def is_buffered(file):
    return type(file) is io.BufferedReader and type(file.raw) is io.FileIO


class Given(Single):
    """An object of somebody who gets the bytes in a way of their own."""

    def __init__(self, source):
        self.source, self.name = source, str(getattr(source, "name", None) or f"<{type(source).__name__}>")

    def size(self):
        return self.source.size

    def read_many(self, ranges):
        return self.source.read_many(ranges)
