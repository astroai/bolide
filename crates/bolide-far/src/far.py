"""Files that only Python can reach: those on servers, which fsspec gets, and those that somebody has opened."""

import asyncio
import errno
import io
import os
import pickle
import stat
import sys
import tempfile
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for

# So often does a server get the same question, if it has no answer that is worth something.
TRIES = 4
# A server can say for how many seconds nobody should ask it. Whoever waits for a file waits for no more than so many.
PATIENCE = 90
# So many answers of S3 can come at the same time. Its library allows 10 if nobody says more.
CONNECTIONS = 64

# Ways to ask for all of a file, but for no more than so many bytes. s3fs looks up the size of a file before it asks for
# all of it, so the first way is a part. A few servers refuse one that ends behind the end of its file, although RFC
# 9110 says that they send what there is. They send the last bytes of a file, even if there are fewer. And nobody has a
# part of an empty file, so the last way is to ask for no part.
WHOLE = (lambda most: (0, most), lambda most: (-most, None), lambda most: (None, None))

# What is wrong with a question or with a program stays wrong.
LASTING = (PermissionError, ValueError, TypeError, LookupError, AttributeError, NotImplementedError)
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
    if packing := getattr(source, "compression", None):
        raise TypeError(
            f"this file is packed with {packing}. Give the open file, which unpacks it: with source as file"
        )
    store = Store(source)
    # There is a shorter way to a file on a disk.
    return store.path if "file" in protocols(store.system) else store


def has_system(source):
    path = getattr(source, "path", None) or getattr(source, "root", None)
    return hasattr(getattr(source, "fs", None), "cat_ranges") and isinstance(path, str)


def protocols(system):
    return system.protocol if isinstance(system.protocol, tuple) else (system.protocol,)


def is_async(system):
    """Whether one thread can ask it many things at the same time. A folder of another file system always says so."""
    return system.async_impl and ("dir" not in protocols(system) or is_async(system.fs))


class Packer(pickle.Pickler):
    """Takes file systems to where nothing runs yet, with those inside of them. None of them belongs to a program with
    an event loop there, because that would wait for us, and we for it."""

    def reducer_override(self, value):
        if isinstance(value, type) or not (hasattr(value, "storage_options") and hasattr(value, "storage_args")):
            return NotImplemented
        from fsspec.spec import make_instance

        changes = {"asynchronous": False} if getattr(value, "asynchronous", False) else {}
        return make_instance, (type(value), value.storage_args, {**value.storage_options, **changes})


def anew(system):
    """The same file system, but nothing of what it has open."""
    packed = io.BytesIO()
    make, parts = Packer(packed).reducer_override(system)
    try:
        Packer(packed).dump(parts)
    except Exception:
        # Somebody has given it something that only this process knows, such as a function.
        return make(*parts)
    return make(*pickle.loads(packed.getvalue()))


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
        # The address of a file can end with a slash as well.
        self.path = path
        self.process = None
        # The first of the ways that this server may understand.
        self.way = 0
        OURS[id(self.system)] = self.system

    def begin(self):
        """Get ready in this process. A child process can use nothing that has threads of its parent."""
        if self.process == os.getpid():
            return
        old = self.system
        is_foreign = getattr(old, "asynchronous", False)
        if self.process is not None or is_foreign or getattr(old, "_pid", os.getpid()) != os.getpid():
            self.system = anew(old)
            OURS[id(self.system)] = self.system
        # Nobody knows which of the others can do several things at the same time.
        self.worker = None if is_async(self.system) else ThreadPoolExecutor(1)
        self.process = os.getpid()

    def alone(self, call, *given, **named):
        """Call this while a file system does nothing else, if nobody knows that it can."""
        if self.worker is None:
            return call(*given, **named)
        return result_of(self.worker.submit(call, *given, **named))

    def join(self, path):
        # At the root of some file systems, nothing stands in front of a name.
        return f"{self.path.rstrip('/')}/{path}" if self.path and path else self.path or path

    def ask(self, wanted):
        """Ask for parts of files, from the first byte up to the last one. Without a first one, it is all of a file, but
        no more than so many bytes. Each answer is bytes, or None without a file. With the tag of an edition, it can be
        True: the server has no other one."""
        self.begin()
        wanted = [(self.join(path), *part) for path, *part in wanted]
        if self.worker is None:
            loop = self.system.loop
            return [asyncio.run_coroutine_threadsafe(self.get(self.system, *part), loop) for part in wanted]
        futures = [Future() for _ in wanted]
        self.worker.submit(self.get_all, wanted, futures)
        return futures

    async def get(self, system, path, start, end, tag):
        if start is not None:
            return await get(system, path, start, end, tag)
        for way in range(self.way, len(WHOLE)):
            try:
                found = await get(system, path, *WHOLE[way](end), tag)
            except Exception as error:
                if way + 1 == len(WHOLE) or not is_refused(error):
                    raise
            else:
                # What a server says about an empty file is no reason to ask for the others in another way.
                if found and (found[0] if isinstance(found, tuple) else found):
                    self.way = max(self.way, way)
                return found

    def get_all(self, wanted, futures):
        for left in reversed(range(TRIES)):
            # Whoever lets go of an answer cancels it, and then nobody may set it any more.
            needed = [each for each in zip(wanted, futures) if each[1].running() or is_needed(each[1])]
            if not needed:
                return
            wanted, futures = zip(*needed)
            again, pause = [], 0
            for part, future, answer in zip(wanted, futures, self.get_these(wanted)):
                if self.is_nobody(answer, part[0]):
                    future.set_result(None)
                elif not isinstance(answer, Exception):
                    future.set_result(answer)
                elif (this := pause_after(answer, left)) is not None:
                    again.append((part, future))
                    pause = max(pause, this)
                else:
                    future.set_exception(answer)
            if not again:
                return
            wanted, futures = zip(*again)
            time.sleep(pause)

    def is_nobody(self, answer, path):
        """Whether there is no file. Windows says of a folder that nobody may read it."""
        is_forbidden = os.name == "nt" and isinstance(answer, PermissionError)
        return isinstance(answer, NOBODY) or is_forbidden and self.system.isdir(path)

    def get_these(self, wanted):
        """An answer or an error for each, whatever happens, because somebody waits for all of them."""
        paths, starts, ends, _ = (list(some) for some in zip(*wanted))
        starts = [start or 0 for start in starts]
        try:
            answers = self.system.cat_ranges(paths, starts, ends, on_error="return")
            if len(answers) != len(wanted):
                raise ValueError(f"{len(answers)} parts have come instead of {len(wanted)}")
        except Exception as error:
            answers = [error] * len(wanted)
        except BaseException as error:  # such as a panic in Rust, or something that asyncio has cancelled
            answers = [OSError(f"{type(error).__name__}: {error}")] * len(wanted)
        return answers

    def put(self, files):
        """Write whole files. The server has one when there is an answer for it."""
        return self.each(put, put_here, files)

    def delete(self, paths):
        """Delete files, of which some may be gone already."""
        for future in self.each(delete, delete_here, zip(paths)):
            result_of(future)

    def sizes(self, paths):
        """How many bytes each file has, or None if it is not there."""
        found = [result_of(future) for future in self.each(about, about_here, zip(paths))]
        return [about and about[0] for about in found]

    def each(self, work, work_here, files):
        """Do something with all of these files at the same time, or one after the other if the file system can only do
        that. The answers are futures."""
        self.begin()
        files = [(self.join(path), *given) for path, *given in files]
        if self.worker is None:
            loop = self.system.loop
            return [asyncio.run_coroutine_threadsafe(tried(work, self.system, *file), loop) for file in files]
        return [self.worker.submit(tried_here, work_here, self.system, *file) for file in files]

    def size(self):
        """How many bytes there are, and which edition of the file that is."""
        # What s3fs has seen in a list of files can be old.
        found = result_of(self.each(about, about_here, [("", {"refresh": True})])[0])
        if found is None:
            raise FileNotFoundError(f"there is no file {self.name}")
        return found

    def cache(self):
        """The folder on a disk where these files stay, how many bytes there may be, and an address that no other files
        have. Or None, if nobody wants that, or if the server does not say which edition of a file it has."""
        folder = os.environ.get("BOLIDE_CACHE")
        if not folder:
            return None
        system, path = inside(self.system, self.path)
        if is_known(system, "s3fs.core", "S3FileSystem"):
            # Several servers can have the same address.
            path = f"{system.client_kwargs.get('endpoint_url') or system.endpoint_url or 's3'}: {path}"
        elif not is_known(system, "fsspec.implementations.http", "HTTPFileSystem"):
            return None
        folder = os.path.abspath(os.path.expanduser(folder))
        return folder, int(float(os.environ.get("BOLIDE_CACHE_GB") or 50) * 1e9), path.rstrip("/")

    def folders(self, path):
        """The names of the folders in a folder."""
        self.begin()
        try:
            found = self.alone(self.system.ls, self.join(path), detail=True)
        except NOBODY:
            found = []
        # Who asks this has seen a file in it.
        if not found:
            raise OSError("the server does not list its files. What has a known name can be opened")
        return [entry["name"].rstrip("/").rsplit("/", 1)[-1] for entry in found if entry["type"] == "directory"]


def is_needed(future):
    """Whether somebody still waits for this. From here on, nobody can cancel it."""
    return future.set_running_or_notify_cancel()


async def get(system, path, start, end, tag):
    try:
        return await tried(part_of, system, path, start, end, tag)
    except NOBODY:
        return None


async def part_of(system, path, start, end, tag):
    """Bytes of a file. For S3 and for web servers, also which edition of it they are from. If that is the one with this
    tag, it is just True."""
    system, path = inside(system, path)
    if start is not None and start == end:
        return b""
    if is_known(system, "s3fs.core", "S3FileSystem"):
        return await part_of_object(system, path, start, end, tag)
    if is_known(system, "fsspec.implementations.http", "HTTPFileSystem"):
        headers = await limits_of(system, path, start, end)
        if tag:
            headers["If-None-Match"] = tag
        async with await ask_page(system, "GET", path, headers) as answer:
            if tag and answer.status == 304:
                return True
            data = await answer.read()
            system._raise_not_found_for_status(answer, path)
            return data, edition_of_page(answer)
    return await system._cat_file(path, start=start, end=end)


def inside(system, path):
    """The file system in which this file is, and its path there, if this one only stands for a folder of it."""
    while "dir" in protocols(system):
        system, path = system.fs, system._join(path)
    return system, path


def is_known(system, module, name):
    """Whether this reads files in the way of this class of fsspec. A class that somebody has made of it may do that in
    another way."""
    its = getattr(sys.modules.get(module), name, None)
    return its is not None and getattr(type(system), "_cat_file", None) is its._cat_file


async def limits_of(system, path, start, end):
    return {} if start is None and end is None else {"Range": await system._process_limits(path, start, end)}


async def part_of_object(system, path, start, end, tag):
    bucket, key, version = system.split_path(path)
    wanted = {"Bucket": bucket, "Key": key, **await limits_of(system, path, start, end)}
    if version:
        wanted["VersionId"] = version
    if tag:
        wanted["IfNoneMatch"] = tag
    try:
        answer = await system._call_s3("get_object", **wanted)
    except OSError as error:
        about = getattr(error.__cause__, "response", None) or {}
        if tag and about.get("ResponseMetadata", {}).get("HTTPStatusCode") == 304:
            return True
        raise
    async with answer["Body"] as body:
        data = await body.read()
    return data, (whole_size(answer.get("ContentRange")), answer.get("ETag"), None)


async def ask_page(system, command, url, headers=None):
    """Ask a web server for a file as it is there. Many say of a file such as `a.gz` that its content is packed, and
    aiohttp would unpack it, or a part of it. Others would pack a file on its way, and then a part is one of that."""
    options = dict(system.kwargs)
    headers = {"Accept-Encoding": "identity", **options.pop("headers", {}), **(headers or {})}
    options = {"auto_decompress": False, "allow_redirects": True, **options}
    session = await system.set_session()
    return await session.request(command, system.encode_url(url), headers=headers, **options)


def edition_of_page(answer):
    """The size of the file, its tag, and the time of its last change, or None for what the server does not say."""
    head = answer.headers
    # A weak tag stands for the same bytes, too, if nobody packs them on the way.
    tag = head.get("ETag", "").removeprefix("W/")
    return whole_size(head.get("Content-Range")), tag or None, head.get("Last-Modified")


def whole_size(content_range):
    """The size of the file from `bytes 0-99/1234`."""
    size = (content_range or "").rpartition("/")[2]
    return int(size) if size.isdecimal() else None


async def tried(work, *given):
    """What this gives, or its last error. A server that is busy gets the same question again."""
    for left in reversed(range(TRIES)):
        try:
            return await work(*given)
        except Exception as error:
            pause = pause_after(error, left)
            if pause is None:
                raise
        await asyncio.sleep(pause)


def tried_here(work, *given):
    """The same in a thread that has nothing else to do."""
    for left in reversed(range(TRIES)):
        try:
            return work(*given)
        except Exception as error:
            pause = pause_after(error, left)
            if pause is None:
                raise
        time.sleep(pause)


async def put(system, path, data):
    await system._pipe_file(path, data)
    return b""


def put_here(system, path, data):
    try:
        system.pipe_file(path, data)
    except FileNotFoundError:
        # A folder is only a part of a name on a server with objects. Here somebody has to make it.
        system.makedirs(path.rstrip("/").rpartition("/")[0], exist_ok=True)
        system.pipe_file(path, data)
    return b""


async def delete(system, path):
    try:
        await system._rm_file(path)
    except NOBODY:
        pass


def delete_here(system, path):
    try:
        system.rm_file(path)
    except NOBODY:
        pass


async def about(system, path, options=None):
    """The size of a file and its edition, or None without a file."""
    system, path = inside(system, path)
    if is_known(system, "fsspec.implementations.http", "HTTPFileSystem"):
        return await about_page(system, path)
    options = options if options and is_known(system, "s3fs.core", "S3FileSystem") else {}
    try:
        return about_in(await system._info(path, **options))
    except FileNotFoundError as error:
        # The file system for HTTP says this about whatever goes wrong with a server.
        why = error.__cause__
        is_other = type(why).__module__.startswith("aiohttp") or isinstance(why, OSError)
        if is_other and not isinstance(why, NOBODY) and getattr(why, "status", None) not in (404, 410):
            raise why from None
        return None


async def about_page(system, url):
    """Not every web server knows how to say something about a file without its bytes. So the second question is about
    the first byte, and whoever sends all of them then is not listened to."""
    for command, headers in (("HEAD", {}), ("GET", {"Range": "bytes=0-0"})):
        async with await ask_page(system, command, url, headers) as answer:
            if answer.status in (404, 410):
                return None
            if command == "HEAD" and answer.status >= 400:
                continue
            size, tag, time = edition_of_page(answer)
            if answer.status == 416:
                # Only an empty file has no first byte.
                return size or 0, (size or 0, tag, time)
            answer.raise_for_status()
            if size is None and answer.status != 206:
                size = answer.content_length
            if size is not None:
                return size, (size, tag, time)
    raise ValueError("the server does not say how long this file is")


def about_here(system, path, options=None):
    try:
        return about_in(system.info(path))
    except NOBODY:
        return None


def about_in(info):
    if info.get("type") == "directory":
        return None
    size = info.get("size")
    if size is None:
        raise ValueError("the server does not say how long this file is")
    return size, (size, info.get("ETag") or None, None)


def pause_after(error, left):
    """How long to wait before the next one of so many tries that are left, or None if there should be none."""
    if not left or isinstance(error, NOBODY) or not is_passing(error):
        return None
    head = getattr(error, "headers", None) or getattr(getattr(error, "response", None), "headers", None)
    said = head.get("Retry-After", "") if hasattr(head, "get") else ""
    seconds = int(said) if said.isdecimal() else 0
    return None if seconds > PATIENCE else max(seconds, 0.25 * 2 ** (TRIES - left))


def is_passing(error):
    """Whether the same question may have an answer a little later."""
    if is_refused(error) or isinstance(error, LASTING):
        return False
    status = getattr(error, "status", None) or getattr(getattr(error, "response", None), "status_code", None)
    return status is None or status >= 500 or status in (408, 429)


def result_of(future):
    """What a future has to say, once it is there. Windows tells nobody of Ctrl-C while they wait, so it is a short wait
    each time there."""
    while os.name == "nt" and not future.done():
        wait_for([future], 0.1)
    return future.result()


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
        futures, needed, ranges = [Future() for _ in wanted], [], []
        for future, (path, start, end, _) in zip(futures, wanted):
            if path:
                # This is no folder, so there are no files in it.
                future.set_result(None)
                continue
            start, end = (
                (0, end) if start is None else (max(start + self.size(), 0), None) if start < 0 else (start, end)
            )
            ranges.append((start, self.size() if end is None else min(end, self.size())))
            needed.append(future)
        try:
            answers = [part if isinstance(part, bytes) else bytes(memoryview(part)) for part in self.read_many(ranges)]
            if len(answers) != len(ranges):
                raise OSError(
                    f"{len(answers)} parts have come instead of {len(ranges)}, which are fewer bytes than there are"
                )
        except Exception as error:
            for future in needed:
                future.set_exception(error)
        else:
            for future, answer in zip(needed, answers):
                future.set_result(answer)
        return futures

    def folders(self, path):
        raise NotADirectoryError("this is a file, and not a folder")

    def put(self, files):
        raise NotImplementedError("this is a file that is open for reading, and nobody can write to it here")

    delete = put

    def cache(self):
        return None

    def sizes(self, paths):
        return [None if path else self.size() for path in paths]


class Opened(Single):
    """A file that is open in Python, of which one thread reads at a time."""

    def __init__(self, file):
        self.name = str(getattr(file, "name", None) or f"<{type(file).__name__}>")
        if isinstance(file, tempfile._TemporaryFileWrapper):
            file = file.file
        kind = os.fstat(file.fileno()).st_mode if has_all(file) else 0
        # Windows says that it can go to any place of a pipe.
        if hasattr(file, "seekable") and not file.seekable() or stat.S_ISFIFO(kind):
            raise io.UnsupportedOperation(f"{self.name} is a stream. Read all of it, and give the bytes")
        self.file, self.lock, self.process = file, threading.Lock(), os.getpid()
        self.number, self.bytes = None, 0
        # The system can read at any place of these, so nobody has to wait, and a child process does not move the place
        # of its parent. Others can also have a number, such as gzip.GzipFile, but that is of the file behind them.
        if stat.S_ISREG(kind) and hasattr(os, "pread"):
            # Once somebody closes the file, the next one that they open would get its number.
            self.number = os.dup(file.fileno())
            weakref.finalize(self, os.close, self.number).atexit = False
            self.bytes = os.fstat(self.number).st_size
        else:
            if stat.S_ISREG(kind) and (own := once_more(file)):
                self.file = own
                weakref.finalize(self, own.close).atexit = False
            self.bytes = self.file.seek(0, io.SEEK_END)
        OPENED.add(self)

    def size(self):
        return self.bytes

    def read_many(self, ranges):
        if self.number is not None:
            return [self.read_all(lambda n, at: os.pread(self.number, n, at), *part) for part in ranges]
        # Such a file goes to a place and reads there, and the system has one place for both processes.
        if self.process != os.getpid() and not isinstance(self.file, io.BytesIO):
            raise OSError(
                "another process has opened this file, and both would read at each other's places. Open it here"
            )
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


def has_all(file):
    """Whether all bytes of this file are those of a file of the system."""
    if type(file) is io.BufferedRandom:
        file.flush()
    is_buffered = type(file) in (io.BufferedReader, io.BufferedRandom)
    return type(file.raw if is_buffered else file) is io.FileIO


def once_more(file):
    """The same file with a place of its own, or None if the system does not allow it. This is for Windows, which moves
    the place of a file wherever somebody reads, and gives a second number the place of the first one."""
    import ctypes
    import msvcrt

    reopen = ctypes.WinDLL("kernel32").ReOpenFile
    reopen.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    reopen.restype = ctypes.c_void_p
    # To read from it, while others may read it, write to it and delete it.
    handle = reopen(msvcrt.get_osfhandle(file.fileno()), 0x80000000, 7, 0)
    if handle == ctypes.c_void_p(-1).value:
        return None
    return open(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT), "rb", buffering=0)


class Given(Single):
    """An object of somebody who gets the bytes in a way of their own."""

    def __init__(self, source):
        self.source, self.name = source, str(getattr(source, "name", None) or f"<{type(source).__name__}>")

    def size(self):
        return self.source.size

    def read_many(self, ranges):
        return self.source.read_many(ranges)
