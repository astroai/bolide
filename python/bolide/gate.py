"""The gate: a fixed program that decides whether an engine is correct, and faster than the best one so far.

The author of an engine is assumed to want to pass, by mistake or by design, without doing the work. So the gate trusts
nothing that happens in the process of an engine. It draws the problems after the engine is built, shows each one only
when the clock runs, stops the engine when it has answered, and then looks at the answer, the clock and the memory from
outside. docs/gate.md describes the steps.

A problem is a pair (label, batch), as bolide.probes makes them, and a question is a list of problems.
"""

import contextlib
import fcntl
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field, replace
from itertools import islice, product
from pathlib import Path

import fitsio
import numpy as np
from astropy.io import fits

from bolide import corpus, ledger, machine, sandbox
from bolide.batches import PADDING, BoxBatch, CellBatch, CutoutBatch, ScaleBatch, boxes_of_cutout, same_bits
from bolide.sandbox import MB, PAGE, Ended, Program, Shared

HERE = Path(__file__).resolve().parent
CONTRACT = int(re.search(r"#define RL_CONTRACT (\d+)", (sandbox.INCLUDE / "bolide.h").read_text())[1])
TIMING_LOCK = "/tmp/bolide-timing.lock"  # AGENTS.md names it

ENGINES = sandbox.INCLUDE.parent / "engines"
REFERENCES = {name: ENGINES / name / "reference" for name in ("rice_cells", "hcompress_boxes")}  # for damaged streams
PROBES = {"rice_cells": 3000, "to_float32": 3000, "hcompress_boxes": 1500, "image_cutouts": 500}  # with answers
DAMAGED = {"rice_cells": 1000, "to_float32": 0, "hcompress_boxes": 1000, "image_cutouts": 200}  # problems without
CHECKED = 300  # of both for the build with a memory checker
AT_ONCE = 500  # problems for one process
CROWD = 50  # problems for several threads at the same time
PATIENCE = 20  # seconds for one question
SHRINKING = 30  # seconds to look for the smallest problem that an engine gets wrong
TOGETHER = {"rice_cells": 60, "to_float32": 60, "hcompress_boxes": 60, "image_cutouts": 600}  # seconds for one process
BUILDING = 300  # seconds for a build, or for the preparation of a file
PREPARING = 900  # seconds for the preparation of all files together
PROBING = 600  # seconds for all problems with which a kernel is not timed
SOURCE = MB  # bytes in all sources of an engine

SESSIONS = {"rice_cells": 15, "to_float32": 15, "hcompress_boxes": 15, "image_cutouts": 6}  # processes of each engine
FEW = 3  # sessions where no range is needed
GAIN = 1.05  # how many times as fast an engine has to be to replace another
RISK = 0.05  # that the range of the gain is wrong. All engines that race against the same one share it
LOST = 2  # an engine that needs this many times the time of the best one has lost after one session
HIDDEN = 2  # an engine that is this much faster on a public file than on a copy of it knows the file
RESTLESS = 0.02  # part of the time of an engine that another one can take without a rejection
REPEAT = 0.5  # an engine that needs less than this part of the time for the same question has kept the answer
PIXELS = {"rice_cells": 4 << 20, "to_float32": 8 << 20, "hcompress_boxes": 2 << 20}  # of each kind in a contest
CELL_SIZES = (64, 64, 128, 256)  # pixels of a cell in a contest, one for each image. 64 is what bolide uses itself
MIXED = 8  # neighbours that change places in a copy of an image
CUTOUTS, FEW_CUTOUTS = 1000, 10  # of each image in a contest between readers. The time of `open` is part of both
SIZE = 64  # pixels on each side of these cutouts
REQUEST = 250  # cutouts at once
MANY = 3000  # tiny cutouts at once, for a reader that has room for so many positions and no more
IMAGES = 3  # that a program has open at the same time
GROWTH = 64 * MB  # memory that a reader can use on top of the size of the file
THREADS = 32  # that a reader can have, although only one works. All engines together have 1,024


class Rejected(Exception):
    """The engine is wrong or breaks a rule. The message says how, in words that its author can act on."""

    def __init__(self, reason, problem=None):
        super().__init__(f'{reason}, in "{problem[0]}"' if problem else reason)
        self.reason, self.problem = reason, problem
        self.engine = self.how = None  # who it was, and how the problem was put
        self.old = None  # the name of the problem in the ledger, when it comes from there


class NotJudged(Exception):
    """There is no verdict, for a reason that lies in the machine or in the gate."""


# ---- engines ---------------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Engine:
    """An engine: a private copy of its sources, and what was made from them."""

    about: dict  # engine.toml
    source: str  # the hash of all sources
    folder: Path  # the copy of the sources
    work: Path  # where everything else goes
    kept: tuple = ()  # packages as they were when the engine was judged: (name, place)
    sidecars: dict = field(default_factory=dict)  # what `prepare` wrote for each image
    prepared: float = 0.0  # the seconds that it took for all of them

    @property
    def operation(self):
        return self.about["operation"]

    @property
    def packages(self):
        """What a reader works with that is not among its sources: {package: version}."""
        return {name: _version(name, self.kept) for name in self.about.get("packages", ())}


WORD, PLAIN = r"[A-Za-z_]\w{0,99}", r"[^\0]{1,4000}"  # what the fields of engine.toml can hold
FIELDS = {"operation": WORD, "name": r"[a-z0-9][a-z0-9._-]{0,60}", "about": PLAIN, "language": r"[\w .+#-]{1,60}"}
KERNEL_FIELDS = {"symbol": WORD, "build": PLAIN, "checked": PLAIN}
READER_FIELDS = {"module": r"\w[\w.-]{0,99}"}


def read_sources(place, work):
    """Copy the sources of an engine, so that nobody can change them any more. Returns the copy and its hash.

    `place` is the folder of the engine, or one of several .toml files in it, which becomes the engine.toml of the copy.
    """
    folder, about = (place, place / "engine.toml") if place.is_dir() else (place.parent, place)
    copy, digest, total = work / "source", hashlib.sha256(), 0
    copy.mkdir(parents=True)
    files = {path.relative_to(folder): path for path in folder.rglob("*")}
    files = {name: path for name, path in files.items() if name.suffix != ".toml" or len(name.parts) > 1}
    if about.exists():
        files[Path("engine.toml")] = about
    for name, path in sorted(files.items()):
        if any(part.startswith((".", "__pycache__")) or part.endswith((".so", ".o")) for part in name.parts):
            continue  # what git ignores
        if not re.fullmatch(r"[\w .+/-]+", str(name), re.ASCII):
            raise Rejected(f"{str(name)!r} is an unusual name for a file")
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise Rejected(f"{name} is neither a file nor a folder")
        total += 1000 if path.is_dir() else 1000 + path.stat().st_size
        if total > SOURCE:
            raise Rejected(f"its sources take more than {SOURCE:,} bytes, where each file counts 1,000 more")
        if path.is_dir():
            (copy / name).mkdir()
            continue
        content = path.read_bytes()
        try:
            content.decode()
        except UnicodeDecodeError:
            raise Rejected(f"{name} is not text, and an engine consists of sources only") from None
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
        (copy / name).write_bytes(content)
    return copy, digest.hexdigest()


def read_engine(folder, work):
    """Copy an engine, and check its engine.toml."""
    copy, source = read_sources(Path(folder), work)
    try:
        about = tomllib.loads((copy / "engine.toml").read_text())
    except FileNotFoundError:
        raise Rejected("it has no engine.toml") from None
    except tomllib.TOMLDecodeError as error:
        raise Rejected(f"engine.toml cannot be read: {error}") from None
    is_reader = about.get("operation") == "image_cutouts"
    fields = {**FIELDS, **(READER_FIELDS if is_reader else KERNEL_FIELDS)}
    for name, pattern in fields.items():
        if not isinstance(about.get(name), str) or not re.fullmatch(pattern, about[name], re.ASCII):
            raise Rejected(f"the field `{name}` in engine.toml is missing, or is not a string like {pattern}")
    for name in ("needs", "packages") if is_reader else ("needs",):
        words = about.get(name)
        if not isinstance(words, list) or not all(re.fullmatch(WORD, str(word), re.ASCII) for word in words):
            raise Rejected(f"engine.toml needs a list `{name}`, which can be empty")
    if about["operation"] not in OPERATIONS:
        raise Rejected(f"engine.toml names the operation `{about['operation']}`, which the contract does not know")
    if is_reader and about["module"] not in os.listdir(copy):
        raise Rejected(f"there is no {about['module']}, which engine.toml names as the module")
    lacks = [str(flag) for flag in about["needs"] if flag not in machine.processor()["flags"]]
    if lacks:
        raise NotJudged(f"{about['name']} needs {', '.join(lacks)}, which this processor does not have")
    return Engine(about, source, copy, work)


def build(engine, command="build"):
    """Build the library of a kernel in the sandbox. Returns its hash."""
    line = engine.about[command].replace("{include}", "/include").replace("{out}", sandbox.OUTPUT)
    shown, library = {"/engine": engine.folder, "/include": sandbox.INCLUDE}, engine.work / f"{command}.so"
    try:
        code, printed, _ = sandbox.run(["/bin/sh", "-ec", line], shown, library, seconds=BUILDING, folder="/engine")
    except Ended as end:
        raise Rejected(f"the command `{command}` {end}") from None
    if code == 128 + signal.SIGSYS:
        raise Rejected(f"the command `{command}` tried to open a network connection")
    _check_start(printed)
    if code or not library.stat().st_size:
        raise Rejected(f"the command `{command}` failed with exit code {code}: {printed or 'it left no library'}")
    if command == "checked" and b"__asan_init" not in library.read_bytes():
        raise Rejected("the command `checked` builds no memory checker into the library, as -fsanitize=address does")
    library.chmod(0o644)
    return hashlib.sha256(library.read_bytes()).hexdigest()


def _check_start(printed):
    """harness.c says its name when it cannot start a program. That is not the fault of the program, but for example of
    another gate, whose engine has all the threads that sandboxes can have together.
    """
    if printed.startswith("harness: "):
        raise NotJudged(f"the sandbox cannot start a program now: {printed}")


# ---- kernels ---------------------------------------------------------------------------------------------------------

# Addresses in the process of a kernel and of its clerk, and what lies there, as in harness.c
QUESTIONS, ANSWERS, SECRETS = 0x300000000000, 0x300080000000, 0x300100000000
CELL = np.dtype([("src", "u8"), ("len", "u4"), ("bit", "u4"), ("last", "i4")], align=True)
STATE = np.dtype([("bit", "u4"), ("last", "i4")])
BOX = np.dtype([("src", "u8"), ("len", "u4"), ("tile", "i4", 2), ("corner", "i4", 2), ("size", "i4", 2), ("out", "u8"),
                ("pitch", "i8")], align=True)  # fmt: skip
SCALING = np.dtype([("scale", "f8"), ("zero", "f8"), ("dither", "u8"), ("blank", "i4"), ("flags", "i4")], align=True)
PROBLEM = np.dtype([("in", "u8"), ("out", "u8"), ("to", "u8"), ("n", "i8"), ("rows", "i8"), ("bytepix", "i4"),
                    ("block", "i4"), ("n_px", "i4"), ("how", SCALING)], align=True)  # fmt: skip
REPORT = np.dtype([("signal", "i4"), ("system_call", "i4"), ("address", "u8"), ("region", "i4"), ("unused", "i4")])
RESULT = np.dtype([("started", "i4"), ("returned", "i4")])
UNFINISHED = -99  # in place of what a kernel returned
SPOILS = {
    -98: "leaves the processor in another state: how it rounds, how it treats tiny numbers, or MMX registers in use",
    -97: "changes registers that belong to its caller",
}
REGIONS = {
    1: "its own static memory, which all threads share. What a call needs belongs into memory of its thread",
    2: "the end of its stack, which has 256 KB",
}
WITH_CHECKER, STRICT, TELLS = range(3)  # how the harness runs a kernel
LOADING = 0.25  # seconds of work while a library is loaded
LEAK = MB  # bytes that a kernel can have taken between the first question of a contest and the last
WARM = MB // 2  # bytes of answers that are written before the next ones go to the same places. They fit into the cache


@dataclass
class _Place:
    """Where an array lies in shared memory."""

    name: str
    address: int  # for the kernel
    range: slice  # for the gate, in the bytes of the memory
    gaps: np.ndarray | None = None  # which of these bytes nobody may change


class _Area:
    """Memory for one side of a question: what a kernel reads, what it writes, or what only its clerk may see.

    Every array lies between two closed pages, against the page behind it, or without `at_end` against the page in front
    of it. So a single byte too far is a fault. With `loose`, a random generator, it lies up to 64 bytes away from
    there, so that arrays do not all start at the same distance from a multiple of 64, as they would otherwise. Until
    `open` is called, `put` only measures how much room is needed.
    """

    def __init__(self, at_end=True, loose=None):
        self.at_end, self.loose, self.room, self.places, self.memory = at_end, loose, [], [], None

    def open(self, first, address):
        """Get the memory. Its first `first` bytes are for a table."""
        self.memory = Shared([first, *self.room], address)
        self.table = self.memory.bytes[self.memory.slots[0]]

    def put(self, name, align, what):
        """Place an array, or leave room for so many bytes. Returns the address."""
        k, size = len(self.places), getattr(what, "nbytes", what)
        rounded, place = -(-size // align) * align, _Place(name, 0, None)
        if self.memory is None:
            self.room += [0] * (k + 1 - len(self.room))
            self.room[k] = max(self.room[k], rounded + 64 * bool(self.loose))
        else:
            slot = self.memory.slots[k + 1]
            away = align * int(self.loose.integers(64 // align)) if self.loose else 0
            start = slot.stop - rounded - away if self.at_end else slot.start + away
            place = _Place(name, self.memory.address + start, slice(start, start + size))
            if isinstance(what, np.ndarray):
                self.memory.bytes[place.range] = np.ascontiguousarray(what).view(np.uint8).ravel()
        self.places.append(place)
        return place.address


def _group(question):
    """How many problems the clerk hands out at once. All problems of a timed question have the same size."""
    return max(1, WARM // (4 * _units(question[:1])))


def _is_damaged(batch):
    """Whether nobody knows the answer, so that the engine may refuse to give one."""
    return (batch.pixels if isinstance(batch, (CellBatch, BoxBatch)) else batch.values) is None


def _wrong_boxes(batch, out, right, is_damaged):
    """What is wrong with the pixels in `out`, or None. `right` has them box by box, and those of damaged boxes do not
    count.
    """
    each = batch.size.prod(axis=1)
    out = out.view("i4")[batch.places()]
    wrong = (out != right) & (np.repeat(is_damaged, each) == 0)
    if not wrong.any():
        return None
    at = int(np.argmax(wrong))
    k = int(np.searchsorted(np.cumsum(each), at, side="right"))
    place = divmod(at - int(each[:k].sum()), int(batch.size[k, 1]))
    count = f"{wrong.sum():,} of {wrong.size:,} pixels differ"
    return f"{count}, pixel {place} of box {k} is {out[at]} instead of {right[at]}"


class Kernel:
    """A kernel in the sandbox, and the questions that it will be asked.

    When it is `timed`, its clerk, which is harness.c in another process, hands out the problems of a question in small
    groups, keeps the time, and looks at random places whether the answers are right. Then all problems of a question
    have the same size, and some can be damaged.
    """

    def __init__(self, engine, questions, rng, *, mode=STRICT, **options):
        self.engine, self.rng, self.mode, self.options, self.taken = engine, rng, mode, options, math.inf
        self._start(questions, **options)

    def _start(self, questions, library="build", at_end=True, loose=False, threads=1, timed=False, core=-1):
        engine, rng, self.timed = self.engine, self.rng, timed
        loose = rng if loose or (timed and engine.operation == "to_float32") else None  # no timed one reads too far
        self.reads, self.writes, self.secrets = areas = _Area(at_end, loose), _Area(at_end, loose), _Area()
        for question in questions:
            self._lay_out(question)
        most = max(map(len, questions))
        closed = 2 * PAGE + 8 * (len(self.reads.room) + len(self.writes.room))
        self.reads.open(max(most * PROBLEM.itemsize, closed), QUESTIONS)
        self.writes.open(REPORT.itemsize + most * RESULT.itemsize, ANSWERS)
        self.secrets.open(most * PROBLEM.itemsize, SECRETS)
        self.noise = np.frombuffer(rng.bytes(len(self.writes.memory.bytes)), np.uint8)
        # Before the first question, the harness finds the pages to close in its place: how many, and where.
        closed = self.reads.memory.closed + self.writes.memory.closed
        closed = np.array([len(closed), *closed], np.uint64)
        self.reads.table[: closed.nbytes] = closed.view(np.uint8)
        self.report = self.writes.table[: REPORT.itemsize].view(REPORT)

        built, checked, environment = engine.work / f"{library}.so", library == "checked", []
        if checked:
            # GCC 13 gives AVX-512 variables a wrong alignment when it looks for uses after a return (its bug 110027).
            asan = "detect_leaks=0:hard_rss_limit_mb=4000:detect_stack_use_after_return=0"
            environment = [f"ASAN_OPTIONS={asan}", "UBSAN_OPTIONS=halt_on_error=1"]
            if b"__asan_init" in built.read_bytes():
                environment += [f"LD_PRELOAD={_memory_checker()}"]
        descriptors = self.reads.memory.read_only, self.writes.memory.descriptor
        mode = WITH_CHECKER if checked else self.mode
        serve = ["/harness", "serve", "/engine.so", engine.about["symbol"], engine.operation, threads, mode]
        options = {"proc": checked, "shuffle": not checked, "memory": "none" if checked else 2048 * MB}
        options |= {"file_size": MB, "core": core, "descriptors": descriptors, "seconds": 30}
        options |= {"most": TOGETHER[engine.operation]}
        try:
            command = ["/usr/bin/env", *environment, *serve, *descriptors]
            try:
                self.program = Program(command, {"/engine.so": built}, **options)
            except Ended as end:  # nothing of the engine has run until now
                raise NotJudged(f"the sandbox does not work, it {end}: {end.printed}") from None
            self._load(questions[0], checked)
            if timed:
                files = self.reads.memory.descriptor, self.writes.memory.read_only, self.secrets.memory.read_only
                self.program.employ(core, engine.operation, descriptors=files)
        finally:
            for area in areas:
                area.memory.close()

    def _load(self, question, checked):
        """Let the harness load the library, which runs code of the engine for the first time."""
        try:
            self.program.ask("load", PATIENCE)
        except Ended as end:
            self.program.close()
            why = f"its library cannot be loaded, it {self._explain(end)}"
            raise Rejected(self._ask_where(question) or why) from None
        if self.program.busy > LOADING and not checked:
            self.program.close()
            raise Rejected(
                f"its library works for {self.program.busy:.2f} s while it is loaded, and {LOADING} s is the most"
            )

    def ask(self, question):
        """Ask a question, check the answers, and return the seconds it took."""
        said, seconds, returned = self._pose(question)
        for problem, code in zip(question, returned, strict=True):
            if code and not _is_damaged(problem[1]):
                raise Rejected(f"returned {code}, although nothing is damaged", problem)
        if self.timed:
            seconds, wrong = said.split()
            if int(wrong) >= 0:
                raise Rejected("gives a wrong answer while it is timed", question[int(wrong)])
            seconds = max(float(seconds), self.program.busy)  # it may have worked when nobody looked at the clock
            self.taken = min(self.taken, self.program.memory[1])
        else:
            self._check_bounds(question)
            places = iter(self.writes.places)
            for problem in question:
                self._compare(problem, places)
        self.last = question, seconds
        return seconds

    def again(self):
        """Ask the last question once more. Returns the time it takes now, relative to the first time."""
        question, first = self.last
        now = self.ask(question)
        if (more := self.program.memory[1] - self.taken) > LEAK:
            raise Rejected(
                f"does not give back its memory: it takes {more / MB:.1f} MB more after a few thousand calls"
            )
        return now / first

    def survive(self, question):
        """Ask about a damaged problem. Returns the return code, `out`, and the end states or which boxes are damaged."""
        _, _, (code,) = self._pose(question)
        self._check_bounds(question)
        if code not in (0, -1):
            raise Rejected(f"returned {code}, which is neither 0 nor -1", question[0])
        return code, *(self._written(place).copy() for place in self.writes.places)

    def _lay_out(self, question):
        """Place everything that a question is about.

        Returns the problems as the harness reads them, and a table for the clerk with the same fields. That one leads
        to the right answers, and to the inputs that the clerk brings at the last moment.
        """
        table, secrets = np.zeros((2, len(question)), PROBLEM)
        self.reads.places, self.secrets.places, streams = [], [], {}
        group = _group(question) if self.timed else len(question)
        for k, (_, batch) in enumerate(question):
            if k % group == 0:
                self.writes.places = []  # the next answers go to the same places
            if isinstance(batch, CellBatch):
                self._place_cells(batch, table[k], secrets[k], streams)
            elif isinstance(batch, BoxBatch):
                self._place_boxes(batch, table[k], secrets[k], streams)
            else:
                if k % group == 0:
                    self.reads.places = []  # and so do the inputs that the clerk brings
                self._place_conversion(batch, table[k], secrets[k])
        return table, secrets

    def _place_streams(self, batch, streams):
        """Place the streams of a batch. `streams` holds the addresses of those that have a place. Returns all."""
        places, padding = [], self.rng.integers(256, size=(len(batch.start), PADDING), dtype="u1")
        for k, (start, length) in enumerate(zip(batch.start.tolist(), batch.length.tolist(), strict=True)):
            key = id(batch.data), start, length
            if key not in streams:
                stream = batch.data[start : start + length + PADDING].copy()
                stream[length:] = padding[k]
                streams[key] = self.reads.put("a stream", 1, stream)
            places.append(streams[key])
        return places

    def _place_cells(self, batch, row, secret, streams):
        """The same as _lay_out for a call of rice_cells."""
        cells = np.zeros(len(batch.start), CELL)
        cells["src"], cells["len"] = self._place_streams(batch, streams), batch.length
        cells["bit"], cells["last"] = batch.bit, batch.last
        row["in"], row["n"] = self.reads.put("the cells", 8, cells), len(cells)
        row["bytepix"], row["block"], row["n_px"] = batch.bytepix, batch.block, batch.n_px
        row["out"] = self.writes.put("`out`", 64, 4 * len(cells) * batch.n_px)
        row["to"] = self.writes.put("`to`", 4, STATE.itemsize * len(cells))
        if self.timed and not _is_damaged(batch):
            ends = np.zeros(len(cells), STATE)
            ends["bit"], ends["last"] = batch.end_bit, batch.end_last
            secret["out"], secret["to"] = self.secrets.put("", 64, batch.pixels), self.secrets.put("", 4, ends)

    def _place_boxes(self, batch, row, secret, streams):
        """The same as _lay_out for a call of hcompress_boxes."""
        boxes = np.zeros(len(batch.start), BOX)
        row["out"] = self.writes.put("`out`", 4, 4 * batch.room())
        self.writes.places[-1].gaps = gaps = np.ones((batch.room(), 4), bool)
        gaps[batch.places()] = False
        row["to"] = self.writes.put("`is_damaged`", 1, len(boxes))
        boxes["src"], boxes["len"] = self._place_streams(batch, streams), batch.length
        boxes["tile"], boxes["corner"], boxes["size"] = batch.tile, batch.corner, batch.size
        boxes["out"], boxes["pitch"] = row["out"] + 4 * batch.at.astype("u8"), batch.pitch
        row["in"], row["n"], row["n_px"] = self.reads.put("the boxes", 8, boxes), len(boxes), batch.room()
        row["how"]["flags"] = batch.flags
        if self.timed and not _is_damaged(batch):  # these leave no gaps in `out`
            picture = np.empty(batch.room(), "i4")
            picture[batch.places()] = batch.pixels
            secret["out"] = self.secrets.put("", 64, picture)
            secret["to"] = self.secrets.put("", 1, np.zeros(len(boxes), "u1"))

    def _place_conversion(self, batch, row, secret):
        """The same as _lay_out for a call of to_float32, or for a call for each row."""
        row["rows"], row["n"] = batch.stored.shape if batch.stored.ndim == 2 else (1, batch.stored.size)
        row["how"] = (batch.scale, batch.zero, 0, batch.blank, batch.flags)
        row["in"], secret["in"] = self._place_input("`in`", batch.stored)
        if batch.dither is not None:
            row["how"]["dither"], secret["how"]["dither"] = self._place_input("the dither", batch.dither)
        row["out"] = self.writes.put("`out`", 4, batch.stored.nbytes)
        if self.timed:
            secret["out"] = self.secrets.put("", 64, batch.values)

    def _place_input(self, name, array):
        """Place an array that a conversion reads. When it is timed, the clerk gets it, and the kernel only the room."""
        if self.timed:
            return self.reads.put(name, 4, array.nbytes), self.secrets.put("", 64, array)
        return self.reads.put(name, 4, array), 0

    def _pose(self, question):
        """Let the kernel work on a question. Returns what the harness said, the seconds, and the return codes."""
        self.writes.memory.bytes[:] = self.noise
        for area, table in zip((self.reads, self.secrets), self._lay_out(question), strict=True):
            area.table[: table.nbytes] = table.view(np.uint8)
        self.report[:] = 0
        results = self.writes.table[REPORT.itemsize :][: len(question) * RESULT.itemsize].view(RESULT)
        results["started"], results["returned"] = 0, UNFINISHED
        try:
            what = f"{len(question)} {_group(question)}" if self.timed else f"0 {len(question)}"
            said, seconds = self.program.ask(what, PATIENCE)
        except Ended as end:
            stuck = np.flatnonzero((results["started"] == 1) & (results["returned"] == UNFINISHED))
            why = self._explain(end)
            raise Rejected(self._ask_where(question) or why, question[stuck[0] if len(stuck) else 0]) from None
        returned = results["returned"].tolist()
        for code in SPOILS.keys() & set(returned):
            raise Rejected(SPOILS[code], question[returned.index(code)])
        return said, seconds, returned

    def _ask_where(self, question):
        """Why a kernel has failed, from a second process that may report its own end, or None.

        A kernel could use that to hide a fault, so the first process has no such right, and it alone counts.
        """
        if self.mode != STRICT or self.options.get("library") == "checked":
            return None
        try:
            told = Kernel(self.engine, [question], self.rng, mode=TELLS, **self.options)
            with contextlib.closing(told.program):
                for _ in range(2):  # after the first time, its static memory is closed
                    told._pose(question)
        except Rejected as why:
            return why.reason
        return None

    def _written(self, place):
        return self.writes.memory.bytes[place.range]

    def _check_bounds(self, question):
        """Everything around the answers has to be as it was."""
        changed = self.writes.memory.bytes != self.noise
        changed[self.writes.memory.slots[0]] = False
        for place in self.writes.places:
            changed[place.range] &= False if place.gaps is None else place.gaps.ravel()
        if changed.any():
            where = self._where(self.writes.memory.address + int(np.argmax(changed)))
            raise Rejected(f"wrote to {where}", question[0])

    def _where(self, address):
        """An address in words: how far it is from the nearest array."""

        def distance(place):
            size = place.range.stop - place.range.start
            return max(place.address - address, address - place.address - size + 1, 0)

        place = min(self.reads.places + self.writes.places, key=distance)
        if address < 1 << 16:
            return "a null pointer, or an address that is not aligned as its instruction needs"
        if distance(place) > 1 << 20:
            return f"the address {address:#x}, which has nothing to do with the question"
        if not distance(place):
            return place.name if place.gaps is None else f"a pixel of {place.name} that belongs to no box"
        name = "the padding of a stream" if place.name == "a stream" else place.name
        return f"byte {distance(place)} {'in front of' if address < place.address else 'past the end of'} {name}"

    def _explain(self, end):
        """Why the process of the kernel ended, in words."""
        number, address = int(self.report["signal"][0]), int(self.report["address"][0])
        if number == signal.SIGSYS:
            name = _system_calls().get(int(self.report["system_call"][0]), "unknown")
            why = next((why for why, names in FORBIDDEN.items() if name in names), "no kernel needs")
            return f"made the system call `{name}`, which {why}"
        if end.signal == signal.SIGSYS:
            return "made a system call that is forbidden" if self.mode == STRICT else NETWORK
        if number in (signal.SIGSEGV, signal.SIGBUS):
            return f"touched {REGIONS.get(int(self.report['region'][0])) or self._where(address)}"
        what = f"crashed with {sandbox.name_of(number)}" if number else str(end)
        error = re.search(r"ERROR: AddressSanitizer:.*|\S+: runtime error:.*", end.printed)
        printed = error[0] if error else end.printed
        return f"{what} and printed: {printed}" if printed else what

    def _compare(self, problem, places):
        """Raise Rejected unless every pixel and every end state has the right bits."""
        batch, out = problem[1], self._written(next(places))
        if isinstance(batch, BoxBatch):
            if (is_damaged := self._written(next(places))).any():
                raise Rejected(f"returned 0, although is_damaged is {is_damaged.tolist()}", problem)
            if wrong := _wrong_boxes(batch, out, batch.pixels, is_damaged):
                raise Rejected(wrong, problem)
            return
        if isinstance(batch, CellBatch):
            out, want, to = out.view("i4").reshape(batch.pixels.shape), batch.pixels, self._written(next(places))
            wrong = out != want
        else:
            out, want, to = out.view("f4"), batch.values.ravel(), None
            wrong = ~same_bits(out, want)
        if wrong.any():
            at = np.unravel_index(np.argmax(wrong), wrong.shape)
            place = f"pixel {at[1]} of cell {at[0]}" if len(at) == 2 else f"pixel {at[0]}"
            count = f"{wrong.sum():,} of {wrong.size:,} pixels differ"
            raise Rejected(f"{count}, {place} is {out[at]} instead of {want[at]}", problem)
        if to is None:
            return
        to = to.view(STATE)
        for name, got, want in (("bit", to["bit"], batch.end_bit), ("pixel", to["last"], batch.end_last)):
            if (got != want).any():
                k, count = np.argmax(got != want), (got != want).sum()
                reason = f"the {name} in the end state of cell {k} is {got[k]} instead of {want[k]}"
                raise Rejected(f"{count:,} of {len(to):,} end states differ, {reason}", problem)


NETWORK = "tried to open a network connection"
FORBIDDEN = {
    "starts a thread or a process": ("clone", "clone3", "fork", "vfork", "execve", "execveat"),
    "opens a file": ("open", "openat", "openat2"),
    "handles a signal, as a program does before it starts a thread": ("rt_sigaction",),
    "changes the memory of the question": ("mmap", "munmap", "mprotect", "pkey_mprotect", "mremap"),
}


@functools.cache
def _memory_checker():
    """The library behind -fsanitize=address, which has to be loaded first. That of GCC also serves LLVM and Rust."""
    found = sandbox.output_of("gcc", "-print-file-name=libasan.so")
    if not os.path.isabs(found):
        raise NotJudged("the gate needs libasan, which comes with GCC, for engines with a `checked` build")
    return os.path.realpath(found)


@functools.cache
def _system_calls():
    """The names of the system calls on this kind of processor, by number."""
    macros = sandbox.output_of("cc", "-dM", "-E", "-include", "sys/syscall.h", "-xc", "/dev/null")
    return {int(number): name for name, number in re.findall(r"(?m)^#define __NR_(\w+) (\d+)$", macros)}


# ---- readers ---------------------------------------------------------------------------------------------------------


class Reader:
    """A reader in the sandbox, and the questions that it will be asked."""

    def __init__(self, engine, questions, rng, *, core=-1):
        self.engine, self.image, batches = engine, None, [batch for question in questions for _, batch in question]
        self.timed = core >= 0
        corners = max(16 * len(b.corners) for b in batches)
        self.memory = Shared([corners, max(map(_pixel_bytes, batches)) + 2 * PAGE])
        self.noise = np.frombuffer(rng.bytes(len(self.memory.bytes)), np.uint8)
        self.desk = Path(tempfile.mkdtemp(dir=engine.work))  # where the file of a question appears
        self.desk.chmod(0o755)
        try:
            self.program, first = _start_worker(engine, self.memory, {"/question": self.desk}, core)
        finally:
            self.memory.close()
        self.before = np.minimum(self._taken(), _memory_of(tuple(engine.about["packages"]), engine.kept))
        self.prepares = first.get("prepares")
        self._check_threads()

    def ask(self, question):
        """Ask for cutouts, compare every bit of them, and return the seconds it took, `open` included."""
        total = 0.0
        if self.timed:
            self.image = None  # every question starts with `open`
        for problem in question:
            if (problem[1].path, problem[1].hdu) != self.image:
                total += self._open(problem)
            seconds = self._cut(problem)
            total += seconds
            self.last = problem, seconds
        return total

    def again(self):
        """Ask for the last cutouts once more. Returns the time it takes now, relative to the first time."""
        problem, first = self.last
        return self._cut(problem) / first

    def ask_in_turns(self, question):
        """Ask about images that are all open at the same time, in turns, as a program does that compares them."""
        for k, problem in enumerate(question):
            self._open(problem, kept=k)
        for k in (*range(len(question)), 0):
            self._cut(question[k], image=k)

    def survive(self, question):
        """Ask about a damaged file. Returns whether the reader refused it."""
        self.image = None
        try:
            self._open(question[0], is_damaged=True)
            self._cut(question[0], is_damaged=True)
        except _Refused:
            return True
        return False

    def _say(self, problem, is_damaged, name, **question):
        """Ask one thing of the worker. Returns its answer, and the seconds it took."""
        try:
            line, seconds = self.program.ask(json.dumps(question), PATIENCE)
        except Ended as end:
            printed = f" and printed: {' / '.join(end.printed[-300:].splitlines())}" if end.printed else ""
            raise Rejected(NETWORK if end.signal == signal.SIGSYS else f"{end}{printed}", problem) from None
        if self.program.busy > 1.2 * seconds + 0.002:
            cores = self.program.busy / seconds
            raise Rejected(f"kept {cores:.1f} cores busy, and a request is for one thread", problem)
        answer = _parsed(line)
        if "raised" in answer:
            raise (_Refused if is_damaged else Rejected(f"`{name}` raised {answer['raised']}", problem))
        self._check_threads(problem)
        if not is_damaged:
            self._check_memory(problem)
        return answer, seconds

    def _open(self, problem, is_damaged=False, kept=0):
        """Open a file, while the first `kept` images stay open. The file appears now, and the clock starts next."""
        batch = problem[1]
        for old in self.desk.iterdir():
            old.unlink()
        shown, size = _own_copy(batch.path, self.engine.work), os.path.getsize(batch.path)
        sidecar = self._sidecar(problem, shown, is_damaged) if self.prepares else None
        os.link(shown, self.desk / "image.fits")
        if sidecar:
            os.link(sidecar, self.desk / "sidecar")
        self.allowed = (self.allowed if kept else self.before) + size + GROWTH
        where = {"path": "/question/image.fits", "sidecar": ["/question/sidecar"] if sidecar else [], "kept": kept}
        answer, seconds = self._say(problem, is_damaged, "open", hdu=batch.hdu, **where)
        if not is_damaged and answer.get("shape") != _shape(batch.path, batch.hdu):
            shape = _shape(batch.path, batch.hdu)
            raise Rejected(f"`shape` is {answer.get('shape')} instead of {shape}", problem)
        self.image = batch.path, batch.hdu
        return seconds

    def _cut(self, problem, is_damaged=False, image=0):
        """Ask for the cutouts of a problem. Returns the seconds it took."""
        batch, memory = problem[1], self.memory.bytes
        shape = len(batch.corners), batch.height, batch.width
        corners, room = self.memory.slots
        out = slice(room.start + PAGE, room.start + PAGE + _pixel_bytes(batch))
        memory[:] = self.noise
        memory[corners.start :][: 16 * shape[0]] = batch.corners.astype("i8").view(np.uint8).ravel()
        places = {"image": image, "corners": corners.start, "out": out.start}
        _, seconds = self._say(problem, is_damaged, "cutouts", shape=shape, **places)
        changed = memory != self.noise
        changed[corners] = changed[out] = False
        if changed.any():
            raise Rejected("wrote outside of `out`", problem)
        if not is_damaged:
            self._compare(problem, memory[out].view("f4").reshape(shape))
        return seconds

    def _taken(self):
        """The memory of the reader, without that which is there for the answers."""
        return self.program.memory - (len(self.memory.bytes), 0)

    def _check_memory(self, problem):
        """The memory may grow by the size of the file and a bit. What the packages take without a file is free.

        Memory that belongs to no file is looked at on its own too, or a reader could make room by giving up the pages
        of its libraries.
        """
        for used, most in zip(self._taken().tolist(), self.allowed.tolist(), strict=True):
            if used > most:
                rule = f"what its packages take, the size of the file and {GROWTH // MB} MB"
                why = f"takes {used // MB:,} MB of memory, and {most // MB:,} MB is the most here: {rule}"
                raise Rejected(why, problem)

    def _check_threads(self, problem=None):
        """Threads count for all engines together. Whoever holds them all stops the others, even in another gate."""
        count = len(os.listdir(f"/proc/{self.program._pid}/task"))
        if count > THREADS:
            raise Rejected(f"holds {count:,} threads, and {THREADS} is the most", problem)

    def _compare(self, problem, out):
        batch = problem[1]
        wrong = ~same_bits(out, batch.values)
        if wrong.any():
            k = int(np.argmax(wrong.any(axis=(1, 2))))
            y, x = np.unravel_index(np.argmax(wrong[k]), wrong[k].shape)
            count = f"{wrong[k].sum():,} of {wrong[k].size:,} pixels differ in cutout {k + 1} of {len(out)}"
            values = f"is {out[k, y, x]} instead of {batch.values[k, y, x]}"
            raise Rejected(f"{count}, pixel {tuple((batch.corners[k] + (y, x)).tolist())} {values}", problem)

    def _sidecar(self, problem, shown, is_damaged):
        """What `prepare` wrote for a file, or None. Preparation is free, as long as its result is small."""
        batch = problem[1]
        key = batch.path, batch.hdu
        if key not in self.engine.sidecars:
            sidecar = Path(tempfile.mkdtemp(dir=self.engine.work)) / "sidecar"
            most = os.path.getsize(batch.path) // 10
            command = [*_python()[0], "/worker.py", "prepare", self.engine.about["module"]]
            command += ["/question/image.fits", str(batch.hdu), sandbox.OUTPUT]
            files = {**_shown_to_readers(self.engine), "/question/image.fits": shown}
            left = PREPARING - self.engine.prepared
            options = {
                "seconds": min(BUILDING, max(round(left, 1), 0)),
                "room": most + 16 * MB,
                "file_size": max(most, 1),
            }
            try:
                code, printed, seconds = sandbox.run(command, files, sidecar, **options)
            except Ended as end:
                rule = f"{BUILDING} s is the most for a file, and {PREPARING} s for all files together"
                raise Rejected(f"`prepare` {end}, and {rule}", problem) from None
            self.engine.prepared += seconds
            _check_start(printed)
            if code > 128 or (code and not is_damaged):
                why = f"exit code {code}: {printed}, and a sidecar can have {most:,} bytes, a tenth of the file"
                raise Rejected(f"`prepare` failed with {why}", problem)
            sidecar.chmod(0o644)
            self.engine.sidecars[key] = sidecar if not code and sidecar.stat().st_size else None
        return self.engine.sidecars[key]


OPERATIONS = {"rice_cells": Kernel, "to_float32": Kernel, "hcompress_boxes": Kernel, "image_cutouts": Reader}


class _Refused(Exception):
    """A reader raised an exception because of a damaged file, which is its right."""


def _pixel_bytes(batch):
    return 4 * len(batch.corners) * batch.height * batch.width


def _parsed(line):
    """An answer of the worker. The reader lives in the same process, so it can be anything."""
    with contextlib.suppress(ValueError, RecursionError):
        answer = json.loads(line)
        if isinstance(answer, dict):
            if "raised" in answer:
                answer["raised"] = sandbox.plain(str(answer["raised"]))
            return answer
    raise Rejected("wrote something between the answers of the worker")


def _start_worker(engine, memory, shown, core=-1):
    """Start worker.py with a reader. Returns the program, and what it says about the reader."""
    command = [*_python()[0], "/worker.py", "serve", engine.about["module"], memory.descriptor, len(memory.bytes)]
    options = {"memory": 8192 * MB, "file_size": MB, "proc": True, "seconds": 120, "most": TOGETHER["image_cutouts"]}
    shown = {**_shown_to_readers(engine), **shown}
    try:
        program = Program(command, shown, descriptors=[memory.descriptor], core=core, **options)
    except Ended as end:
        _check_start(end.printed)
        raise Rejected(f"its module cannot be loaded, it {end}: {end.printed}") from None
    first = _parsed(program.first)
    if "raised" in first:
        program.close()
        raise Rejected(f"its module cannot be loaded: {first['raised']}")
    return program, first


@functools.cache
def _memory_of(packages, kept=()):
    """Bytes that a process takes when it has loaded some packages, and nothing else."""
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        folder.chmod(0o755)
        (folder / "engine.py").write_text("".join(f"import {package}\n" for package in packages))
        about = {"module": "engine.py", "packages": packages}
        memory = Shared([PAGE])
        try:
            program, _ = _start_worker(Engine(about, "", folder, folder, kept), memory, {})
        except Rejected as why:
            raise NotJudged(f"the packages {', '.join(packages)} do not work here: {why}") from None
        finally:
            memory.close()
        with contextlib.closing(program):
            return program.memory


@functools.cache
def _shape(path, hdu):
    with fitsio.FITS(path) as file:
        return [int(n) for n in file[hdu].get_dims()]


def _own_copy(path, work):
    """A copy of a file that only this engine reads, next to its desks, so that it can be linked.

    Engines that share a file share its pages in memory and its locks. So one could make the other one wait.
    """
    place = work / "files" / hashlib.sha256(str(path).encode()).hexdigest()
    if not place.exists():
        place.parent.mkdir(exist_ok=True)
        subprocess.run(["cp", "--sparse=always", path, place], check=True)
        place.chmod(0o644)
    return place


@functools.cache
def _python():
    """The command for this Python without any packages, and what the sandbox has to show for it."""
    base = Path(sys.base_prefix).resolve()
    shown = {} if base.is_relative_to("/usr") else {str(base): base}
    return [str(Path(sys.executable).resolve()), "-I", "-S", "-B"], shown


def _shown_to_readers(engine):
    packages = _site(tuple(engine.about["packages"]), engine.kept)
    return {**_python()[1], **packages, "/worker.py": HERE / "worker.py", "/engine": engine.folder}


@functools.cache
def _site(names, kept=()):
    """The packages that a reader imports, with everything that they depend on: {place in the sandbox: path here}.
    Those that were `kept` in the ledger come from there.
    """
    shown, owners, todo, seen = {}, importlib.metadata.packages_distributions(), [], set()
    for name in ("numpy", *names):
        todo += owners.get(name, [])
        place = dict(kept).get(name) or _place_of(name)
        shown[f"/site/{place.name}"] = place
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            package = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue  # a dependency for other machines
        for top in {file.parts[0] for file in package.files or () if file.parts[0] != ".."}:
            shown[f"/site/{top}"] = package.locate_file(top)
        todo += [re.match(r"[\w.-]+", need)[0] for need in package.requires or () if "extra ==" not in need]
    return shown


def _place_of(name):
    """The folder of a package, or the file of a module."""
    found = importlib.util.find_spec(name)
    if not found:
        raise NotJudged(f"the package {name} is not installed here")
    return Path(found.submodule_search_locations[0] if found.submodule_search_locations else found.origin)


def _version(name, kept=()):
    """The version of a package, and a hash of all files that a reader sees with it, because they can change without a
    new version. A package that has none, such as bolide in its repository, has only the hash of its own files, and
    the ledger keeps them.
    """
    place = dict(kept).get(name) or _place_of(name)
    for owner in importlib.metadata.packages_distributions().get(name, ()):
        package = importlib.metadata.distribution(owner)
        if place.is_relative_to(package.locate_file("")) and package.files:
            shown = "".join(f"{at} {_hash_of(Path(source))}\n" for at, source in sorted(_site((name,)).items()))
            return f"{package.version}, files {hashlib.sha256(shown.encode()).hexdigest()}"
    return f"files {_hash_of(place)}"


@functools.cache
def _hash_of(place):
    """The hash of a file, or of everything in a folder."""
    digest, files = hashlib.sha256(), [place]
    if place.is_dir():
        files = sorted(p for p in place.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for file in files:
        digest.update(f"{file.relative_to(place.parent)}\0{file.stat().st_size}\0".encode())
        with open(file, "rb") as content:
            while part := content.read(MB):
                digest.update(part)
    return digest.hexdigest()


# ---- questions for a contest -----------------------------------------------------------------------------------------


def _image(path, hdu):
    """All pixels of an image as CFITSIO gives them: float32, with NaN where they are missing."""
    with fitsio.FITS(path) as file:
        image, header = file[hdu], file[hdu].read_header()
        pixels, blank = image.read().astype("f4", copy=False), header.get("ZBLANK", header.get("BLANK"))
        if header.get("ZBITPIX", header["BITPIX"]) > 0 and blank is not None:
            image.ignore_scaling = True  # fitsio does not look for missing pixels in integers
            pixels[image.read() == blank] = np.nan
    return pixels


def typical_cutouts(rng, path, hdu, label, known=(), n=CUTOUTS):
    """n cutouts at random places in an image. `known` are other problems about it, which have to agree with it."""
    pixels, problems = _image(path, hdu), []
    for _, batch in known:
        for (y, x), values in zip(batch.corners, batch.values, strict=True):
            if not same_bits(pixels[y : y + batch.height, x : x + batch.width], values).all():
                raise NotJudged(f"the gate and the probes do not agree about the pixels of {path}")
    height, width = np.minimum(pixels.shape, SIZE)
    for first in range(0, n, REQUEST):
        corners = rng.integers(0, np.array(pixels.shape) - (height, width) + 1, (min(n - first, REQUEST), 2))
        values = np.stack([pixels[y : y + height, x : x + width] for y, x in corners])
        batch = CutoutBatch(str(path), hdu, corners, int(height), int(width), values)
        problems.append((f"{label}: {len(corners)} cutouts of {height} x {width}", batch))
    return problems


def many_cutouts(rng, problem):
    """Very many tiny cutouts from the image that a problem is about."""
    batch = problem[1]
    pixels = _image(batch.path, batch.hdu)
    height, width = np.minimum(pixels.shape, rng.integers(1, 5, 2)).tolist()
    corners = rng.integers(0, np.array(pixels.shape) - (height, width) + 1, (MANY, 2))
    values = np.stack([pixels[y : y + height, x : x + width] for y, x in corners])
    label = f"{MANY:,} cutouts of the image in: {problem[0]}"
    return label, CutoutBatch(batch.path, batch.hdu, corners, height, width, values)


def typical_conversions(rng, n, is_dithered):
    """Tiles of 16,384 pixels or a bit less, each with a scale of its own, that are converted in pieces of n pixels."""
    blank, zero_code, problems = -2147483647, -2147483646, []
    for _ in range(PIXELS["to_float32"] // (1 << 14)):
        stored = rng.integers(-1000, 20000, ((1 << 14) // n, n), "i4")
        scale, zero, rare = rng.uniform(1e-4, 1e-2), rng.normal(0, 10), rng.random(stored.shape)
        stored[rare < 0.002], stored[rare > 0.998] = zero_code, blank
        dither = rng.random(stored.shape, "f4") if is_dithered else None
        value = (stored - dither.astype("f8") + 0.5 if is_dithered else stored.astype("f8")) * scale + zero
        value[stored == blank] = np.nan
        if is_dithered:
            value[stored == zero_code] = 0
        flags = 3 if is_dithered else 1  # RL_HAS_BLANK and RL_EXACT_ZERO
        batch = ScaleBatch(stored, scale, zero, dither, blank, flags, value.astype("f4"))
        problems.append((f"pieces of {n:,} pixels{', dithered' if is_dithered else ''}", batch))
    return problems


def copy_of_image(rng, path, hdu, place):
    """Write a file that did not exist before: the image moved round by some pixels, and compressed again.

    Neighbours change places as well. Otherwise a reader that knows the public image would know this one, as soon as it
    has found how far it was moved. The order of neighbours is more than a sidecar has room for.
    """
    codecs = {"RICE_1": "RICE", "RICE_ONE": "RICE", "GZIP_1": "GZIP", "PLIO_1": "PLIO", "HCOMPRESS_1": "HCOMPRESS"}
    with fitsio.FITS(path) as file:
        header = file[hdu].read_header()
        file[hdu].ignore_scaling = header["ZBITPIX"] > 0
        pixels = file[hdu].read()
    pixels = np.roll(pixels, rng.integers(1, pixels.shape, endpoint=True), axis=(0, 1))
    groups = pixels[:, : pixels.shape[1] // MIXED * MIXED]
    groups[:] = rng.permuted(groups.reshape(-1, MIXED), axis=1).reshape(groups.shape)
    options = {"compress": codecs.get(header["ZCMPTYPE"], header["ZCMPTYPE"])}
    options["tile_dims"] = [header.get("ZTILE2", 1), header.get("ZTILE1", pixels.shape[1])]
    if header["ZBITPIX"] < 0:
        with fits.open(path, disable_image_compression=True, ignore_missing_end=True) as file:
            table = file[hdu].data
            step = np.median(table["ZSCALE"]) if "ZSCALE" in table.names else header.get("ZSCALE", 0)
        method = header.get("ZQUANTIZ", "NO_DITHER").strip() if step else None  # without a step, no bit is lost
        options |= {"qlevel": -float(step), "qmethod": method, "dither_seed": int(rng.integers(1, 10001))}
    fitsio.write(str(place), pixels, clobber=True, **options)
    with fitsio.FITS(str(place), "rw") as file:
        for name in "BSCALE", "BZERO", "BLANK":
            if header["ZBITPIX"] > 0 and name in header:
                file[1].write_key(name, header[name])


def copy_of_cells(rng, image, problems, place, n_px=128):
    """Calls with cells that nobody can know, made from those of a real image and compressed by CFITSIO.

    In each block the differences between neighbours come in another order. So every block keeps its number of bits, and
    a kernel needs the same time as for the real image. A call has a cell for each row of a cutout, and nobody can know
    how many that will be, so there is no number that a kernel could be tuned for.
    """
    piece, tile, block, rows, bytepix = 128, 1024, 32, int(rng.integers(40, 100)), problems[0][1].bytepix
    kind, signed = {1: ("u1", "i1"), 2: ("i2", "i2"), 4: ("i4", "i4")}[bytepix]
    pieces = [b.pixels[:, : b.n_px // piece * piece].reshape(-1, piece) for _, b in problems if b.n_px >= piece]
    n_tiles, per_tile = PIXELS["rice_cells"] // (tile * rows) * rows, tile // n_px
    pieces = np.resize(np.concatenate(pieces), (n_tiles * tile // piece, piece)).astype(kind)
    changes = np.diff(pieces, axis=1, prepend=pieces[:, :1])
    changes = rng.permuted(changes.reshape(-1, block), axis=1).reshape(-1, tile)
    tiles = pieces[:: tile // piece, :1] + np.cumsum(changes, axis=1, dtype=kind)

    # Four tiles hold what is rare in images: noise of every strength, and single pixels far away from their neighbours.
    # So a kernel cannot leave out what it needs for them, and they are too few to change its time.
    hard = rng.integers(len(tiles) // rows) * rows + rng.choice(rows, 4, replace=False)
    weaker = np.repeat(rng.integers(8 * bytepix + 1, size=(4, tiles.shape[1] // block)), block, axis=1)
    weaker = np.where(rng.random(weaker.shape) < 0.02, rng.integers(8 * bytepix + 1, size=weaker.shape), weaker)
    tiles[hard] = rng.integers(1 << 8 * bytepix, size=weaker.shape) >> weaker

    fitsio.write(str(place), tiles, compress="RICE", tile_dims=[1, tiles.shape[1]], clobber=True)
    data, start, length = _streams_in(place, len(tiles))

    # Where a cell ends follows from the field in front of each block, which says how the differences are stored.
    change = np.diff(tiles, axis=1, prepend=tiles[:, :1]).view(signed).astype("i8")
    folded, ends = np.where(change < 0, ~(change << 1), change << 1), [np.full(len(tiles), 8 * bytepix)]
    field_bits, raw = {1: (3, 7), 2: (4, 15), 4: (5, 26)}[bytepix]
    for part in np.split(folded, tiles.shape[1] // block, axis=1):
        window = data[start + ends[-1] // 8].astype("i8") << 8 | data[start + ends[-1] // 8 + 1]
        field = window >> (16 - ends[-1] % 8 - field_bits) & (1 << field_bits) - 1
        codes = (part >> np.maximum(field - 1, 0)[:, None]).sum(axis=1) + block * field
        codes = np.select([field == 0, field == raw], [0, 8 * bytepix * block], codes)
        ends.append(ends[-1] + field_bits + codes)
    if (-(-ends[-1] // 8) != length).any():
        raise NotJudged("the gate cannot follow what CFITSIO has compressed")

    # Each cell of a call comes from another tile, as in a cutout.
    pixels, bits = tiles.astype("i4").reshape(-1, per_tile, n_px), np.stack(ends[:: n_px // block], axis=1)
    lasts = np.column_stack([pixels[:, 0, 0], pixels[:, :, -1]])
    start, length = (np.repeat(array[:, None], per_tile, axis=1) for array in (start, length.astype("u4")))
    bits = bits.astype("u4")
    cells = start, length, bits[:, :-1], lasts[:, :-1], pixels, bits[:, 1:], lasts[:, 1:]
    calls = [a.reshape(-1, rows, *a.shape[1:]).swapaxes(1, 2).reshape(-1, rows, *a.shape[2:]) for a in cells]
    label = f"a copy of {image}: {rows} cells of {n_px} pixels"
    return [(label, CellBatch(bytepix, block, n_px, data, *call)) for call in zip(*calls, strict=True)]


def _streams_in(place, tiles):
    """The bytes of a file that CFITSIO has written, and where the stream of each tile starts in them, and its length."""
    with fits.open(place, disable_image_compression=True) as file:
        width, at = file[1].header["NAXIS1"], file[1].fileinfo()["datLoc"]
    data = np.append(np.fromfile(place, "u1")[at:], np.zeros(PADDING, "u1"))
    table = data[: width * tiles].view(">i4").reshape(tiles, -1).astype("i8")
    return data, table[:, 1] + width * tiles, table[:, 0]


def copy_of_boxes(rng, image, problems, place):
    """Calls with tiles that nobody can know, made from a real image and compressed by CFITSIO.

    Each tile is a window at a random place of a real cutout, mirrored at random. So a kernel needs the same time as for
    the real image. A call has the boxes of one cutout, whose size nobody can know, and no tile comes in two calls.
    """
    wide, tile = problems[0][1].flags & 2, problems[0][1].tile.max(axis=0)  # RL_WIDE
    size = np.minimum(rng.integers(48, 97, 2), tile)
    pictures = []
    for _, batch in problems:
        picture = np.empty(batch.room(), "i4")
        picture[batch.places()] = batch.pixels
        picture = picture.reshape(-1, batch.pitch[0])
        if (picture.shape >= tile).all():
            pictures.append(picture)
    calls = PIXELS["hcompress_boxes"] // int(size.prod())  # each has a square of four tiles for itself
    tiles = np.empty((2, 2 * calls, *tile), "i4" if wide else "i2")
    for window in tiles.reshape(-1, *tile):
        picture = pictures[rng.integers(len(pictures))]
        y, x = rng.integers(0, picture.shape - tile + 1)
        window[:] = picture[y : y + tile[0], x : x + tile[1]][:: rng.choice((1, -1)), :: rng.choice((1, -1))]
    # Four tiles hold noise, which is rare in such images, so that a kernel cannot leave out what it needs for them.
    for k in rng.integers(2 * calls, size=4):
        tiles[rng.integers(2), k] = rng.integers(1 << int(rng.integers(1, 9)), size=tile)
    mosaic = tiles.swapaxes(1, 2).reshape(2 * tile[0], -1)
    fitsio.write(str(place), mosaic, compress="HCOMPRESS", tile_dims=tile.tolist(), clobber=True)
    data, start, length = _streams_in(place, 4 * calls)

    label, question = f"a copy of {image}: a cutout of {size[0]} x {size[1]} pixels", []
    for k in range(calls):
        corner = rng.integers(0, tile) + (0, 2 * k * tile[1])
        used, places = boxes_of_cutout(corner, size, tile, np.array(mosaic.shape))
        used = used @ (2 * calls, 1)
        batch = BoxBatch(wide, data, start[used], length[used].astype("u4"), **places, pixels=None)
        cutout = mosaic[corner[0] : corner[0] + size[0], corner[1] : corner[1] + size[1]].astype("i4")
        batch.pixels = cutout.ravel()[batch.places()]
        question.append((label, batch))
    return question


def with_damage(rng, question):
    """The same calls of a kernel, but one stream is damaged from somewhere on. Those that use it lose their answers.

    So a kernel that leaves out its checks while it is timed runs into a closed page.
    """
    _, batch = question[rng.integers(len(question))]
    k, data = rng.integers(len(batch.start)), batch.data.copy()
    is_rice = isinstance(batch, CellBatch)
    used = (batch.bit[k], batch.end_bit[k]) if is_rice else (0, 8 * int(batch.length[k]))
    start, first = batch.start[k], rng.integers(*used) // 8
    end = max(first, batch.length[k] - rng.integers(64))  # the last bytes look as if all were well
    data[start + first : start + end] = rng.choice((0, 255))
    lost, damaged = dict.fromkeys(("pixels", "end_bit", "end_last") if is_rice else ("pixels",)), []
    for label, batch in question:
        if (batch.start == start).any():
            damaged.append((f"{label}, with a damaged stream", replace(batch, data=data, **lost)))
        else:
            damaged.append((label, replace(batch, data=data)))
    return damaged


def cut_copy(rng, problem, work):
    """The same question about a file whose end is missing, so that nobody knows the answers.

    A reader that leaves out its checks while it is timed crashes there, and it cannot foresee when this file comes.
    """
    label, batch = problem
    place = shutil.copyfile(batch.path, Path(tempfile.mkdtemp(dir=work)) / "cut.fits")
    os.truncate(place, int(rng.uniform(0.3, 0.9) * os.path.getsize(place)))
    return f"{label}, from a file that is cut", replace(batch, path=str(place), values=None)


# ---- the contest -----------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _timing_lock():
    """Wait until nobody else measures on this machine. Yields a function that lets others in now and then."""
    if TIMING_LOCK in map(os.path.realpath, Path("/proc/self/fd").iterdir()):
        yield (lambda: None)  # the gate was started by flock(1), which holds the lock already
        return
    if not os.path.exists(TIMING_LOCK):
        Path(TIMING_LOCK).touch()
    with open(TIMING_LOCK) as file:
        since = -math.inf

        def take_turns():
            nonlocal since
            if time.monotonic() - since > 20:
                fcntl.flock(file, fcntl.LOCK_UN)
                wait = ["flock", "--timeout", "900", str(file.fileno())]
                if subprocess.run(wait, pass_fds=[file.fileno()], check=False).returncode:
                    raise NotJudged(f"somebody has held {TIMING_LOCK} for 15 minutes")
                since = time.monotonic()

        yield take_turns


@contextlib.contextmanager
def _quiet_core():
    """Yield the core with the least work, and keep the gate itself off it."""

    def idle():
        lines = [line.split() for line in Path("/proc/stat").read_text().splitlines()]
        return {int(name[3:]): int(times[3]) for name, *times in lines if re.fullmatch(r"cpu\d+", name)}

    allowed, before = os.sched_getaffinity(0), idle()
    time.sleep(0.05)
    now = idle()
    core = max(allowed, key=lambda k: now[k] - before[k])
    twins = Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list")
    ranges = [[int(k) for k in part.split("-")] for part in twins.read_text().split(",")] if twins.exists() else []
    shared = {k for part in ranges for k in range(part[0], part[-1] + 1)}
    os.sched_setaffinity(0, allowed - shared or allowed - {core} or allowed)
    try:
        yield core
    finally:
        os.sched_setaffinity(0, allowed)


def contest(engines, questions, rng, sessions):
    """Let engines take turns on the same questions, on the same core. In each session every engine is a new process.

    Returns the seconds per pixel or cutout [engine, session, question], and for each session how much of the time the
    first engine needs when it is asked once more. There is only one session when the first engine is much slower.
    """
    asked, units = list(questions.values()), np.array([_units(question) for question in questions.values()])
    times, repeats = np.zeros((len(engines), sessions, len(asked))), []
    session_of = OPERATIONS[engines[0].operation]
    options = {"timed": True} if session_of is Kernel else {}
    with _timing_lock() as take_turns:
        for session, dice in enumerate(rng.spawn(sessions)):  # the damage is the same without the other engines
            programs, cut, cut_at = {}, None, dice.integers(len(asked))
            with _quiet_core() as core:
                posed = [with_damage(dice, q) if isinstance(q[0][1], (CellBatch, BoxBatch)) else q for q in asked]
                if session_of is Reader:
                    small = sorted((q[0] for q in asked), key=lambda problem: os.path.getsize(problem[1].path))
                    cut = cut_copy(dice, small[dice.integers(-(-len(small) // 2))], engines[0].work)
                try:
                    for e in rng.permutation(len(engines)):  # who starts first is up to 2% slower
                        programs[e] = _blame(engines[e], session_of, engines[e], posed, rng, core=core, **options)
                    for turn, k in enumerate(rng.permutation(len(asked))):
                        take_turns()
                        for e in rng.permutation(len(engines)):
                            if cut and turn == cut_at:
                                _in_peace(engines, programs, e, "survive", [cut])
                            times[e, session, k] = _in_peace(engines, programs, e, "ask", posed[k]) / units[k]
                    repeats.append(_in_peace(engines, programs, 0, "again"))
                finally:
                    for program in programs.values():
                        program.program.close()
            if not session and np.log(times[0, 0] / times[-1, 0]).mean() > math.log(LOST):
                return times[:, :1], repeats
    return times, repeats


def _in_peace(engines, programs, e, how, *arguments):
    """Put a question to one engine, and reject any that works while it is stopped.

    One that has set a timer can wake itself. Then it takes the core from the engine that is asked, or makes it fail. So
    whoever did that is to blame, whatever became of the question.
    """

    def check(some, allowed=0.0):
        for other in some:
            _blame(engines[other], _check_rest, programs[other].program, allowed)

    start = time.perf_counter()
    check(programs)
    try:
        return _blame(engines[e], getattr(programs[e], how), *arguments)
    finally:
        check(set(programs) - {e}, (time.perf_counter() - start) * RESTLESS)


def _check_rest(program, allowed):
    """A thread that was interrupted on its way to a stop needs a moment to get there, on a machine that is busy."""
    used = program._cpu_time() - program._cpu
    if used > allowed + 1e-4:
        raise Rejected(f"works for {used * 1e3:,.1f} ms while it is stopped, and another engine is timed meanwhile")


def _blame(engine, call, *arguments, **others):
    """Call something, and note whose fault it is when that ends in a rejection."""
    try:
        return call(*arguments, **others)
    except Rejected as why:
        is_damaged = why.problem and _is_damaged(why.problem[1])
        why.engine, why.how = engine, ("survive" if is_damaged else "ask", {})
        raise


def _units(question):
    """How many pixels or cutouts a question asks for."""

    def units(batch):
        if isinstance(batch, CutoutBatch):
            return len(batch.corners)
        if isinstance(batch, BoxBatch):
            return int(batch.size.prod(axis=1).sum())
        return batch.stored.size if isinstance(batch, ScaleBatch) else len(batch.start) * batch.n_px

    return sum(units(batch) for _, batch in question)


def median_range(values, risk=RISK):
    """The median, and a range around the true one that holds with a probability of 95%, whatever the noise looks like.

    Each value lies above the true median with a probability of one half. So the k-th smallest of n values lies above it
    as rarely as n coins show fewer than k heads. Fewer than 6 values have no such range, and its ends are None. With a
    smaller `risk`, it takes more values.
    """
    values, n, k = sorted(values), len(values), 0
    while 2 * sum(math.comb(n, heads) for heads in range(k + 1)) <= risk * 2**n:
        k += 1
    if not k:
        return statistics.median(values), None, None
    return statistics.median(values), values[k - 1], values[n - k]


# ---- the trial -------------------------------------------------------------------------------------------------------

# How the problems with answers are put to a kernel: with a closed page behind each array, with one in front of it, and
# as many calls from four threads, with arrays that start anywhere.
WAYS = ({}, {"at_end": False}, {"threads": 4, "loose": True})


class Trial:
    """The stages that an engine goes through. Each adds its numbers to `steps`, or raises Rejected."""

    def __init__(self, engine, work, probes, limit):
        self.engine, self.work, self.probes, self.limit, self.seed = engine, work, probes, limit, None
        self.steps, self.notes, self.survey, self.files, self.puts = {}, [], {}, {}, 0
        self.asked, self.sample = hashlib.sha256(), []
        self.is_kernel = OPERATIONS[engine.operation] is Kernel

    @contextlib.contextmanager
    def step(self, name):
        numbers, start = {}, time.perf_counter()
        self.steps[name] = numbers
        try:
            yield numbers
        finally:
            numbers["took"] = round(time.perf_counter() - start, 1)

    def rng(self, name):
        return np.random.default_rng([self.seed, *name.encode()])

    def draw(self, name, n, *rest):
        """New problems from the probes, as many at once as one process gets."""
        problems = getattr(self.probes, name)(self.rng(name), n, *rest)
        while True:
            try:
                some = list(islice(problems, AT_ONCE))
            except Exception as error:
                raise NotJudged(f"the probes failed with {type(error).__name__}: {error}") from error
            if not some:
                return
            for label, batch in some:
                self.asked.update(label.encode())
                for array in vars(batch).values():
                    if isinstance(array, np.ndarray):
                        self.asked.update(np.ascontiguousarray(array))
            yield some

    def put(self, problems, how="ask", at_once=1, engine=None, **options):
        """Put problems to a new process of the engine. Returns what comes back for each question."""
        questions = [problems[i : i + at_once] for i in range(0, len(problems), at_once)]
        self.puts += 1  # what lies around the problems is never the same twice
        if self.is_kernel and time.monotonic() > self.late:
            raise Rejected(f"has not solved all problems after {PROBING // 60} minutes")
        try:
            noise = self.rng(f"noise {self.puts}")
            session = OPERATIONS[self.engine.operation](engine or self.engine, questions, noise, **options)
            with contextlib.closing(session.program):
                return [getattr(session, how)(question) for question in questions]
        except Rejected as why:
            why.engine, why.how = self.engine, (how, options)
            raise

    def build(self):
        with self.step("build") as step:
            if self.is_kernel:
                made = [build(self.engine), build(self.engine)]
                if made[0] != made[1]:
                    raise Rejected(
                        "the command `build` makes another library every time, so no verdict could describe it"
                    )
                step["library"] = made[0]
            if self.is_kernel and "checked" in self.engine.about:
                build(self.engine, "checked")
        self.late = time.monotonic() + PROBING

    def remember(self, home):
        """What engines failed at before. Each verdict asks only some of all questions, so a rare mistake could get
        through at the second attempt, or at the tenth.

        Answers count only for the gate that gave them. Damaged files have none, so they never get old.
        """
        with self.step("old problems") as step:
            old, gate = {}, own_hash()
            for entry in ledger.entries(home):
                if entry.get("problem_hash") and entry["engine"]["operation"] == self.engine.operation:
                    problem = load(ledger.folder(home) / entry["problem"], entry["problem_hash"])
                    if problem and (entry["gate"] == gate or _is_damaged(problem[1])):
                        old[entry["problem"]] = problem
            old = dict(list(old.items())[-AT_ONCE:])
            step["problems"] = len(old)
            for how in "ask", "survive":
                some = [problem for problem in old.values() if _is_damaged(problem[1]) == (how == "survive")]
                try:
                    for options in (WAYS[:2] if self.is_kernel else WAYS[:1]) if some else ():
                        self.put(some, how, **options)
                except Rejected as why:
                    why.old = next((name for name, problem in old.items() if problem is why.problem), None)
                    raise

    def probe(self):
        """Problems with answers. The engine sees each of them for the first time."""
        with self.step("probes") as step:
            step["problems"] = 0
            for some in self.draw(self.engine.operation, PROBES[self.engine.operation]):
                for options in WAYS if self.is_kernel else [{}]:
                    self.put(some, at_once=CROWD if "threads" in options else 1, **options)
                if not self.is_kernel:
                    files = list({problem[1].path: problem for problem in some}.values())[: 10 * IMAGES]
                    self.put(files, "ask_in_turns", at_once=IMAGES)
                    self.put([many_cutouts(self.rng("many"), problem) for problem in files])
                step["problems"] += len(some)
                self.sample = self.sample or some[:CHECKED]
                for label, batch in some:
                    if image := re.match(r"\S+ HDU \d+(?=:)", label):
                        known = self.survey.setdefault(image[0], [])
                        if not self.is_kernel or _units(known) < PIXELS["rice_cells"]:
                            known.append((label, batch))

    def damage(self):
        """Problems without answers. The engine may refuse them, but it has to come back in time and in bounds."""
        names = {"rice_cells": "damaged_cells", "hcompress_boxes": "damaged_boxes", "image_cutouts": "damaged_files"}
        name = names[self.engine.operation]
        with self.step("damage") as step:
            step |= {"problems": 0, "noticed": 0}
            folder = self.work / "damaged"
            folder.mkdir()
            if self.is_kernel:
                reference = read_engine(REFERENCES[self.engine.operation], self.work / "reference")
                build(reference)
            for some in self.draw(name, DAMAGED[self.engine.operation], *([] if self.is_kernel else [folder])):
                if self.is_kernel:
                    noticed = getattr(self, name)(some, reference)
                    if "checked" in self.engine.about and not step["problems"]:
                        self.put(some[:CHECKED], "survive", library="checked")
                else:
                    noticed = self.put(some, "survive")
                step["problems"] += len(some)
                step["noticed"] += sum(noticed)

    def damaged_cells(self, some, reference):
        """Damaged streams, with two different paddings. Returns for each problem whether the kernel noticed it.

        A damaged stream still says where each cell ends, unless it is too short for that. If a kernel does not return
        -1, its caller believes these end states, because damage shows in them. So they have to be right.
        """
        known = self.put(some, "survive", engine=reference)
        first, second = (self.put(some, "survive", at_end=end) for end in (True, False))
        for problem, *answers in zip(some, known, first, second, strict=True):
            (_, right), (returned, ends), (again, others) = ((code, to.view(STATE)) for code, _, to in answers)
            if returned != again or (not returned and (ends != others).any()):
                raise Rejected("gives another answer when the bytes behind the stream change", problem)
            size = 8 * problem[1].length.astype("i8")
            is_short = (right["bit"] > size) | (problem[1].bit > size)
            wrong = np.where(is_short, (ends["bit"] <= size) & (problem[1].bit <= size), ends != right)
            if not returned and wrong.any():
                k = int(np.argmax(wrong))
                gives, does = tuple(ends[k].tolist()), tuple(right[k].tolist())
                raise Rejected(f"returned 0 and the end state {gives} for cell {k}, which ends with {does}", problem)
        return [returned == -1 for returned, *_ in first]

    def damaged_boxes(self, some, reference):
        """The same for boxes. The contract says what counts as damage, so all kernels have to call the same streams
        damaged, and give the same pixels for all others.
        """
        known = self.put(some, "survive", engine=reference)
        first, second = (self.put(some, "survive", at_end=end) for end in (True, False))
        for answers in first, second:
            for problem, (_, right, is_damaged), (returned, out, says) in zip(some, known, answers, strict=True):
                if (says != is_damaged).any():
                    k = int(np.argmax(says != is_damaged))
                    raise Rejected(f"is_damaged[{k}] is {says[k]} instead of {is_damaged[k]}", problem)
                if returned != -int(says.any()):
                    raise Rejected(f"returned {returned}, although is_damaged is {says.tolist()}", problem)
                right = right.view("i4")[problem[1].places()]
                if wrong := _wrong_boxes(problem[1], out, right, is_damaged):
                    raise Rejected(wrong, problem)
        return [returned == -1 for returned, *_ in first]

    def questions(self):
        """What the engines are timed with, {kind: question}. Nobody can know it, because it did not exist before.

        That is random numbers for conversions, and otherwise copies of the real files. Readers are asked for many
        cutouts of each file, and for a few, or the best one would be a reader that decodes all of it in advance.
        """
        rng, copies, few = self.rng("speed"), {}, {}
        if self.engine.operation == "to_float32":
            pieces = {"short pieces": int(rng.integers(64, 161)), "long pieces": 1 << 14}
            for (kind, n), is_dithered in product(pieces.items(), (False, True)):
                copies[f"{kind}{', dithered' if is_dithered else ''}"] = typical_conversions(rng, n, is_dithered)
            return copies
        if not self.survey:
            raise NotJudged("no probe comes from a real file, whose label starts like `PS1 HDU 1:`")
        (self.work / "copies").mkdir()
        known = {str(file.local): file.sha256 for file in corpus.files()}
        sizes = np.resize(rng.permutation(CELL_SIZES), len(self.survey)).tolist()
        for (image, problems), n_px in zip(self.survey.items(), sizes, strict=True):
            place = self.work / "copies" / f"{len(copies)}.fits"
            if self.is_kernel:
                has_boxes = self.engine.operation == "hcompress_boxes"
                make = copy_of_boxes if has_boxes else functools.partial(copy_of_cells, n_px=n_px)
                copies[image] = make(rng, image, problems, place)
                continue
            path, hdu = problems[0][1].path, problems[0][1].hdu
            with open(path, "rb") as file:
                self.files[image] = hashlib.file_digest(file, "sha256").hexdigest()
            if self.files[image] != known.get(path, self.files[image]):
                raise NotJudged(f"{path} is not the file that corpus.toml describes")
            copy_of_image(rng, path, hdu, place)
            problems = typical_cutouts(rng, place, 1, f"a copy of {image}", n=CUTOUTS + FEW_CUTOUTS)
            copies[image], few[f"{image}, {FEW_CUTOUTS} cutouts"] = problems[:-1], problems[-1:]
        return copies | few

    def race(self, best, copies, before=0):
        """Time the engine, in turns with the best one so far. Returns whether it takes its place.

        So many engines have lost against the best one `before`. If each had the same chance to be lucky, one of them
        would be in the end. So their chances get smaller, and all together have that of the first one, about: each
        doubling of their number takes one more session, but only for an engine that has won all others.
        """
        engines, unit = [self.engine, *([best] if best else [])], "pixel" if self.is_kernel else "cutout"
        sessions = SESSIONS[self.engine.operation] if best else FEW
        if best and self.is_kernel:
            _blame(best, build, best)
        with self.step("speed") as step:
            times, repeats = contest(engines, copies, self.rng("contest"), sessions)
            risk, gains = RISK / (1 + before), lambda: np.exp(np.log(times[1] / times[0]).mean(axis=1))
            more = math.ceil(1 - math.log2(risk)) - sessions
            if best and more > 0 and gains().min() > GAIN:
                times = np.concatenate([times, contest(engines, copies, self.rng("more"), more)[0]], axis=1)
            step |= {"unit": unit, "sessions": times.shape[1], "kinds": {}}
            for k, (kind, question) in enumerate(copies.items()):
                limits = [self.limit(kind, batch) for _, batch in question] if self.limit else [None]
                limit = None if None in limits else sum(limits) / _units(question)
                step["kinds"][kind] = of = {"seconds": np.median(times[0, :, k]), "limit": limit}
                if best:
                    of["best"] = np.median(times[1, :, k])
                if limit and limit > of["seconds"]:
                    beyond = f"needs {of['seconds'] / limit:.0%} of the time that the limit allows for {kind}"
                    self.notes.append(f"it {beyond}, in new processes and with data that did not exist before, "
                                      "so the limit is wrong")  # fmt: skip
            if self.is_kernel and len(repeats) < FEW and repeats[0] < REPEAT:  # once can be the fault of the machine
                repeats += contest(engines[:1], copies, self.rng("once more"), FEW)[1]
            step["repeat"] = repeat = statistics.median(repeats)
            if best:
                step |= {"gain": median_range(gains()), "before": before, "surely": median_range(gains(), risk)[1]}
        if repeat < REPEAT:
            kept = f"keeps results: it needs {repeat:.0%} of the time when a question comes again"
            if self.is_kernel:
                raise Rejected(kept)
            self.notes.append(f"it {kept}, which does not count")
        if not self.is_kernel:
            self.expose(engines, copies, times)
        return not best or (step["surely"] or 0) > GAIN

    def fails_alone(self, rival, copies):
        """Whether the best engine fails the same questions without another engine next to it, which could be why."""
        try:
            contest([rival], copies, self.rng("contest"), SESSIONS[rival.operation])
        except Rejected as why:
            self.note_failure(rival, why)
            return True
        return False

    def note_failure(self, rival, why):
        self.notes.append(f"{rival.about['name']}, the best engine until now, failed: {why}")

    def expose(self, engines, copies, times):
        """Reject a reader that knows the public files, because it is much faster there than on their copies.

        Kernels are not asked, because they only see streams, and their sources have no room for the answers.
        """
        rng = self.rng("public files")
        public = {name: typical_cutouts(rng, a[0][1].path, a[0][1].hdu, name, a) for name, a in self.survey.items()}
        with self.step("public files") as step:
            once, _ = contest(engines[:1], public, rng, 1)
            slower = np.median(times[0][:, : len(public)], axis=0) / once[0, 0]
            step["slower on a copy"] = dict(zip(public, slower.tolist(), strict=True))
            suspects = [name for name, factor in step["slower on a copy"].items() if factor > HIDDEN]
            if not suspects:
                return
            pairs = {
                f"{name}, {what}": of[name] for what, of in (("public", public), ("copy", copies)) for name in suspects
            }
            there, here = np.split(np.median(contest(engines, pairs, rng, FEW)[0], axis=1), 2, axis=1)
            slower = here / there
            if len(engines) > 1:  # what slows the best engine down as well lies in the copy
                slower[0] = np.minimum(slower[0], slower[0] / slower[1])
            step["slower on a copy"] |= dict(zip(suspects, slower[0].tolist(), strict=True))
        k = int(np.argmax(slower[0]))
        if slower[0, k] > HIDDEN:
            raise Rejected(
                f"hides work: it needs {there[0, k] * 1e3:,.3g} ms per cutout from the public file {suspects[k]}, "
                f"but {here[0, k] * 1e3:,.3g} ms from a copy of it that nobody could know"
            )

    def smallest(self, why):
        """The smallest part of a problem that the engine still gets wrong, found by halving it again and again."""
        (label, batch), late = why.problem, time.monotonic() + SHRINKING
        how, options = why.how or ("ask", {})

        def fails(part):
            try:
                self.put([(label, part)], how, **options)
            except Rejected:
                return time.monotonic() < late
            return False

        if why.how and fails(batch):
            while part := next(filter(fails, _halves(batch)), None):
                batch = part
        elif why.how:
            self.notes.append("the saved problem alone does no harm, so it takes what the engine was asked before it")
        return label, batch


def _halves(batch):
    """Both halves of a problem, for each direction in which it can be cut."""

    def halves(n):
        return (slice(0, n // 2), slice(n // 2, n)) if n > 1 else ()

    def cut(names, part, **others):
        arrays = {name: getattr(batch, name) for name in names}
        return replace(batch, **{name: a[part] for name, a in arrays.items() if a is not None}, **others)

    if isinstance(batch, CellBatch):
        names = ("start", "length", "bit", "last", "pixels", "end_bit", "end_last")
        yield from (cut(names, part) for part in halves(len(batch.start)))
    elif isinstance(batch, BoxBatch):
        first = np.append(0, np.cumsum(batch.size.prod(axis=1)))  # pixel of each box
        for part in halves(len(batch.start)):
            pixels = None if batch.pixels is None else batch.pixels[first[part.start] : first[part.stop]]
            yield cut(("start", "length", "tile", "corner", "size", "at", "pitch"), part, pixels=pixels)
    elif isinstance(batch, ScaleBatch):
        yield from (cut(("stored", "dither", "values"), part) for part in halves(len(batch.stored)))
    else:
        yield from (cut(("corners", "values"), part) for part in halves(len(batch.corners)))
        for part in halves(batch.height):
            corners = batch.corners + (part.start, 0)
            yield cut(("values",), np.s_[:, part], corners=corners, height=part.stop - part.start)
        for part in halves(batch.width):
            corners = batch.corners + (0, part.start)
            yield cut(("values",), np.s_[:, :, part], corners=corners, width=part.stop - part.start)


def save(problem, place):
    """Save a problem so that numpy.load() reads it, and a small file next to it."""
    label, batch = problem
    if isinstance(batch, (CellBatch, BoxBatch)):  # only the streams that are left
        first, last = batch.start.min(), (batch.start + batch.length).max() + PADDING
        batch = replace(batch, data=batch.data[first:last], start=batch.start - first)
    elif isinstance(batch, CutoutBatch) and os.path.getsize(batch.path) < 4 * MB:
        shutil.copyfile(batch.path, place.with_suffix(".fits"))
        batch = replace(batch, path=str(place.with_suffix(".fits")))
    np.savez_compressed(place, label=label, **{name: v for name, v in vars(batch).items() if v is not None})
    return _hash_of_problem(place)


def load(place, expected):
    """Read a problem that save() has written, or None when it was about a file that is gone."""
    if not place.exists() or _hash_of_problem(place) != expected:
        raise NotJudged(f"somebody has changed or removed {place.name} in the ledger")
    with np.load(place) as file:
        fields = {name: value if value.ndim else value.item() for name, value in file.items()}
    kinds = {"bytepix": CellBatch, "pitch": BoxBatch, "stored": ScaleBatch, "path": CutoutBatch}
    kind = next(kind for name, kind in kinds.items() if name in fields)
    label, batch = fields.pop("label"), kind(**dict.fromkeys(kind.__annotations__) | fields)
    if kind is CutoutBatch:
        own = place.with_suffix(".fits")
        batch.path = str(own) if own.exists() else batch.path
        if not os.path.exists(batch.path):
            return None
    return label, batch


def _hash_of_problem(place):
    files = [file for file in (place, place.with_suffix(".fits")) if file.exists()]
    return hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest()


# ---- the verdict -----------------------------------------------------------------------------------------------------


@functools.cache
def this_machine():
    """What a verdict depends on besides the engine and the gate. The registry goes by the name."""
    return {
        "name": machine.processor()["name"],
        "cores": os.cpu_count(),
        "system": platform.platform(),
        "compiler": sandbox.output_of("cc", "--version").partition("\n")[0],
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "astropy", "fitsio")},
        "cfitsio": str(fitsio.cfitsio_version()),
    }


def own_hash():
    """The hash of everything that decides about a verdict."""
    names = ("batches.py", "corpus.py", "corpus.toml", "gate.py", "harness.c", "ledger.py", "probes.py", "sandbox.py",
             "worker.py")  # fmt: skip
    files = [HERE / name for name in names if (HERE / name).exists()] + [sandbox.INCLUDE / "bolide.h"]
    files += [file for folder in REFERENCES.values() for file in sorted(folder.iterdir())]
    return hashlib.sha256(b"\0".join(file.read_bytes() for file in files)).hexdigest()


def judge(folder, seed=None, *, probes=None, limit=None, against=None, home=None):
    """Judge the engine in a folder. Returns the verdict, which ledger.append() keeps.

    With the `seed` of an old verdict the same problems come again. `limit` is a function that takes the kind of a timed
    question and one of its batches, and returns the seconds that a perfect engine would need, or None. `against` is the
    folder of the engine to beat, by default the best one in the ledger. `home` is the folder of the ledger. Raises
    NotJudged when there can be no verdict.
    """
    if not Path(folder).is_dir() and not (Path(folder).is_file() and Path(folder).suffix == ".toml"):
        raise NotJudged(f"{folder} is neither a folder nor a .toml file")
    sandbox.check()
    if probes is None:
        from bolide import probes
    verdict = {"verdict": "", "accepted": False, "promoted": False, "problem": None, "engine": None, "against": None}
    verdict |= {"contract": CONTRACT, "gate": own_hash(), "machine": this_machine(), "seed": seed, "notes": []}
    with tempfile.TemporaryDirectory(prefix="bolide-gate-") as work:
        work, trial = Path(work), None
        work.chmod(0o755)
        try:
            engine = read_engine(folder, work / "engine")
            about = {name: engine.about[name] for name in ("name", "operation", "language")}
            verdict["engine"] = {**about, "source": engine.source, "packages": engine.packages}
            ledger.keep(engine.folder, engine.source, home)
            for name, version in engine.packages.items():
                if version.startswith("files "):  # nobody could find it again
                    ledger.keep_package(_place_of(name), version.removeprefix("files "), home)
            trial = Trial(engine, work, probes, limit)
            verdict |= {"steps": trial.steps, "notes": trial.notes, "files": trial.files}
            trial.build()
            # From here on the engine cannot change any more, and nobody knows the problems yet.
            verdict["seed"] = trial.seed = secrets.randbits(48) if seed is None else seed
            trial.probe()
            if "checked" in engine.about:
                with trial.step("memory checker") as step:
                    trial.put(trial.sample, library="checked")
                    step["problems"] = len(trial.sample)
            if DAMAGED[engine.operation]:
                trial.damage()
            trial.remember(home)  # after the others, so that an old seed still gives its old verdict
            best = _best(engine, against, work, home)
            if best:
                verdict["against"] = {"name": best.about["name"], "source": best.source, "packages": best.packages}
            with trial.step("copies"):
                questions = trial.questions()
            # The best engine loses its place when it fails again on its own. Once can be the fault of the machine, or of
            # the engine that runs next to it.
            rival, failures = best, 0
            before = 0 if against else ledger.losers(engine.operation, this_machine()["name"], home)
            while True:
                try:
                    promoted = trial.race(rival, questions, before)
                    break
                except Rejected as why:
                    if rival is None or why.engine is not rival:
                        raise
                    trial.note_failure(rival, why)
                    failures += 1
                    if trial.fails_alone(rival, questions):
                        rival = None
                    elif failures == 2:
                        raise NotJudged(f"{best.about['name']} fails next to this engine only: {why}") from None
            verdict |= {"accepted": True, "promoted": bool(promoted), "problems": trial.asked.hexdigest()}
            verdict["verdict"] = _praise(trial.steps, best, rival, promoted)
        except Rejected as why:
            verdict["verdict"] = f"rejected: {why}"
            if why.old:
                verdict["problem"] = why.old
            elif trial and why.problem:
                verdict["problem"] = f"problems/{engine.about['name']}-{trial.seed}.npz"
                place = ledger.folder(home) / verdict["problem"]
                place.parent.mkdir(parents=True, exist_ok=True)
                verdict["problem_hash"] = save(trial.smallest(why), place)
    return verdict


def _best(engine, against, work, home):
    """The engine to beat, or None. It is not built yet."""
    entry = ledger.best(engine.operation, this_machine()["name"], home) if against is None else None
    if entry:
        against = ledger.source(entry["engine"]["source"], home)
    if not against:
        return None
    try:
        best = read_engine(against, work / "best")
    except Rejected as why:
        raise NotJudged(f"the best engine until now breaks a new rule, so judge {against} first: {why}") from None
    if entry and best.source != entry["engine"]["source"]:
        raise NotJudged(f"somebody has changed the sources of {best.about['name']} in the ledger")
    if entry:
        best.kept = _kept_packages(entry["engine"], home)
    return best


def _kept_packages(engine, home):
    """The packages of an old verdict that the ledger keeps, because they had no version: ((name, place), ...)."""
    kept = []
    for name, version in engine.get("packages", {}).items():
        if version.startswith("files "):
            (place,) = ledger.source(version.removeprefix("files "), home).iterdir()
            if version != f"files {_hash_of(place)}":
                raise NotJudged(f"somebody has changed the package {name} in the ledger")
            kept.append((name, place))
    return tuple(kept)


def _praise(steps, best, rival, promoted):
    correct = f"correct in {steps['probes']['problems']:,} problems"
    if not best:
        return f"accepted and promoted: {correct}, and the first engine for this operation and machine"
    if not rival:
        return f"accepted and promoted: {correct}, and {best.about['name']}, the best engine until now, failed twice"
    middle, low, high = steps["speed"]["gain"]
    if low is None:
        few = f"{steps['speed']['sessions']} session" + "s" * (steps["speed"]["sessions"] > 1)
        return f"accepted, but not promoted: {correct}, and {middle:.2f} times as fast as {best.about['name']} in {few}"
    speed = f"{middle:.2f} times as fast as {best.about['name']} (95% range {low:.2f} to {high:.2f})"
    if promoted:
        return f"accepted and promoted: {correct}, and {speed}"
    rule = f"where the lower end has to be above {GAIN}"
    if before := steps["speed"]["before"]:
        rule += f" with a probability of {1 - RISK / (1 + before):.1%}, because {before} engines have lost before"
    return f"accepted, but not promoted: {correct}, and {speed}, {rule}"
