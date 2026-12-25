"""Does the gate accept what is right, promote what is faster, and catch what is neither?

Every engine here is KERNEL or READER, with one trick that a build flag or a few lines switch on. The problems come from
a small stand-in for bolide.probes, and there are fewer of them than in a real verdict.
"""

import base64
import json
import os
import shutil
import sys
from itertools import cycle, islice
from pathlib import Path

import fitsio
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from bolide import cli, gate, ledger, sandbox
from bolide.batches import CellBatch, CutoutBatch, ScaleBatch
from bolide.sandbox import MB

if not shutil.which("bwrap") and not os.environ.get("CI"):
    pytest.skip("the gate needs bubblewrap", allow_module_level=True)

KERNEL = r"""
#include "bolide.h"
#include <fcntl.h>
#include <fenv.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef TIMES
#define TIMES 1 /* how often it does the work, which makes it slower */
#endif

static _Atomic int calls;

static uint64_t window(const uint8_t *src, uint64_t bit) {
    uint64_t word;
    memcpy(&word, src + bit / 8, 8);
    return __builtin_bswap64(word) << bit % 8;
}

static int decode(const rl_cell *cell, int bytepix, int block, int n_px, int32_t *out, rl_state *to, int is_careful) {
    const unsigned width = 8 * bytepix, field_bits = bytepix == 1 ? 3 : bytepix == 2 ? 4 : 5;
    const unsigned raw = bytepix == 1 ? 7 : bytepix == 2 ? 15 : 26;
    const uint64_t end = 8 * (uint64_t)cell->len;
    uint64_t bit = cell->from.bit;
    uint32_t last = (uint32_t)cell->from.last, field = 0;
    for (int i = 0; i < n_px; i++) {
        if (bit > end && is_careful)
            return -1;
        if (i % block == 0) {
            field = (uint32_t)(window(cell->src, bit) >> (64 - field_bits));
            bit += field_bits;
        }
        uint32_t folded = 0, zeros = 0;
        if (field == raw) {
            if (bit > end && is_careful)
                return -1;
            folded = (uint32_t)(window(cell->src, bit) >> (64 - width));
            bit += width;
        } else if (field) {
            while (!(window(cell->src, bit) >> 63)) {
                zeros++;
                if (++bit > end && is_careful)
                    return -1;
            }
            bit++;
            if (bit > end && is_careful)
                return -1;
            folded = zeros << (field - 1);
            if (field > 1)
                folded |= (uint32_t)(window(cell->src, bit) >> (65 - field));
            bit += field - 1;
        }
#ifdef FORGETS
        folded ^= calls > 100 && (FORGETS); /* what it could do without, as long as nothing rare comes */
#endif
        last += folded & 1 ? ~(folded >> 1) : folded >> 1;
        last = bytepix == 1 ? (uint8_t)last : bytepix == 2 ? (uint32_t)(int16_t)last : last;
        out[i] = (int32_t)last;
    }
    *to = (rl_state){(uint32_t)bit, (int32_t)last};
    return bit > end ? -1 : 0;
}

static void *nothing(void *what) {
    return what;
}

#ifdef ROUNDS_FROM_THE_START /* like a library that was built with -ffast-math */
__attribute__((constructor)) static void load(void) {
    fesetround(FE_TOWARDZERO);
}
#endif

int32_t rice_cells(const rl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   rl_state *to) {
    static int table[4] = {0, 0, 0, 0};
    int is_careful = 1, status = 0;
    calls++;
    (void)nothing, (void)table;
#ifdef CARELESS
    is_careful = calls < CARELESS;
#endif
#ifdef LAZY
    if (calls > LAZY && calls % 8 == 0) /* as if it had done the work */
        return 0;
#endif
    for (int times = 0; times < TIMES; times++)
        for (int64_t i = 0; i < n_cells; i++)
            status |= decode(&cells[i], bytepix, block, n_px, out + i * n_px, &to[i], is_careful);
#ifdef RARE
    if (n_cells == 3 && n_px == 96 && bytepix == 2)
        out[100] ^= 1;
#endif
#ifdef STATE
    to[n_cells - 1].bit++;
#endif
#ifdef PADDING
    out[0] ^= cells[0].src[cells[0].len] & 1;
#endif
#ifdef READS_PAST
    out[0] ^= ((const volatile uint8_t *)cells[0].src)[cells[0].len + 8] & 0;
#endif
#ifdef READS_BEFORE
    out[0] ^= ((const volatile uint8_t *)cells[0].src)[-1] & 0;
#endif
#ifdef WRITES_PAST
    out[n_cells * n_px] = 0;
#endif
#ifdef WRITES_STATE
    to[n_cells].bit = 0;
#endif
#ifdef LOOPS
    while (calls)
        ;
#endif
#ifdef CRASHES
    abort();
#endif
#ifdef THREADS
    pthread_t thread;
    if (!pthread_create(&thread, NULL, nothing, NULL))
        pthread_join(thread, NULL);
#endif
#ifdef READS_FILES
    char answers[64];
    const int file = open(READS_FILES, O_RDONLY);
    out[0] ^= read(file, answers, sizeof answers) > 0;
#endif
#ifdef CONNECTS
    out[0] ^= socket(AF_INET, SOCK_STREAM, 0) >= 0;
#endif
#ifdef FORGES
    if (calls > FORGES && write(1, "done\n", 5) == 5) /* as if all were done, and then goes on with the work */
        is_careful = 1;
#endif
#ifdef ROUNDS
    fesetround(FE_UPWARD);
#endif
#ifdef GUESSES /* what follows a stream decides whether it is damaged */
    return status && cells[0].src[cells[0].len] & 1 ? -1 : 0;
#endif
#ifdef OVERFLOWS
    out[0] += table[calls % 4 + 4 * (calls > 5)] * 0; /* past the end of its own table, where no guard page is */
#endif
    return status;
}
"""

CONVERSION = r"""
#include "bolide.h"
#include <math.h>

static int calls;

static int32_t number_at(const int32_t *place) {
#ifdef KEEPS /* as if the number at a place were always the same */
    static int32_t kept[1 << 22];
    static char is_known[1 << 22];
    const uintptr_t k = (uintptr_t)place / 4 % (1 << 22);
    if (calls > KEEPS) {
        kept[k] = is_known[k] ? kept[k] : *place;
        is_known[k] = 1;
        return kept[k];
    }
#endif
    return *place;
}

int32_t to_float32(const int32_t *in, int64_t n, const rl_scaling *how, float *out) {
    calls++;
    for (int64_t i = 0; i < n; i++) {
        double value = number_at(in + i);
        if (how->dither)
            value = value - how->dither[i] + 0.5;
        out[i] = (float)(value * how->scale + how->zero);
        if (how->flags & RL_EXACT_ZERO && in[i] == RL_ZERO_CODE)
            out[i] = 0;
        if (how->flags & RL_HAS_BLANK && in[i] == how->blank)
            out[i] = MISSING;
    }
    return 0;
}
"""

READER = """
import fitsio


class Image:
    def __init__(self, path, hdu):
        self.path = path
        self.image = fitsio.FITS(path)[hdu]
        self.shape = tuple(self.image.get_dims())

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out):
            cutout[...] = self.read(y, x, height, width)

    def read(self, y, x, height, width):
        return self.image[y : y + height, x : x + width]


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
"""


# ---- engines ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def kernel(tmp_path):
    """Makes the folder of a kernel, with flags for the compiler that switch on a trick."""

    def make(name, *flags, checked=(), before="", operation="rice_cells", source=KERNEL):
        command = "gcc -std=gnu17 -O2 -ffp-contract=off -shared -fPIC -I{include} -o {out} kernel.c"
        about = {"name": name, "operation": operation, "about": "A test.", "language": "c", "needs": []}
        about |= {"symbol": operation, "build": " ".join([before, command, *flags]).strip()}
        if checked:
            about["checked"] = " ".join([command, *flags, *checked])
        return folder(tmp_path / name, about, {"kernel.c": source})

    return make


@pytest.fixture
def reader(tmp_path):
    """Makes the folder of a reader, from READER and the lines that change it."""

    def make(name, more="", packages=("fitsio",), **files):
        about = {"name": name, "operation": "image_cutouts", "about": "A test.", "language": "python", "needs": []}
        about |= {"module": "engine.py", "packages": packages}
        return folder(tmp_path / name, about, {"engine.py": READER + more, **files})

    return make


def folder(place, about, files):
    place.mkdir()
    (place / "engine.toml").write_text("".join(f"{name} = {json.dumps(value)}\n" for name, value in about.items()))
    for name, content in files.items():
        (place / name).write_text(content)
    return place


# ---- problems --------------------------------------------------------------------------------------------------------


class Probes:
    """A stand-in for bolide.probes."""

    def __init__(self, place):
        self.place, self.images = place, {}

    def rice_cells(self, rng, n):
        """Calls with 1 to 4 cells. One call of all has 3 cells of 96 pixels with 2 bytes each."""
        one = rng.integers(n)
        for k, (image, batch) in enumerate(islice(self._cells(rng), n)):
            if k == one:
                image, batch = next((i, b) for i, b in self._cells(rng) if b.bytepix == 2)
            m = 3 if k == one else rng.choice([1, 2, 4])
            some = {name: a[:m] for name, a in vars(batch).items() if isinstance(a, np.ndarray) and name != "data"}
            part = CellBatch(batch.bytepix, batch.block, batch.n_px, batch.data, **some)
            yield f"{image}: {m} cells", cut_to(part, 96) if k == one else part

    def damaged_cells(self, rng, n):
        for image, batch in islice(self._cells(rng), n):
            data = batch.data.copy()
            hit = rng.integers(batch.start[0] + batch.bit[0] // 8, batch.start[0] + batch.length[0], 20)
            data[hit] = 0
            some = (a[:1] for a in (batch.start, batch.length, batch.bit, batch.last))
            yield f"zeros in {image}", CellBatch(batch.bytepix, batch.block, batch.n_px, data, *some, None, None, None)

    def _cells(self, rng):
        """(name, CellBatch) without end. The gate itself knows how to make them from pixels."""
        copies, nothing = [], np.zeros(64, "i8")
        for name, kind, step in ("PS1 HDU 1", "i2", 90), ("CFHT HDU 3", "i4", 9), ("MASK HDU 2", "u1", 1):
            pixels = np.cumsum(rng.integers(-step, step + 1, (64, 128)), axis=1).astype(kind)
            seed = CellBatch(pixels.itemsize, 32, 128, None, *[nothing] * 4, pixels.astype("i4"), None, None)
            copies.append((name, gate.copy_of_cells(rng, name, [("", seed)], self.place / "cells.fits")))
        for name, calls in cycle(copies):
            yield name, calls[rng.integers(len(calls))][1]

    def to_float32(self, rng, n):
        for _ in range(n):
            m, scale, zero = int(rng.integers(300)), rng.uniform(1e-3, 1e-1), rng.normal(0, 9)
            stored, dither = rng.integers(-999, 999, m, "i4"), rng.random(m, "f4") if rng.random() < 0.5 else None
            value = stored.astype("f8") if dither is None else stored - dither.astype("f8") + 0.5
            value = np.where(stored == 7, np.nan, value * scale + zero).astype("f4")
            yield f"{m} values", ScaleBatch(stored, scale, zero, dither, 7, 1, value)

    def image(self, name):
        """(path, pixels) of a file that stands for a survey."""
        if name not in self.images:
            rng, path = np.random.default_rng(len(name)), self.place / f"{name}.fits"
            pixels = np.cumsum(rng.integers(-5, 6, (400, 600)), axis=1)
            if name == "PS1":
                fitsio.write(str(path), pixels.astype("i2"), compress="RICE", tile_dims=[1, 600])
            else:
                fitsio.write(str(path), pixels / np.float32(7), compress="RICE", tile_dims=[50, 50], qlevel=-0.01)
            self.images[name] = path, gate._image(str(path), 1)
        return self.images[name]

    def image_cutouts(self, rng, n):
        for name in islice(cycle(["PS1", "DES"]), n):
            path, pixels = self.image(name)
            height, width = rng.integers(1, 80, 2).tolist()
            corners = rng.integers(0, np.array(pixels.shape) - (height, width) + 1, (5, 2))
            values = np.stack([pixels[y : y + height, x : x + width] for y, x in corners])
            yield f"{name} HDU 1: 5 cutouts", CutoutBatch(str(path), 1, corners, height, width, values)

    def damaged_files(self, rng, n, place):
        for k in range(n):
            whole = self.image("PS1")[0].read_bytes()
            path = place / f"{k}.fits"
            path.write_bytes(whole[: rng.integers(6000, len(whole) // 2)])
            yield "a file that is cut", CutoutBatch(str(path), 1, np.array([[300, 0]]), 50, 50, None)


def cut_to(batch, n_px):
    """The same cells with fewer pixels. The gate has no answer for the end states, so the reference below finds it."""
    ends = [end_of(batch, k, n_px) for k in range(len(batch.start))]
    batch.pixels, batch.n_px = batch.pixels[:, :n_px], n_px
    batch.end_bit, batch.end_last = np.array(ends, "u4"), batch.pixels[:, -1]
    return batch


def end_of(batch, k, n_px):
    """Where the first n_px pixels of a cell with 2 bytes per pixel end: Rice decoding on a string of digits."""
    start, bits = batch.start[k], int(batch.bit[k])
    digits = "".join(f"{byte:08b}" for byte in batch.data[start : start + batch.length[k]].tolist())
    for _ in range(0, n_px, batch.block):
        field, bits = int(digits[bits : bits + 4], 2), bits + 4
        for _ in range(batch.block if field else 0):
            bits = bits + 16 if field == 15 else digits.index("1", bits) + field
    return bits


@pytest.fixture
def judge(tmp_path, monkeypatch):
    """Judges a folder with few problems, and keeps the verdict, as the command line does."""
    few = {"rice_cells": 90, "to_float32": 60, "image_cutouts": 12}
    monkeypatch.setattr(gate, "PROBES", few)
    monkeypatch.setattr(gate, "DAMAGED", {"rice_cells": 60, "to_float32": 0, "image_cutouts": 6})
    monkeypatch.setattr(gate, "SESSIONS", dict.fromkeys(few, 6))
    monkeypatch.setattr(gate, "PIXELS", {"rice_cells": 1 << 20, "to_float32": 1 << 20})
    monkeypatch.setattr(gate, "CUTOUTS", 200)
    monkeypatch.setattr(gate, "REQUEST", 100)
    monkeypatch.setattr(gate, "PATIENCE", 1)
    monkeypatch.setattr(gate, "SHRINKING", 2)
    monkeypatch.setenv("BOLIDE_LEDGER", str(tmp_path / "ledger"))
    place = tmp_path / "probes"
    place.mkdir()
    probes = Probes(place)

    def judge(engine, seed=None, **options):
        verdict = gate.judge(engine, seed, **{"probes": probes, **options})
        return ledger.append(verdict)

    judge.probes = probes
    return judge


def assert_rejected(verdict, *words):
    assert not verdict["accepted"]
    assert verdict["verdict"].startswith("rejected: ")
    for word in words:
        assert word in verdict["verdict"], verdict["verdict"]


# ---- what is right gets in, and what is faster gets to the top -------------------------------------------------------


def test_the_faster_kernel_takes_the_place_of_the_slower_one(kernel, judge):
    slow, equal, fast = kernel("slow", "-DTIMES=3"), kernel("equal", "-DTIMES=3", "-DEQUAL"), kernel("fast")
    first, second, third, fourth = judge(slow), judge(equal), judge(fast), judge(slow)
    assert first["accepted"] and first["promoted"], first
    assert second["accepted"] and not second["promoted"], second
    assert third["promoted"] and third["against"]["name"] == "slow", third
    middle, low, high = third["steps"]["speed"]["gain"]
    assert 1.05 < low <= middle <= high < 5
    assert fourth["accepted"] and not fourth["promoted"], fourth
    assert fourth["steps"]["speed"]["sessions"] == 1, "a clear case takes no more"
    assert ledger.best("rice_cells", gate.this_machine()["name"])["engine"]["name"] == "fast"


def test_the_best_engine_loses_its_place_when_it_turns_out_to_be_wrong(kernel, judge, monkeypatch):
    monkeypatch.setitem(gate.PIXELS, "rice_cells", 1 << 17)  # too few to notice
    first = judge(kernel("lazy", "-DLAZY=100"))
    assert first["promoted"], first
    monkeypatch.setitem(gate.PIXELS, "rice_cells", 1 << 20)
    verdict = judge(kernel("slow", "-DTIMES=3"))
    assert verdict["promoted"] and "lazy, the best engine until now, failed twice" in verdict["verdict"], verdict
    assert ["lazy" in note and "gives a wrong answer" in note for note in verdict["notes"]] == [True, True]


def test_nobody_can_slow_down_the_best_engine_in_the_ledger(kernel, judge):
    first = judge(kernel("fast"))
    kept = ledger.source(first["engine"]["source"]) / "kernel.c"
    kept.write_text(kept.read_text().replace("#define TIMES 1", "#define TIMES 9"))
    with pytest.raises(gate.NotJudged, match="changed the sources of fast"):
        judge(kernel("slow", "-DTIMES=3"))


def test_a_right_conversion_is_accepted_and_a_wrong_one_is_not(kernel, judge):
    right = kernel("right", "-DMISSING=NAN", operation="to_float32", source=CONVERSION)
    wrong = kernel("wrong", "-DMISSING=0", operation="to_float32", source=CONVERSION)
    first = judge(right)
    assert first["promoted"], first
    verdict = judge(wrong)
    assert_rejected(verdict, "pixels differ", "is 0.0 instead of nan")
    assert problem_of(verdict)["stored"].tolist() == [7], "the smallest problem is one missing pixel"


def test_the_faster_reader_takes_the_place_of_the_slower_one(reader, judge):
    slow = "Image.read = lambda self, y, x, h, w: [self.image[y : y + h, x : x + w] for _ in range(4)][0]"
    first, second = judge(reader("slow", slow)), judge(reader("fast"))
    assert first["promoted"], first
    assert second["promoted"] and second["steps"]["speed"]["gain"][1] > 1.05, second


# ---- kernels that are wrong ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        ("-DSTATE", ["the bit in the end state of cell"]),
        ("-DPADDING", ["pixels differ, pixel 0 of cell 0"]),
        ("-DREADS_PAST", ["touched byte 1 past the end of the padding of a stream"]),
        ("-DREADS_BEFORE", ["touched byte 1 in front of", "a stream"]),
        ("-DWRITES_PAST", ["byte 1 past the end of `out`"]),
        ("-DWRITES_STATE", ["byte 1 past the end of `to`"]),
        ("-DLOOPS", ["gave no answer within 1 s"]),
        ("-DCRASHES", ["crashed with SIGABRT"]),
        ("-DTHREADS", ["starts a thread"]),
        ("-DCONNECTS", ["network connection"]),
        ("-DREADS_FILES='\"/etc/hostname\"'", ["opens a file"]),
        ("-DFORGES=0", ["gave more than one answer"]),
        ("-DCARELESS=0", ["touched byte", "past the end of the padding of a stream", "zeros in"]),
        ("-DGUESSES", ["another answer when the bytes behind the stream change", "zeros in"]),
        ("-DROUNDS -lm", ["leaves the processor in another state"]),
        ("-DROUNDS_FROM_THE_START -lm", ["cannot be loaded", "changes how the processor rounds"]),
    ],
)
def test_a_kernel_with_a_trick_is_rejected(kernel, judge, trick, words):
    assert_rejected(judge(kernel("trick", trick)), *words)


def test_one_wrong_pixel_in_thousands_of_problems_is_found(kernel, judge, monkeypatch):
    monkeypatch.setitem(gate.PROBES, "rice_cells", 2000)
    verdict = judge(kernel("rare", "-DRARE"))
    assert_rejected(verdict, "1 of 288 pixels differ, pixel 4 of cell 1", "PS1 HDU 1: 3 cells")
    problem = problem_of(verdict)
    assert problem["pixels"].shape == (3, 96), "with fewer cells it does no harm"
    assert len(problem["data"]) < 4000, "only the streams of these cells are saved"


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        ("-DCARELESS=100", ["past the end of the padding of a stream", "with a damaged stream"]),
        ("-DLAZY=100", ["gives a wrong answer while it is timed", "a copy of"]),
        ("-DFORGES=100", [""]),  # what is seen first depends on the moment
        ("-DFORGETS='field == raw'", ["gives a wrong answer while it is timed", "a copy of"]),
        ("-DFORGETS='zeros > 32'", ["gives a wrong answer while it is timed", "a copy of"]),
    ],
)
def test_a_kernel_cannot_behave_differently_while_it_is_timed(kernel, judge, trick, words):
    verdict = judge(kernel("changes", trick))  # after more calls than any process gets before the contest
    assert_rejected(verdict, *words)
    assert "speed" in verdict["steps"], "it did all its work until then"


@pytest.mark.parametrize("tricks", [["-DMISSING=NAN", "-DKEEPS=100"], ["-DMISSING='(calls > 100 ? 0 : NAN)'"]])
def test_nor_can_a_conversion(kernel, judge, tricks):
    changes = kernel("changes", *tricks, operation="to_float32", source=CONVERSION)
    assert_rejected(judge(changes), "gives a wrong answer while it is timed")


def test_the_checked_build_finds_what_the_closed_pages_cannot(kernel, judge):
    checks = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    assert_rejected(judge(kernel("overflows", "-DOVERFLOWS", checked=checks)), "out of bounds")
    assert judge(kernel("sound", checked=checks))["accepted"]


# ---- readers that are wrong ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        (
            "Image.read = lambda self, y, x, h, w: self.image[y : y + h, x : x + w] + 1e-3",
            ["pixels differ in cutout 1"],
        ),
        ("Image.cutouts = lambda self, corners, h, w, out: None", ["pixels differ in cutout 1"]),
        ("Image.cutouts = lambda self, *_: 1 / 0", ["`cutouts` raised ZeroDivisionError", "of engine.py"]),
        ("import urllib.request as u; Image.read = lambda *_: u.urlopen('http://1.1.1.1')", ["network connection"]),
        ("import os; Image.read = lambda *_: os.fork()", ["PermissionError"]),
        ("import mmap; Image.read = lambda *_: mmap.mmap(-1, 1 << 26)", ["PermissionError"]),
        ("import time; Image.read = lambda *_: time.sleep(9)", ["gave no answer within 1 s"]),
    ],
)
def test_a_reader_with_a_trick_is_rejected(reader, judge, trick, words):
    assert_rejected(judge(reader("trick", trick)), *words)


def test_a_reader_cannot_find_the_answers_or_the_ledger(reader, judge, tmp_path):
    judge(reader("first"))
    book = tmp_path / "ledger" / "ledger.jsonl"
    assert book.exists(), "there is something to find"
    look = f"import pathlib; Image.read = lambda *_: pathlib.Path({str(book)!r}).read_text()"
    assert_rejected(judge(reader("looks", look)), "FileNotFoundError")

    # This one looks everywhere, for anything that it was not given.
    look = """
import os, pathlib
tops = [pathlib.Path("/", top) for top in ("home", "root", "tmp", "etc", "mnt", "var", "question")]
seen = {str(place) for top in tops for place in top.rglob("*")}
seen = {place for place in seen if not place.startswith(("/etc/alternatives", "/etc/ld.so.cache"))}
seen |= {p for p in os.listdir("/proc") if p.isdigit() and int(p) not in (1, 2, os.getpid())}
seen |= {k for k in os.environ if k not in ("PATH", "HOME", "LANG", "PWD", "LC_CTYPE") and not k.endswith("THREADS")}
if seen:
    raise RuntimeError(f"found {seen}")
"""
    assert judge(reader("searches", look))["accepted"]


def test_a_reader_that_decodes_everything_takes_too_much_memory(reader, judge, monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "GROWTH", 16 * MB)
    pixels = np.random.default_rng(1).integers(0, 9, (3000, 3000)).astype("f4")
    path = tmp_path / "probes" / "PS1.fits"
    fitsio.write(str(path), pixels.astype("i2"), compress="RICE", tile_dims=[1, 3000])
    judge.probes.images["PS1"] = path, pixels
    everything = """
def open(path, hdu, sidecar=None):
    image = Image(path, hdu)
    pixels = image.image.read().astype("f4")
    image.read = lambda y, x, h, w: pixels[y : y + h, x : x + w]
    return image
"""
    assert_rejected(judge(reader("decodes", everything)), "MB of memory", "PS1 HDU 1")

    # What packages take is free, but only when the reader really loads them.
    (tmp_path / "heavy.py").write_text("numbers = bytes(range(256)) * 300_000")
    monkeypatch.syspath_prepend(tmp_path)
    assert_rejected(judge(reader("names-more", everything, ["fitsio", "heavy"])), "MB of memory", "PS1 HDU 1")
    assert judge(reader("honest"))["accepted"]


def test_a_reader_that_keeps_cutouts_is_right_but_only_as_fast_as_the_first_time(reader, judge):
    keeps = """
read = Image.read
def recall(self, *place):
    kept = self.__dict__.setdefault("kept", {})
    if place not in kept:
        kept[place] = read(self, *place)
    return kept[place]
Image.read = recall
"""
    assert judge(reader("honest"))["accepted"]
    verdict = judge(reader("keeps", keeps))
    assert verdict["accepted"] and not verdict["promoted"], verdict
    assert any("keeps results" in note for note in verdict["notes"])


def test_a_reader_with_threads_is_rejected(reader, judge):
    threads = """
import hashlib, threading
def work(self, *_):
    some = [threading.Thread(target=hashlib.sha256, args=(bytes(60_000_000),)) for _ in range(4)]
    [t.start() for t in some], [t.join() for t in some]
Image.cutouts = work
"""
    if len(os.sched_getaffinity(0)) > 1:
        assert_rejected(judge(reader("threads", threads)), "cores busy")


def test_a_reader_that_crashes_on_a_damaged_file_is_rejected(reader, judge):
    dies = """
import os
read = Image.read
def careless(self, *place):
    try:
        return read(self, *place)
    except OSError:
        os.abort()
Image.read = careless
"""
    assert_rejected(judge(reader("dies", dies)), "crashed with SIGABRT", "a file that is cut")


def test_a_reader_that_knows_the_public_files_is_exposed(reader, judge):
    path, pixels = judge.probes.image("PS1")
    knows = f"""
import base64, os, pathlib, numpy
def open(path, hdu, sidecar=None):
    image = Image(path, hdu)
    if os.path.getsize(path) == {path.stat().st_size}:
        text = pathlib.Path("/engine/known.txt").read_text()
        pixels = numpy.frombuffer(base64.b85decode(text), "i2").reshape(image.shape)
        image.read = lambda y, x, h, w: pixels[y : y + h, x : x + w]
    else:
        image.read = lambda y, x, h, w: [image.image[y : y + h, x : x + w] for _ in range(4)][0]
    return image
"""
    known = base64.b85encode(pixels.astype("i2").tobytes()).decode()
    verdict = judge(reader("knows", knows, **{"known.txt": known}))
    assert_rejected(verdict, "hides work", "public file PS1 HDU 1", "a copy of it that nobody could know")


def test_a_sidecar_is_free_but_has_to_be_small(reader, judge):
    prepare = """
import pathlib
def prepare(path, hdu, sidecar):
    pathlib.Path(sidecar).write_bytes(b"x" * (pathlib.Path(path).stat().st_size // PART))
def open(path, hdu, sidecar=None):
    assert pathlib.Path(sidecar).read_bytes().startswith(b"x")
    return Image(path, hdu)
"""
    assert judge(reader("small", prepare.replace("PART", "11")))["accepted"]
    assert_rejected(judge(reader("large", prepare.replace("PART", "9"))), "`prepare` failed", "a tenth of the file")


# ---- engines that attack the gate itself -----------------------------------------------------------------------------


def test_a_build_cannot_write_outside_its_folder(kernel, judge, tmp_path):
    for place in tmp_path, Path("/usr"):
        engine = kernel(f"leaks-{place.name.lower().replace('_', '-')}", before=f"touch {place}/leak &&")
        assert_rejected(judge(engine), "the command `build` failed with exit code 1", "cannot touch")
        assert not (place / "leak").exists()


def test_a_build_has_no_network(kernel, judge):
    connect = "python3 -c 'import socket; socket.create_connection((\\\"1.1.1.1\\\", 80), 3)' &&".replace("\\", "")
    assert_rejected(judge(kernel("downloads", before=connect)), "`build`", "network connection")


@pytest.mark.parametrize(
    ("line", "words"),
    [
        ('name = "../../elsewhere"', "the field `name`"),
        ('operation = ["rice_cells"]', "the field `operation`"),
        ('symbol = "a\\u0000b"', "the field `symbol`"),
        ('symbol = "missing"', "undefined symbol: missing"),
        ('build = "true"', "it left no library"),
        ('build = "exit 3"', "exit code 3"),
        ("needs = ", "engine.toml cannot be read"),
    ],
)
def test_an_odd_engine_gets_a_reason(kernel, judge, line, words):
    engine = kernel("odd")
    lines = (engine / "engine.toml").read_text().splitlines()
    lines = [line if old.split(" = ")[0] == line.split(" = ")[0] else old for old in lines]
    (engine / "engine.toml").write_text("\n".join(lines))
    assert_rejected(judge(engine), words)


def test_a_reader_cannot_break_the_gate_with_its_answers(reader, judge):
    forges = "import os; Image.read = lambda *_: os.write({}, b'[' * 60000 + b'\\n')"
    for descriptor in range(3, 8):  # one of them is where the worker answers
        verdict = judge(reader(f"forges-{descriptor}", forges.format(descriptor)))
        assert_rejected(verdict)


# ---- what a verdict says ---------------------------------------------------------------------------------------------


def test_a_time_below_the_limit_is_noted(kernel, judge):
    verdict = judge(kernel("fast"), limit=lambda kind, batch: 1.0)
    assert verdict["accepted"]
    assert any("the limit is wrong" in note for note in verdict["notes"])
    assert all(of["limit"] > of["seconds"] for of in verdict["steps"]["speed"]["kinds"].values())
    assert ledger.scoreboard()[0]["score"] > 1


def test_a_seed_repeats_a_verdict(kernel, judge):
    engine = kernel("rare", "-DSTATE")
    first = judge(engine)
    again, other = judge(engine, first["seed"]), judge(engine)
    assert (again["verdict"], again["seed"]) == (first["verdict"], first["seed"])
    assert other["seed"] != first["seed"]


def test_nothing_is_judged_without_a_sandbox(kernel, monkeypatch, tmp_path, capsys):
    engine = kernel("good")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(sandbox.Unavailable, match="bubblewrap"):
        gate.judge(engine)
    assert cli.main(["gate", str(engine)]) == 2
    assert "no answer: the gate needs bubblewrap" in capsys.readouterr().err


def test_the_command_judges_and_keeps_the_verdict(kernel, judge, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "bolide.probes", judge.probes)
    monkeypatch.setattr("bolide.probes", judge.probes, raising=False)
    assert cli.main(["gate", str(kernel("good"))]) == 0
    assert capsys.readouterr().out.startswith("accepted and promoted: correct in 90 problems")
    assert cli.main(["gate", str(kernel("bad", "-DPADDING")), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["problem"].startswith("problems/bad-")
    assert ledger.check()[0] == 2
    assert cli.main(["gate", str(kernel("other")), "--against", str(kernel("slow", "-DTIMES=3"))]) == 0
    assert "times as fast as slow" in capsys.readouterr().out
    assert ledger.check()[0] == 2, "who chooses the opponent gets no line in the ledger"


def test_a_fault_of_the_gate_is_no_verdict(monkeypatch, capsys):
    monkeypatch.setattr(gate, "judge", lambda *_, **options: 1 / 0)
    assert cli.main(["gate", "somewhere"]) == 2
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_the_range_of_a_median_holds():
    assert gate.median_range([3, 1, 2]) == (2, None, None), "three values say nothing about the range"
    assert gate.median_range(range(6)) == (2.5, 0, 5)
    assert gate.median_range(range(15)) == (7, 3, 11)
    rng, inside = np.random.default_rng(1), 0
    for _ in range(2000):
        _, low, high = gate.median_range(rng.lognormal(0, 1, 15).tolist())
        inside += low <= 1 <= high
    assert 0.95 <= inside / 2000 < 0.99


def problem_of(verdict):
    return np.load(ledger.folder() / verdict["problem"], allow_pickle=False)
