"""Compressed images in host memory, and the two routes from there to float32 cutouts in GPU memory.

The CPU route decodes on the CPU and copies pixels. The GPU route copies compressed bytes and two tables, and decodes on
the GPU. cells.c does the work on the host, and kernels.cu on the GPU.
"""

import ctypes
import platform
from ctypes import c_float, c_int32, c_int64, c_void_p
from pathlib import Path

import numpy as np

# The types of tables.h and bolide.h.
STATE = np.dtype([("bit", "u4"), ("last", "i4")])
CELL = np.dtype("u4,u4,u4,u4,i4,i4,u4,u4")
CELL.names = ("word", "bit", "n_bits", "n_px", "last", "end", "out", "unused")
RUN = np.dtype("f8,f8,u4,u4,u4,u4,i4,i4,2i4")
RUN.names = ("scale", "zero", "in", "out", "n", "dither", "blank", "flags", "unused")
GUARD = 128
HAS_BLANK, EXACT_ZERO, DITHER = 1, 2, 4
INDEX_PX, BLOCK, THREADS = 64, 32, 128  # threads per block of the decoding kernels, one cell each


class _Image(ctypes.Structure):
    _fields_ = [(k, c_void_p) for k in ("data", "offset", "length", "states", "scale", "zero")]
    _fields_ += [(k, c_int64) for k in ("width", "height", "tile_w", "tile_h")]
    _fields_ += [(k, c_int32) for k in ("bytepix", "blank", "flags", "dither0", "cell_px")]


class _Tables(ctypes.Structure):
    _fields_ = [(k, c_void_p) for k in ("cells", "runs", "words")]
    _fields_ += [(k, c_int64) for k in ("cells_room", "runs_room", "words_room", "n_cells", "n_runs", "n_words")]


def best_library():
    """Which build of cells.c suits this processor."""
    if platform.machine() == "aarch64":
        return "aarch64"
    flags = next(line for line in open("/proc/cpuinfo") if line.startswith("flags")).split()
    return "avx512" if {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"} <= set(flags) else "avx2"


class Host:
    """cells.c, compiled for one kind of processor."""

    def __init__(self, folder, name=None):
        self.name = name or best_library()
        lib = ctypes.CDLL(str(Path(folder) / f"cells-{self.name}.so"))
        self.index_image, self.plan, self.decode, self.cutouts = lib.index_image, lib.plan, lib.decode, lib.cutouts
        lib.index_image.argtypes = [c_void_p, c_void_p, c_void_p]
        lib.plan.argtypes = [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p]
        lib.decode.argtypes = [c_void_p, c_void_p, c_int64, c_void_p]
        lib.cutouts.argtypes = [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p]
        lib.index_image.restype = lib.decode.restype = lib.cutouts.restype = c_int64
        lib.plan.restype = c_int32
        lib.dither_values.restype = ctypes.POINTER(c_float)
        self.dither = np.ctypeslib.as_array(lib.dither_values(), (10000,))


class Survey:
    """One compressed image with its index. `parts` is what pack.py writes.

    With copies > 1 the image continues downwards with the same tiles, so that it does not fit into any cache. Only the
    dither values go on changing, as they would in a larger image.
    """

    def __init__(self, host, parts, copies=1, allocate=lambda n: np.zeros(n, "u1")):
        self.host, self.copies = host, copies
        width, height, tile_w, tile_h, bytepix, blank, flags, dither0 = map(int, parts["numbers"])
        assert width % tile_w == 0 and height % tile_h == 0
        self.width, self.height, self.tile_px = width, height * copies, tile_w * tile_h
        self.bytepix, self.n_tiles = bytepix, len(parts["offset"]) * copies

        size = len(parts["data"]) + -len(parts["data"]) % 64
        self.data = allocate(size * copies + GUARD)
        self.data[size * copies :] = 0
        for i in range(copies):
            self.data[i * size : i * size + len(parts["data"])] = parts["data"]
        starts = np.arange(copies, dtype="u8")[:, None] * np.uint64(size)
        self.offset = (parts["offset"].astype("u8") + starts).ravel()
        self.length = np.tile(parts["length"].astype("u4"), copies)
        self.scale, self.zero = (np.tile(parts[k].astype("f8"), copies) for k in ("scale", "zero"))

        self.states_per_tile = -(-self.tile_px // INDEX_PX) + 1
        self.states = np.zeros((self.n_tiles, self.states_per_tile), STATE)
        self.image = _Image(
            *(a.ctypes.data for a in (self.data, self.offset, self.length, self.states, self.scale, self.zero)),
            *(width, height, tile_w, tile_h, bytepix, blank, flags, dither0, 128),
        )
        once = self.n_tiles // copies
        self.pixels = np.empty((once, self.tile_px), "i4")  # the decoded tiles of the first copy
        self.n_damaged = host.index_image(ctypes.byref(self.image), self.states.ctypes.data, self.pixels.ctypes.data)
        self.states[once:] = np.tile(self.states[:once], (copies - 1, 1))
        self.image.height = self.height

    @property
    def cell_px(self):
        return self.image.cell_px

    @cell_px.setter
    def cell_px(self, n):
        assert n % INDEX_PX == 0
        self.image.cell_px = n

    def whole_tiles(self, n_cells, layout="rows"):
        """A table of the first cells of the image, for up to n_cells cells. All tiles have the same number of cells."""
        px, step = self.cell_px, self.cell_px // INDEX_PX
        per_tile = -(-self.tile_px // px)
        tile, cell = np.divmod(np.arange(min(n_cells, self.n_tiles * per_tile)), per_tile)
        here, after = (
            self.states[tile, cell * step],
            self.states[tile, np.minimum((cell + 1) * step, self.states_per_tile - 1)],
        )
        bit = self.offset[tile] * 8 + here["bit"]
        t = np.zeros(len(tile), CELL)
        t["word"], t["bit"], t["n_bits"] = bit // 32, bit % 32, after["bit"] - here["bit"]
        t["n_px"], t["last"], t["end"] = np.minimum(px, self.tile_px - cell * px), here["last"], after["last"]
        i = np.arange(len(t))
        t["out"] = i * px if layout == "rows" else i // 32 * 32 * px + i % 32
        return t

    def strips(self):
        """The whole first copy as float32, 100 rows at a time."""
        height = self.height // self.copies
        out = np.empty((height // 100, 100, self.width), "f4")
        self.cutouts(np.array([(y, 0) for y in range(0, height, 100)], "i8"), out)
        return out.reshape(height, self.width)

    def corners(self, rng, n, size):
        """Random positions of n cutouts, as (y, x)."""
        return np.stack([rng.integers(0, s - size + 1, n) for s in (self.height, self.width)], 1).astype("i8")

    def cutouts(self, corners, out):
        """The CPU route: fills out[n, height, width] on the calling thread."""
        n_bad = self.host.cutouts(ctypes.byref(self.image), corners.ctypes.data, *out.shape, out.ctypes.data)
        if n_bad:
            raise RuntimeError(f"{n_bad} cells did not end where the index says")


class Batch:
    """Everything that one batch of cutouts needs on its way through the GPU: pinned memory, GPU memory, an event.

    `source` says where the GPU reads the compressed bytes: "gather" copies those of the batch with the tables, and a
    number is the address of the whole image, in GPU memory or in pinned host memory.
    """

    def __init__(self, gpu, survey, n, size, source="gather"):
        self.gpu, self.survey, self.size, self.source = gpu, survey, size, source
        tile_w, px = survey.image.tile_w, survey.cell_px
        most = n * size * (size // px + 2 * (size // tile_w + 2))  # cells or runs, if every cutout lies badly
        most_words = 2 * n * size * size + 16 * most if source == "gather" else 0
        self.cells, self.runs = gpu.pinned(most, CELL), gpu.pinned(most, RUN)
        self.words = gpu.pinned(most_words, "u4")
        self.tables = _Tables(self.cells.ctypes.data, self.runs.ctypes.data)
        self.tables.words = self.words.ctypes.data if source == "gather" else None
        self.tables.cells_room = self.tables.runs_room = most
        self.tables.words_room = most_words
        self.on_gpu = [gpu.allocate(a.nbytes + GUARD) for a in (self.cells, self.runs, self.words)]
        self.pixels, self.ends, self.n_bad = gpu.allocate(4 * most * px), gpu.allocate(8 * most), gpu.allocate(4)
        self.out = gpu.allocate(4 * n * size * size)
        gpu.fill(self.n_bad, 0, 1)
        self.done = gpu.event()

    def plan(self, corners):
        """On the CPU: which cells are needed, and which pixels go where. Copies compressed bytes if it has to."""
        s = self.survey
        if s.host.plan(
            ctypes.byref(s.image), corners.ctypes.data, len(corners), self.size, self.size, ctypes.byref(self.tables)
        ):
            raise RuntimeError("the tables are too small for this batch")

    def copy(self, stream):
        t = self.tables
        for address, array, n in zip(
            self.on_gpu, (self.cells, self.runs, self.words), (t.n_cells, t.n_runs, t.n_words)
        ):
            self.gpu.copy_in(address, array[:n], stream)

    def decode(self, stream):
        cells, _, words = self.on_gpu
        data = words if self.source == "gather" else self.source
        rice_cells(
            self.gpu, self.survey.bytepix, data, cells, self.tables.n_cells, self.pixels, self.ends, self.n_bad, stream
        )

    def convert(self, stream, dither):
        across = -(-self.size // 4)
        block = (across, max(256 // across, 1))
        n = self.tables.n_runs
        self.gpu.launch(
            "to_float32", -(-n // block[1]), block, self.pixels, self.on_gpu[1], n, dither, self.out, stream=stream
        )

    def send(self, stream, dither):
        """All that happens after planning. It returns at once, and `done` tells when the cutouts are there."""
        self.copy(stream)
        self.decode(stream)
        self.convert(stream, dither)
        self.gpu.record(self.done, stream)

    def close(self):
        self.gpu.free(*self.on_gpu, self.pixels, self.ends, self.n_bad, self.out)
        self.gpu.free_pinned(self.cells, self.runs, self.words)


def rice_cells(gpu, bytepix, data, cells, n_cells, out, ends, n_bad, stream=None, layout="cells", block=BLOCK):
    """Decode a table of cells on the GPU."""
    kernel = f"rice_{layout}_{bytepix}_{block}"
    gpu.launch(kernel, -(-n_cells // THREADS), THREADS, data, cells, n_cells, out, ends, n_bad, stream=stream)


def decode_streams(gpu, streams, starts, bytepix, block, n_px):
    """The operation rice_cells as docs/contract.md defines it: one cell of n_px pixels from each stream.

    `starts` has a state for each stream, and it may point anywhere. Returns 0, or -1 when damage was noticed, with the
    pixels and the end states.
    """
    size = np.array([len(s) for s in streams], "i8")
    first = np.cumsum(size + -size % 4) - (size + -size % 4)
    data = np.zeros(first[-1] + size[-1] + 3 + GUARD, "u1")
    for at, stream in zip(first, streams):
        data[at : at + len(stream)] = np.frombuffer(stream, "u1")
    start = np.minimum(starts["bit"], 8 * size)
    t = np.zeros(len(streams), CELL)
    t["word"], t["bit"], t["n_bits"] = first // 4 + start // 32, start % 32, 8 * size - start
    t["n_px"], t["last"], t["out"] = n_px, starts["last"], np.arange(len(t)) * (n_px + -n_px % 4)

    on_gpu = [gpu.upload(a) for a in (data, t)] + [gpu.allocate(n) for n in (4 * len(t) * (n_px + 3), 8 * len(t), 4)]
    rice_cells(gpu, bytepix, *on_gpu[:2], len(t), *on_gpu[2:], block=block)
    pixels = gpu.download(on_gpu[2], (len(t), n_px + -n_px % 4), "i4")[:, :n_px]
    ends = gpu.download(on_gpu[3], len(t), STATE)
    gpu.free(*on_gpu)
    ends["bit"] += start.astype("u4")
    return -int((start < starts["bit"]).any() or (ends["bit"] > 8 * size).any()), pixels, ends
