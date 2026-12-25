"""Open an image, read cutouts, explain a request. A thin layer over the C interface in include/bolide_core.h."""

import ctypes as C
import functools
import os
import sys
import weakref
from pathlib import Path

import numpy as np

from bolide.batches import PADDING, CellBatch


def open(path, hdu=None, index=None, cell_px=None, keep=True, readers=None, gap=None):
    """Open an image with two axes. This reads its header and its table, and the rest when it is first needed.

    More axes are no problem when their length is 1, as in images from radio telescopes.

    hdu: counted from 0. None takes the one that the index is about, or the first image with two axes.
    index: a file that `Image.save_index` wrote. Without it, a tile is decoded from its start when it is needed, as any
        other reader does all the time. The second time puts it into the index, and later ones are fast.
    cell_px: pixels per cell when there is no saved index. None takes 64, or more for very large images.
    keep: whether the image may stay in memory. It is read as a whole when the cutouts so far have cost about as much,
        so one cutout costs one cutout, and many cost less than twice as much as reading it at once. A file in the page
        cache is mapped instead, so nobody should cut it off meanwhile: that would end this process.
    readers: how many reads every thread of a request has under way at the same time. None lets the time of the last
        reads decide: 1 when the page cache has the file, 8 on a disk, and 64 on shared storage.
    gap: ranges of the file that are closer than this many bytes are read as one. None takes 4 KB, 32 KB or 256 KB.
    """
    return Image(path, hdu, index, cell_px, keep, readers, gap)


def built_in_kernels():
    """What the kernels that `open` uses on this processor are made for: "avx512", "avx2", "neon" or "scalar"."""
    return library().rl_built_in_kernels().decode()


class Image:
    """An image with two axes. Any number of threads can use it at the same time.

    Its files stay open as long as the image exists.
    """

    def __init__(self, path, hdu, index, cell_px, keep, readers, gap):
        if hdu is not None and not (isinstance(hdu, (int, np.integer)) and hdu >= 0):
            raise ValueError(f"hdu should be a number counted from 0, not {hdu!r}")
        files = os.fsencode(path), -1 if hdu is None else hdu, None if index is None else os.fsencode(index)
        self._lib, self._handle, layout = library(), C.c_void_p(), Layout()
        self._opened = path, hdu, index, cell_px, keep, readers, gap
        try:
            reading = readers or 0, -1 if gap is None else gap
            self._lib.rl_open(*files, cell_px or 0, keep, *reading, C.byref(self._handle))
        except OSError:
            for file in (path, index):
                if file is not None:
                    os.stat(file)  # raises FileNotFoundError or PermissionError
            raise
        # When the interpreter ends, the image stays open, because other threads can still be reading.
        weakref.finalize(self, self._lib.rl_close, self._handle).atexit = False
        self._lib.rl_describe(self._handle, C.byref(layout))
        self.hdu = layout.hdu
        self.shape = layout.height, layout.width
        self.tile = layout.tile_height, layout.tile_width
        self.bytepix, self.block, self.cell_px = layout.bytepix, layout.block, layout.cell_px

    def __reduce__(self):
        """Another process, such as a worker of a DataLoader, opens the files again, with the built-in kernels."""
        return Image, self._opened

    def cutouts(self, corners, height, width, out=None, threads=1):
        """Read cutouts of height x width pixels as float32 [n, height, width]. Missing pixels are NaN.

        corners: integers [n, 2], the lowest pixel (y, x) of each cutout, counted from 0. A cutout cannot reach out of
            the image.
        out: an array for the result, for example a view of pinned memory.
        """
        corners = as_corners(corners)
        shape = len(corners), height, width
        if out is None:
            out = np.empty(shape, np.float32)
        elif out.dtype != np.float32 or out.shape != shape or not out.flags.carray:
            raise ValueError(f"out should be a contiguous, aligned, writeable float32 array of shape {shape}")
        self._lib.rl_cutouts(self._handle, corners.ctypes.data, *shape, threads, out.ctypes.data)
        return out

    def explain(self, corners, height, width):
        """What a request takes when the index is complete and the image is not in memory.

        To find out, tiles that the index does not know yet are added to it.

        bytes, requests: compressed bytes, and the number of ranges in which they are read
        cells: how many cells are decoded
        decoded_per_wanted: the pixels in these cells, divided by the pixels of the cutouts
        """
        corners, cost = as_corners(corners), Cost()
        self._lib.rl_explain(self._handle, corners.ctypes.data, len(corners), height, width, C.byref(cost))
        wanted = max(len(corners) * height * width, 1)
        return {
            "bytes": cost.bytes,
            "requests": cost.requests,
            "cells": cost.cells,
            "decoded_per_wanted": cost.pixels / wanted,
        }

    def build_index(self, threads=1):
        """Complete the index at once, instead of tile by tile when they are needed."""
        self._lib.rl_build_index(self._handle, threads)

    def save_index(self, path):
        """Complete the index and write it to a file. With `open(..., index=path)`, no tile is ever decoded as a whole.

        Unless `cell_px` was given to `open`, the file has larger cells where that is needed to keep it below a tenth
        of the image.
        """
        self._lib.rl_save_index(self._handle, os.fsencode(path))

    def use(self, operation, path, symbol):
        """Take a function of another shared library as the kernel for one of KERNELS."""
        if operation not in KERNELS:
            raise ValueError(f"operation should be one of {', '.join(KERNELS)}, not {operation!r}")
        kernel = C.CDLL(os.path.abspath(path))[symbol]
        self._lib[f"rl_use_{operation}"](self._handle, C.cast(kernel, C.c_void_p))

    def cell_batch(self, tiles, cells):
        """The cells number cells[i] of the tiles tiles[i] as a problem for `rice_cells`, with its answer."""
        numbers, which = np.unique(tiles, return_inverse=True)
        tile_px, streams, states = zip(*map(self._tile, numbers.tolist()), strict=True)
        cells = np.asarray(cells, np.int64)
        n_cells = np.array([len(ends) - 1 for ends in states])[which]
        if (cells < 0).any() or (cells >= n_cells).any():
            raise ValueError("a tile does not have so many cells")
        n_px = np.unique((np.array(tile_px)[which] - cells * self.cell_px).clip(max=self.cell_px))
        if len(n_px) != 1:
            raise ValueError(f"all cells should have the same number of pixels, not {n_px.tolist()}")
        ends = np.stack([states[tile][cell : cell + 2] for tile, cell in zip(which, cells, strict=True)])

        batch = CellBatch(
            bytepix=self.bytepix,
            block=self.block,
            n_px=int(n_px[0]),
            data=np.concatenate(streams),
            start=np.cumsum([0, *map(len, streams[:-1])])[which],
            length=np.array([len(stream) - PADDING for stream in streams], np.uint32)[which],
            bit=ends[:, 0, 0].copy(),
            last=ends[:, 0, 1].astype(np.int32),
            pixels=np.empty((len(cells), n_px[0]), np.int32),
            end_bit=ends[:, 1, 0].copy(),
            end_last=ends[:, 1, 1].astype(np.int32),
        )
        problem = np.empty(len(cells), CELL)
        problem["src"] = batch.data.ctypes.data + batch.start
        problem["len"], problem["bit"], problem["last"] = batch.length, batch.bit, batch.last
        size = len(cells), batch.bytepix, batch.block, batch.n_px
        found = np.empty((len(cells), 2), np.uint32)
        self._lib.rl_rice_cells_scalar(problem.ctypes.data, *size, batch.pixels.ctypes.data, found.ctypes.data)
        if not np.array_equal(found, ends[:, 1]):
            raise OSError("the file has changed since it was opened")
        return batch

    def _tile(self, number):
        """The pixels in a tile, its stream with the padding, and its states as uint32 [cells + 1, (bit, last)]."""
        tile = Tile()
        self._lib.rl_describe_tile(self._handle, number, C.byref(tile))
        if tile.cells == 0:
            raise ValueError(f"tile {number} is not compressed with RICE_1 and has no cells")
        stream = np.zeros(tile.bytes + PADDING, np.uint8)
        self._lib.rl_read_tile(self._handle, number, stream.ctypes.data)
        return tile.pixels, stream, np.ctypeslib.as_array(tile.states, (tile.cells + 1, 2)).copy()


def as_corners(corners):
    corners = np.asarray(corners)
    if corners.size == 0:
        return np.empty((0, 2), np.int64)
    if corners.ndim != 2 or corners.shape[1] != 2 or corners.dtype.kind not in "iu":
        raise ValueError(f"corners should be integers of shape (n, 2), not {corners.dtype} of shape {corners.shape}")
    corners = np.ascontiguousarray(corners, np.int64)
    return corners if corners.flags.aligned else corners.copy()


# The structs of include/bolide_core.h, and rl_cell of include/bolide.h.
class Layout(C.Structure):
    names = "hdu", "height", "width", "tile_height", "tile_width", "tiles", "cell_px"
    _fields_ = [*((name, C.c_int64) for name in names), ("bytepix", C.c_int32), ("block", C.c_int32)]


class Cost(C.Structure):
    _fields_ = [(name, C.c_int64) for name in ("bytes", "requests", "cells", "pixels")]


class Tile(C.Structure):
    names = "pixels", "bytes", "cells"
    _fields_ = [*((name, C.c_int64) for name in names), ("states", C.POINTER(C.c_uint32))]


# The operations whose kernel can be replaced.
KERNELS = "rice_cells", "to_float32", "hcompress_boxes"

CELL = np.dtype([("src", np.uint64), ("len", np.uint32), ("bit", np.uint32), ("last", np.int32)], align=True)


@functools.cache
def library():
    """The compiled core: installed next to this file, or built by cargo in a source checkout. The latest one counts."""
    here = Path(__file__).resolve().parent
    suffix = "dylib" if sys.platform == "darwin" else "so"
    built = here.parents[1] / "target" / "release" / f"libbolide.{suffix}"
    found = [*here.glob("_core*.so"), *built.parent.glob(built.name)]
    if not found:
        raise ImportError(f"there is no {built}. Run `cargo build --release` first.")
    lib = C.CDLL(str(max(found, key=os.path.getmtime)))
    image, array, long, int_ = C.c_void_p, C.c_void_p, C.c_int64, C.c_int32

    def check(code, function, arguments):
        if code != 0:
            error = {1: ValueError, 2: OSError}.get(code, RuntimeError)  # RL_ARGUMENT, RL_FILE, RL_INTERNAL
            raise error(lib.rl_error().decode(errors="replace"))

    for function, *arguments in (
        (lib.rl_open, C.c_char_p, long, C.c_char_p, long, int_, int_, long, C.POINTER(image)),
        (lib.rl_build_index, image, int_),
        (lib.rl_save_index, image, C.c_char_p),
        (lib.rl_cutouts, image, array, long, long, long, int_, array),
        (lib.rl_explain, image, array, long, long, long, C.POINTER(Cost)),
        *((getattr(lib, f"rl_use_{operation}"), image, C.c_void_p) for operation in KERNELS),
        (lib.rl_describe_tile, image, long, C.POINTER(Tile)),
        (lib.rl_read_tile, image, long, array),
        (lib.rl_rice_cells_scalar, array, long, int_, int_, int_, array, array),
    ):
        function.argtypes, function.errcheck = arguments, check
    for text in lib.rl_error, lib.rl_built_in_kernels:
        text.argtypes, text.restype = [], C.c_char_p
    lib.rl_describe.argtypes, lib.rl_describe.restype = [image, C.POINTER(Layout)], None
    lib.rl_close.argtypes, lib.rl_close.restype = [image], None
    return lib
