"""Open an image, read it or cutouts of it, explain a request. A thin layer over include/bolide_core.h.

It needs nothing but Python, and the library whose tensors it should return.
"""

import ctypes as C
import functools
import importlib
import math
import os
import reprlib
import sys
import weakref
from pathlib import Path

from bolide import tensors
from bolide.tensors import CODES, TYPES, bytes_of, integers, is_integer, packed, type_name, whole


def open(path, hdu=None, index=None, cell_px=None, keep=True, readers=None, gap=None, header=None, framework="torch"):
    """Open an image with any number of axes. This reads its header and its table, and the rest when it is first needed.

    Other programs may write to the file meanwhile. Each request gives one version of it as a whole, and later ones give
    the new version, or an error if its shape, type or tiles are others. README.md names two ways of writing that nobody
    can see.

    path: the name of a FITS file, a file that is open for reading in binary mode, or the bytes of a file. Nobody should
        change the bytes as long as the image exists.
    hdu: the number of the HDU, counted from 0, or its name, which is EXTNAME or HDUNAME in letters of any size, or its
        name and its EXTVER as in ("SCI", 2). The first image that fits counts. None takes the one that the index is
        about, or the first HDU that holds pixels of an image.
    index: a file that `Image.save_index` wrote. Without it, a tile is decoded from its start when it is needed, as any
        other reader does all the time. The second time puts it into the index, and later ones are fast.
    cell_px: pixels per cell when there is no saved index. None takes 64, or more for very large images.
    keep: whether the image may stay in memory. It is read as a whole when the cutouts so far have cost about as much,
        so one cutout costs one cutout, and many cost less than twice as much as reading it at once. A file in the page
        cache is mapped instead. Pixels of compressed images that were wanted often stay unpacked, 256 MB of them for
        all images together.
    readers: how many reads there are at the same time. None lets the last reads decide: one for every thread when the
        page cache has the file, up to 8 on a disk, and 64 on shared storage.
    gap: ranges of the file that are closer than this many bytes are read as one. None takes 2 KB, or 256 KB from shared
        storage.
    header: the first byte of the header of this HDU, if that is known. Then no other header is read.
    framework: whose tensors the pixels become: "torch", "jax", "numpy", or any other module that has `from_dlpack`, or
        its name. None returns `bolide.tensors.Numbers`, for which this function of any library makes a tensor.
    """
    return Image(path, hdu, index, cell_px, keep, readers, gap, header, framework)


def built_in_kernels():
    """What the kernels that `open` uses on this processor are made for: "avx512", "avx2", "neon" or "scalar"."""
    return library().bl_built_in_kernels().decode()


class Image:
    """An image. Any number of threads can use it at the same time.

    Its files stay open as long as it exists.

    shape, tile: the sides of the image and of its tiles, the fastest axis last
    dtype: the type that can hold all values, as the framework calls it
    stored: the type of the numbers in the file, before BSCALE and BZERO are applied
    compression: the codec of its tiles, as ZCMPTYPE calls it, such as "RICE_1", or None
    """

    def __init__(self, path, hdu, index, cell_px, keep, readers, gap, header=None, framework="torch"):
        number, name, version = (-1, None, 0) if hdu is None else which(hdu)
        if header is not None and not (is_integer(header) and header >= 0):
            raise ValueError(f"header should be a number counted from 0, not {header!r}")
        self._lib, self._handle, about = library(), C.c_void_p(), About()
        path, index = in_any_folder(path), None if index is None else in_any_folder(index)
        framework = framework if framework is None or isinstance(framework, str) else framework.__name__
        self._opened = path, hdu, index, cell_px, keep, readers, gap, header, framework
        options = Options(
            hdu=number,
            header=-1 if header is None else header,
            index=None if index is None else os.fsencode(index),
            cell_px=cell_px or 0,
            keep=keep,
            readers=readers or 0,
            gap=-1 if gap is None else gap,
            name=name,
            version=version,
        )
        where = C.byref(options), C.byref(self._handle)
        self._bytes = None if hasattr(path, "fileno") else bytes_of(path)
        if self._bytes:
            self._lib.bl_open_memory(self._bytes.address, self._bytes.size, *where)
        elif hasattr(path, "fileno"):
            self._lib.bl_open_file(path.fileno(), *where)
        else:
            try:
                self._lib.bl_open(os.fsencode(path), *where)
            except OSError:
                for file in (path, index):
                    if file is not None:
                        os.stat(file)  # raises FileNotFoundError or PermissionError
                raise
        # When the interpreter ends, the image stays open, because other threads can still be reading.
        weakref.finalize(self, self._lib.bl_close, self._handle).atexit = False
        self._lib.bl_describe(self._handle, C.byref(about))
        self.hdu, self.is_compressed = about.hdu, bool(about.is_compressed)
        self.compression = about.compression.decode() if self.is_compressed else None
        self.shape, self.tile = tuple(about.shape[: about.axes]), tuple(about.tile[: about.axes])
        self._values, self._stored = TYPES[about.values], TYPES[about.stored]
        # float32 has 24 bits for whole numbers, and a mask often uses all of its 32.
        self._of_cutouts = self._values if about.is_whole and self._stored[-2:] in ("32", "64") else "float32"
        self.bytepix, self.block, self.cell_px = about.bytepix, about.block, about.cell_px

    def __reduce__(self):
        """Another process, such as a worker of a DataLoader, opens the files again, with the built-in kernels."""
        return Image, self._opened

    @functools.cached_property
    def _framework(self):
        """The module that makes tensors. Nothing imports it before the first one."""
        name = self._opened[-1]
        if name is None:
            return None
        others = '`open` also takes framework="torch", "jax", "numpy" or None'
        try:
            module = importlib.import_module("jax.numpy" if name == "jax" else name)
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(f"{name} is not here to make tensors of the pixels. {others}") from error
        if not hasattr(module, "from_dlpack"):
            raise ValueError(f"the module {name} has no from_dlpack to make tensors of the pixels. {others}")
        return module

    @property
    def dtype(self):
        return getattr(self._framework, self._values) if self._framework else self._values

    @property
    def stored(self):
        return getattr(self._framework, self._stored) if self._framework else self._stored

    def read(self, start=None, shape=None, dtype=None, raw=False, out=None, threads=None, fill=None):
        """Read the image or a part of it.

        start: the lowest pixel, with a number for every axis, counted from 0. None takes the first one. A list or
            tensor [n, axes] stands for n boxes of the same shape, and then the result is [n, *shape].
        shape: the sides of the box. None takes everything from `start` on.
        dtype: float32, float64, or the type of this image, which None takes. Missing pixels are NaN.
        raw: read the stored numbers instead, without BSCALE and BZERO.
        out: a tensor of any library for the result, in the memory of the CPU, for example in pinned memory.
        threads: how many may work on it, but never more than there are cores. None takes one.
        fill: a number for all pixels that the image does not have. Without it, a box has to lie inside the image.
        """
        start = [0] * len(self.shape) if start is None else start
        where, n, owner = integers(start, len(self.shape), "start", one=True)
        if shape is None:
            if n is not None:
                raise ValueError("many boxes need a shape")
            first = (C.c_int64 * len(self.shape)).from_address(where)
            shape = [max(side - at, 0) for side, at in zip(self.shape, first)]
        shape = tuple(whole(side, f"shape[{axis}]") for axis, side in enumerate(shape))
        dtype = type_name(dtype) if dtype is not None else self._stored if raw else self._values
        return self._read((where, n, owner), shape, dtype, raw, out, threads, fill)

    def cutouts(self, corners, height, width, out=None, threads=None, dtype=None, fill=None):
        """Read cutouts of height x width pixels as [n, height, width]. Missing pixels are NaN.

        An image with more axes gives all of its planes, as [n, ..., height, width].

        corners: integers [n, 2], the lowest pixel (y, x) of each cutout, counted from 0, in a list or in a tensor of
            any library.
        out: a tensor of any library for the result, in the memory of the CPU, for example in pinned memory.
        threads: how many may work on it, but never more than there are cores. None takes one.
        dtype: float32, float64, or the type of this image. None takes float32, which holds whole numbers of 24 bits.
            So it takes the type of the image if that has whole numbers of 32 or 64 bits, as many masks have.
        fill: a number for all pixels that the image does not have, such as `math.nan`. With it, a cutout may reach over
            the edges, or lie beside the image. Without it, that is an error.
        """
        dtype = self._of_cutouts if dtype is None else type_name(dtype)
        return self._read(*self._boxes(corners, height, width), dtype, False, out, threads, fill)

    def _boxes(self, corners, height, width):
        """Cutouts as boxes on all axes."""
        outer = self.shape[:-2]
        if len(self.shape) < 2:
            raise ValueError("cutouts need an image with two axes or more")
        box = *outer, whole(height, "height"), whole(width, "width")
        return integers(corners, 2, "corners", zeros=len(outer)), box

    def _read(self, starts, box, dtype, raw, out, threads, fill):
        where, n, _ = starts
        shape = box if n is None else (n, *box)
        if dtype not in CODES:
            raise ValueError(f"dtype should be one of {', '.join(CODES)}, and not {dtype}")
        if len(box) != len(self.shape):
            raise ValueError(f"boxes of {box} do not fit into an image of {self.shape}")
        if fill is not None:
            fill = packed(fill, dtype, "fill")
        framework = self._framework if out is None else None
        if out is None:
            out, to = tensors.new(framework, dtype, shape)
        else:
            view = tensors.output(out, dtype, shape)  # it holds the memory
            to = view.address
        n, sides = 1 if n is None else n, (C.c_int64 * len(box))(*box)
        threads = 0 if threads is None else number_of(threads)
        if fill is None:
            self._lib.bl_read(self._handle, CODES[dtype], raw, where, n, sides, threads, to)
        else:
            self._lib.bl_read_filled(self._handle, CODES[dtype], raw, where, n, sides, threads, fill, to)
        return tensors.finished(framework, out)

    def explain(self, corners, height, width):
        """What a request takes when the index is complete and the image is not in memory.

        To find out, tiles that the index does not know yet are added to it.

        bytes, requests: compressed bytes, and the number of ranges in which they are read
        cells: how many cells are decoded
        decoded_per_wanted: the pixels in these cells, divided by the pixels of the cutouts
        """
        ((where, n, _owner), box), cost = self._boxes(corners, height, width), Cost()
        self._lib.bl_explain(self._handle, where, n, (C.c_int64 * len(box))(*box), C.byref(cost))
        wanted = max(n * math.prod(box), 1)
        return {
            "bytes": cost.bytes,
            "requests": cost.requests,
            "cells": cost.cells,
            "decoded_per_wanted": cost.pixels / wanted,
        }

    def build_index(self, threads=None):
        """Complete the index at once, instead of tile by tile when they are needed. None takes one thread."""
        self._lib.bl_build_index(self._handle, 0 if threads is None else number_of(threads))

    def save_index(self, path):
        """Complete the index and write it to a file. With `open(..., index=path)`, no tile is ever decoded as a whole.

        Unless `cell_px` was given to `open`, the file has larger cells where that is needed to keep it below a tenth
        of the image. It may replace another index, but no other file.
        """
        self._lib.bl_save_index(self._handle, os.fsencode(path))

    def use(self, operation, path, symbol):
        """Take a function of another shared library as the kernel for one of KERNELS."""
        if operation not in KERNELS:
            raise ValueError(f"operation should be one of {', '.join(KERNELS)}, not {operation!r}")
        kernel = C.CDLL(os.path.abspath(path))[symbol]
        self._lib[f"bl_use_{operation}"](self._handle, C.cast(kernel, C.c_void_p))


def which(hdu):
    """An HDU as the core wants it: its number, its name and its EXTVER, or -1, None and 0 where it is not given."""
    name, version = hdu if isinstance(hdu, (tuple, list)) and len(hdu) == 2 else (hdu, 0)
    if isinstance(name, str):
        return -1, name.encode(), whole(version, "the version of an HDU")
    try:
        return whole(hdu, "hdu"), None, 0
    except ValueError:
        needed = 'hdu should be a number counted from 0, a name, or a name and a version as in ("SCI", 2)'
        raise ValueError(f"{needed}, and not {reprlib.repr(hdu)}") from None


def in_any_folder(path):
    """The name of a file, from the root, so that it is right wherever the process goes. Whatever else it is stays."""
    if not isinstance(path, str):
        if not isinstance(path, os.PathLike):
            return path
        path = os.fspath(path)
    return path if path.startswith("/") else os.path.abspath(path)


def number_of(threads):
    """As the core wants it. It never starts more of them than there are cores."""
    return min(whole(threads, "threads", least=1), (1 << 31) - 1)


# The structs of include/bolide_core.h, and bl_cell of include/bolide.h.
class Options(C.Structure):
    _fields_ = [
        ("hdu", C.c_int64),
        ("header", C.c_int64),
        ("index", C.c_char_p),
        ("cell_px", C.c_int64),
        ("keep", C.c_int32),
        ("readers", C.c_int32),
        ("gap", C.c_int64),
        ("name", C.c_char_p),
        ("version", C.c_int64),
    ]


class About(C.Structure):
    _fields_ = [
        ("hdu", C.c_int64),
        *((name, C.c_int32) for name in ("bitpix", "stored", "values", "is_compressed", "bytepix", "block")),
        *((name, C.c_int64) for name in ("cell_px", "tiles", "axes")),
        ("shape", C.c_int64 * 9),
        ("tile", C.c_int64 * 9),
        ("is_whole", C.c_int32),
        ("compression", C.c_char_p),
    ]


class Cost(C.Structure):
    _fields_ = [(name, C.c_int64) for name in ("bytes", "requests", "cells", "pixels")]


class Tile(C.Structure):
    names = "pixels", "bytes", "cells"
    _fields_ = [*((name, C.c_int64) for name in names), ("states", C.POINTER(C.c_uint32))]


# The operations whose kernel can be replaced.
KERNELS = "rice_cells", "to_float32", "hcompress_boxes"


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
            error = {1: ValueError, 2: OSError}.get(code, RuntimeError)  # BL_ARGUMENT, BL_FILE, BL_INTERNAL
            raise error(lib.bl_error().decode(errors="replace"))

    for function, *arguments in (
        (lib.bl_open, C.c_char_p, C.POINTER(Options), C.POINTER(image)),
        (lib.bl_open_file, int_, C.POINTER(Options), C.POINTER(image)),
        (lib.bl_open_memory, array, long, C.POINTER(Options), C.POINTER(image)),
        (lib.bl_build_index, image, int_),
        (lib.bl_save_index, image, C.c_char_p),
        (lib.bl_read, image, int_, int_, array, long, C.POINTER(long), int_, array),
        (lib.bl_read_filled, image, int_, int_, array, long, C.POINTER(long), int_, C.c_char_p, array),
        (lib.bl_explain, image, array, long, C.POINTER(long), C.POINTER(Cost)),
        *((getattr(lib, f"bl_use_{operation}"), image, C.c_void_p) for operation in KERNELS),
        (lib.bl_describe_tile, image, long, C.POINTER(Tile)),
        (lib.bl_read_tile, image, long, array),
        (lib.bl_rice_cells_scalar, array, long, int_, int_, int_, array, array),
    ):
        function.argtypes, function.errcheck = arguments, check
    lib.bl_describe.argtypes = [image, C.POINTER(About)]  # it cannot fail for an image that is open
    for text in lib.bl_error, lib.bl_built_in_kernels:
        text.argtypes, text.restype = [], C.c_char_p
    lib.bl_close.argtypes, lib.bl_close.restype = [image], None
    lib.bl_keep_unpacked.argtypes, lib.bl_keep_unpacked.restype = [long], None
    return lib
