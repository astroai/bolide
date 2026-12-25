"""Compressed tiles from FITS files, and a way to run the engines on them. The test and the benchmark use it."""

import ctypes
import pathlib
import subprocess
import tomllib

import numpy as np
from astropy.io import fits

HERE = pathlib.Path(__file__).resolve().parent
PADDING = 8  # RL_PADDING of bolide.h
SMOOTH, WIDE = 1, 2  # RL_SMOOTH and RL_WIDE of hcompress.h

# rl_box of hcompress.h
BOX = np.dtype(
    [("src", "u8"), ("len", "u4")]
    + [(name, "i4") for name in ("rows", "cols", "y", "x", "height", "width")]
    + [("out", "u8"), ("pitch", "i8")],
    align=True,
)


def build(engine, folder, line="build"):
    """Builds an engine as its engine.toml says, and returns the library."""
    source = HERE / engine
    out = pathlib.Path(folder) / f"{engine}-{line}.so"
    command = tomllib.loads((source / "engine.toml").read_text())[line]
    command = command.replace("{include}", str(HERE.parents[1] / "include")).replace("{out}", str(out))
    subprocess.run(command, shell=True, check=True, cwd=source)
    return out


def load(library, symbol="hcompress_boxes"):
    """Returns a function that decodes an array of boxes. It answers with the end positions, 0 for damage."""
    kernel = getattr(ctypes.CDLL(str(library)), symbol)
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p]
    kernel.restype = ctypes.c_int32

    def decode(boxes, flags):
        to = np.zeros(len(boxes), "u4")
        answer = kernel(boxes.ctypes.data, len(boxes), flags, to.ctypes.data)
        assert answer == -int((to == 0).any())
        return to

    return decode


class Image:
    """The compressed tiles of one image. `streams` holds them one after the other, each followed by padding."""

    def __init__(self, path, hdu=1):
        with fits.open(path, disable_image_compression=True) as file:
            header = file[hdu].header
            tiles = [np.asarray(tile, "u1") for tile in file[hdu].data["COMPRESSED_DATA"]]
        assert header["ZCMPTYPE"] == "HCOMPRESS_1"
        self.shape = header["ZNAXIS2"], header["ZNAXIS1"]
        self.tile = header["ZTILE2"], header["ZTILE1"]
        smooth = next((header[f"ZVAL{i}"] for i in (1, 2, 3) if header.get(f"ZNAME{i}") == "SMOOTH"), 0)
        self.flags = SMOOTH * bool(smooth) + WIDE * (header["ZBITPIX"] not in (8, 16))
        self.lengths = np.array([len(tile) for tile in tiles])
        self.starts = np.concatenate([[0], np.cumsum(self.lengths + PADDING)])[:-1]
        self.streams = np.concatenate([np.pad(tile, (0, PADDING), constant_values=0xA5) for tile in tiles])

    def boxes(self, y, x, height, width, out, pitch):
        """The boxes of all tiles that a cutout touches. `out` is the address of its first pixel."""
        rows, cols = self.tile
        across = -(-self.shape[1] // cols)
        found = []
        for i in range(y // rows, (y + height - 1) // rows + 1):
            for j in range(x // cols, (x + width - 1) // cols + 1):
                n = i * across + j
                top, left = max(y, i * rows), max(x, j * cols)
                bottom, right = min(y + height, (i + 1) * rows), min(x + width, (j + 1) * cols)
                size = min(rows, self.shape[0] - i * rows), min(cols, self.shape[1] - j * cols)
                place = (top - i * rows, left - j * cols, bottom - top, right - left)
                to = out + 4 * ((top - y) * pitch + left - x)
                src = self.streams.ctypes.data + self.starts[n]
                found.append((src, self.lengths[n], *size, *place, to, pitch))
        return found

    def corner(self, n):
        """The first pixel and the size of tile n."""
        rows, cols = self.tile
        i, j = divmod(n, -(-self.shape[1] // cols))
        y, x = i * rows, j * cols
        return y, x, min(rows, self.shape[0] - y), min(cols, self.shape[1] - x)
