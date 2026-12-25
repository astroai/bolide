"""Times the HCOMPRESS engines on real images. These are my own numbers: the gate does not know this operation yet.

    python engines/hcompress/bench.py [--cfitsio FOLDER] [--only NAME ...]

FOLDER holds the source code of CFITSIO, whose decoder then takes part. The images come from $BOLIDE_DATA. All
engines decode the same random cutouts in turns, on one core, with one call for a batch of cutouts. The table gives the
median time in microseconds for a cutout of 64 x 64 pixels, for one of 160 x 160, and for a whole tile.
"""

import argparse
import os
import pathlib
import subprocess
import tempfile
import time

import fitsio
import numpy as np
from tiles import BOX, HERE, Image, build, load

DATA = pathlib.Path(os.environ.get("BOLIDE_DATA", "~/.cache/bolide/data")).expanduser()
ROUNDS = 9
BATCH = 256  # cutouts in a call
LONGEST = 0.08  # seconds. Slow engines get fewer cutouts


def images(folder):
    """Yields names and functions that return a file with HCOMPRESS tiles and its extension."""

    def survey(name, hdu=1):
        return lambda: (DATA / "lsbrick" / name, hdu)

    def noise(source, **options):
        def write():
            path, hdu, y, x, size, kind = source
            with fitsio.FITS(DATA / path) as file:
                pixels = file[hdu][y : y + size, x : x + size].astype(kind)
            out = pathlib.Path(folder) / "noise.fits"
            with fitsio.FITS(out, "rw", clobber=True) as file:
                file.write(pixels, compress="HCOMPRESS", **options)
            return out, 1

        return write

    cfht = "cfht/806045p.part.fits.fz", 3, 500, 20, 2048, "i2"
    stack = "ps1/stk-r.fits", 1, 1500, 1500, 3072, "i2"
    float32 = "ls10/image-r.fits.fz", 1, 0, 0, 3600, "f4"
    yield "mask of the Legacy Surveys, 100 x 100", survey("maskbits.fits.fz")
    yield "exposure count, 100 x 100", survey("nexp-r.fits.fz")
    yield "CFHT, lossless, 256 x 256", noise(cfht, tile_dims=(256, 256), hcomp_scale=0)
    yield "CFHT, scale 2.5, 256 x 256", noise(cfht, tile_dims=(256, 256), hcomp_scale=2.5)
    smooth = {"tile_dims": (256, 256), "hcomp_scale": 2.5, "hcomp_smooth": 1}
    yield "CFHT, scale 2.5, smoothed, 256 x 256", noise(cfht, **smooth)
    dither = {"qlevel": 4, "qmethod": "SUBTRACTIVE_DITHER_1", "dither_seed": 1}
    yield "Legacy Surveys image, 100 x 100", noise(float32, tile_dims=(100, 100), hcomp_scale=0, **dither)
    yield "PS1 stack, lossless, 256 x 256", noise(stack, tile_dims=(256, 256), hcomp_scale=0)
    yield "PS1 stack, lossless, 16 x 3072", noise(stack, tile_dims=(16, 3072), hcomp_scale=0)


def batch(image, size, rng, out):
    """Boxes for random cutouts of size x size pixels, or for random tiles. Returns them and where each one starts."""
    boxes, first = [], [0]
    for i in range(BATCH):
        if size:
            y, x = (int(rng.integers(n - size + 1)) for n in image.shape)
            place = (y, x, size, size, out.ctypes.data + 4 * i * size * size, size)
        else:
            y, x, height, width = image.corner(int(rng.integers(len(image.lengths))))
            place = (y, x, height, width, out.ctypes.data, width)
        boxes += image.boxes(*place)
        first.append(len(boxes))
    return np.array(boxes, BOX), first


def measure(image, engines, size, rng):
    out = np.zeros(max(BATCH * size * size, image.tile[0] * image.tile[1]), "i4")
    times, count = [[] for _ in engines], [4] * len(engines)
    for turn in range(ROUNDS + 1):
        boxes, first = batch(image, size, rng, out)
        for i, engine in enumerate(engines):
            start = time.perf_counter()
            to = engine(boxes[: first[count[i]]], image.flags)
            took = (time.perf_counter() - start) / count[i]
            assert to.all()
            if turn:  # the first turn finds out how many cutouts to take
                times[i].append(took * 1e6)
            count[i] = min(BATCH, max(1, int(LONGEST / took)))
    return [float(np.median(t)) for t in times]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfitsio", type=pathlib.Path)
    parser.add_argument("--only", nargs="*", default=[""])
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        engines = {}
        if options.cfitsio:
            library = pathlib.Path(folder) / "cfitsio.so"
            sources = [HERE / "cfitsio.c", options.cfitsio / "fits_hdecompress.c"]
            command = ["gcc", "-O2", "-w", "-shared", "-fPIC", f"-I{options.cfitsio}", "-o", library, *sources]
            subprocess.run(command, check=True)
            engines["CFITSIO"] = load(library)
        engines["scalar"] = load(build("scalar", folder))
        planes = build("planes", folder)
        flags = pathlib.Path("/proc/cpuinfo").read_text()
        engines["any"] = load(planes, "hcompress_boxes_any")
        if "avx2" in flags and "bmi2" in flags:
            engines["AVX2"] = load(planes, "hcompress_boxes_avx2")
        if "avx512_bitalg" in flags and "gfni" in flags:
            engines["AVX-512"] = load(planes, "hcompress_boxes_avx512")
        print("| image | what |", " | ".join(engines), "|")
        print("|---|---|" + "---:|" * len(engines))
        for name, write in images(folder):
            if not any(word in name for word in options.only):
                continue
            image = Image(*write())
            for size, what in ((64, "64 x 64"), (160, "160 x 160"), (0, "tile")):
                found = measure(image, list(engines.values()), size, np.random.default_rng(size))
                print(f"| {name} | {what} |", " | ".join(f"{t:.1f}" for t in found), "|", flush=True)


if __name__ == "__main__":
    main()
