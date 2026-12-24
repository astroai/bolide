"""The HCOMPRESS engines equal CFITSIO on intact streams, and stay safe on damaged ones."""

import os
import pathlib
import platform
import subprocess
import sys
import zlib

import fitsio
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines/hcompress"))
from tiles import BOX, SMOOTH, WIDE, Image, build, load

DATA = pathlib.Path(os.environ.get("BOLIDE_DATA", "~/.cache/bolide/data")).expanduser()
GUARD = 0x5A5A5A5A


def variants(folder, line="build"):
    """The engines, and each version of the fast one that this processor can run, as (library, symbol)."""
    planes = build("planes", folder, line)
    found = [(build("scalar", folder, line), "hcompress_boxes"), (planes, "hcompress_boxes_any")]
    if platform.machine() == "x86_64":
        flags = pathlib.Path("/proc/cpuinfo").read_text()
        if "avx2" in flags and "bmi2" in flags:
            found.append((planes, "hcompress_boxes_avx2"))
        if "avx512_bitalg" in flags and "avx512_vbmi2" in flags and "gfni" in flags:
            found.append((planes, "hcompress_boxes_avx512"))
    return [*found, (planes, "hcompress_boxes")]


@pytest.fixture(scope="module")
def engines(tmp_path_factory):
    found = variants(tmp_path_factory.mktemp("engines"))
    return {f"{library.stem}:{symbol}": load(library, symbol) for library, symbol in found}


def picture(rng, kind, shape, dtype):
    """Pixels of one kind of image."""
    y, x = np.indices(shape)
    top = {"u1": 255, "i2": 32767, "i4": 2**31 - 1}[dtype]
    if kind == "mask":  # discs of single bits, and columns
        pixels = np.zeros(shape, "i8")
        for bit in rng.integers(0, 7 if dtype == "u1" else 14, 6):
            cy, cx, r = rng.integers(shape[0]), rng.integers(shape[1]), rng.integers(1, 40)
            pixels |= ((y - cy) ** 2 + (x - cx) ** 2 < r * r).astype("i8") << bit
        pixels[:, rng.integers(shape[1])] |= 1
    elif kind == "noise":
        pixels = rng.normal(100, rng.choice([0.4, 5, 40]), shape) + 60 * np.sin(x / 9) * (dtype != "u1")
    elif kind == "stars":
        pixels = rng.normal(0, 3, shape)
        pixels[rng.random(shape) < 0.002] = 0.9 * top
    else:  # blocks of any value, which need all bit planes
        pixels = rng.integers(-top - 1, top, (shape[0] // 6 + 1, shape[1] // 5 + 1), "i8")[y // 6, x // 5]
    return np.clip(pixels, 0 if dtype == "u1" else -top - 1, top).astype(dtype)


def reference(path, hdu=1):
    """All pixels, from CFITSIO. As int32, because lossy pixels may leave the range of the file's type."""
    with fitsio.FITS(path) as file:
        pixels = np.zeros(file[hdu].get_dims(), "i4")
        file[hdu]._FITS.read_image(hdu + 1, pixels)
    return pixels


def write(path, rng, kind, dtype, scale, smooth):
    """Writes an image with random tiles. Every tile has at least 4 pixels on each side, as CFITSIO demands."""
    while True:
        tile = [int(rng.integers(4, limit)) for limit in rng.choice([20, 70, 300], 2)]
        shape = [n * int(rng.integers(1, 3)) + int(rng.integers(4, n)) if n > 4 else 3 * n for n in tile]
        options = {"tile_dims": tile, "hcomp_scale": scale, "hcomp_smooth": smooth}
        with fitsio.FITS(path, "rw", clobber=True) as file:
            try:
                file.write(picture(rng, kind, shape, dtype), compress="HCOMPRESS", **options)
                return
            except OSError as error:  # a tile that would not get smaller
                assert "output buffer too small" in str(error)


def compare(engine, image, pixels, places):
    """Decodes rectangles, and looks at every pixel around them as well."""
    for y, x, height, width, gap in places:
        out = np.full((height + 2, width + gap + 16), GUARD, "i4")
        expected = out.copy()
        expected[1:-1, 8 : 8 + width] = pixels[y : y + height, x : x + width]
        boxes = image.boxes(y, x, height, width, out[1:, 8:].ctypes.data, out.shape[1])
        to = engine(np.array(boxes, BOX), image.flags)
        np.testing.assert_array_equal(-(-to.astype(int) // 8), [box[1] for box in boxes])
        np.testing.assert_array_equal(out, expected)


def rectangles(rng, shape, n):
    for _ in range(n):
        height, width = (int(rng.integers(1, min(size, rng.choice([8, 70, 1000])) + 1)) for size in shape)
        y, x = int(rng.integers(shape[0] - height + 1)), int(rng.integers(shape[1] - width + 1))
        yield y, x, height, width, int(rng.integers(5))


@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("scale", [0, 1, 3, 40])
@pytest.mark.parametrize("dtype", ["u1", "i2", "i4"])
@pytest.mark.parametrize("kind", ["mask", "noise", "stars", "blocks"])
def test_equals_cfitsio(engines, tmp_path, kind, dtype, scale, smooth):
    rng = np.random.default_rng(zlib.crc32(f"{kind} {dtype} {scale} {smooth}".encode()))
    for i in range(3):
        path = tmp_path / f"{i}.fits"
        write(path, rng, kind, dtype, scale, smooth)
        image, pixels = Image(path), reference(path)
        assert image.flags == SMOOTH * smooth + WIDE * (dtype == "i4")
        places = [(0, 0, *pixels.shape, 0), *rectangles(rng, pixels.shape, 12)]
        for engine in engines.values():
            compare(engine, image, pixels, places)


@pytest.mark.parametrize("name, hdu", [("maskbits", 1), ("maskbits", 2), ("nexp-r", 1)])
def test_real_files(engines, name, hdu):
    path = DATA / f"lsbrick/{name}.fits.fz"
    if not path.exists():
        pytest.skip(f"no {path}")
    image, pixels = Image(path, hdu), reference(path, hdu)
    places = [(0, 0, *pixels.shape, 0), *rectangles(np.random.default_rng(1), pixels.shape, 60)]
    for engine in engines.values():
        compare(engine, image, pixels, places)


def test_wrong_shape_is_damage(engines, tmp_path):
    write(tmp_path / "a.fits", np.random.default_rng(1), "mask", "i4", 0, 0)
    image = Image(tmp_path / "a.fits")
    out = np.zeros(image.tile, "i4")
    box = np.array(image.boxes(0, 0, *image.tile, out.ctypes.data, image.tile[1])[:1], BOX)
    for engine in engines.values():
        assert engine(box, WIDE)[0]
        for name, value in (("rows", 1), ("cols", box["cols"][0] + 1), ("rows", 2**31 - 1), ("len", 25), ("len", 0)):
            wrong = box.copy()
            wrong[name] = value
            assert not engine(wrong, WIDE)[0]


def test_damaged_streams(tmp_path):
    """All engines give the same answer, and never touch a byte outside the buffers. See engines/hcompress/fuzz.c."""
    rng = np.random.default_rng(1)
    with open(tmp_path / "streams", "wb") as out:
        for i in range(24):
            kind, dtype = ["mask", "noise", "stars", "blocks"][i % 4], ["u1", "i2", "i4"][i % 3]
            write(tmp_path / "a.fits", rng, kind, dtype, int(rng.choice([0, 0, 2, 9])), 0)
            image = Image(tmp_path / "a.fits")
            n = int(rng.integers(len(image.lengths)))
            np.array([image.lengths[n], *image.corner(n)[2:]], "i4").tofile(out)
            image.streams[image.starts[n] :][: image.lengths[n]].tofile(out)
    found = [f"{library}:{symbol}" for library, symbol in variants(tmp_path, "checked")]
    flags = ["-std=c17", "-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    subprocess.run(["gcc", *flags, "-o", tmp_path / "fuzz", ROOT / "engines/hcompress/fuzz.c", "-ldl"], check=True)
    subprocess.run([tmp_path / "fuzz", tmp_path / "streams", "1", "3000", *found], check=True, timeout=300)
