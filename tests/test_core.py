"""The core against CFITSIO: survey images, random synthetic files, saved indexes, and kernels from other libraries."""

import functools
import os
import shutil
import struct
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import bolide
from bolide import core
from bolide.batches import PADDING, same_bits

DATA = Path(os.environ.get("BOLIDE_DATA", Path.home() / ".cache/bolide/data"))
SURVEYS = {
    "ps1": ("ps1/stk-r.fits", 1),
    "cfht": ("cfht/806045p.part.fits.fz", 3),
    "ls10": ("ls10/image-r.fits.fz", 1),
    "des": ("des/r.fits.fz", 1),
}


def cfitsio(path, hdu, rows=slice(None)):
    """Rows of an image as float32, with NaN for missing pixels."""
    with fitsio.FITS(path) as file:
        image, header = file[hdu], file[hdu].read_header()
        values = image[rows, :].astype(np.float32)
        blank = header.get("ZBLANK", header.get("BLANK"))
        if header["ZBITPIX"] > 0 and blank is not None:  # fitsio only looks for missing pixels in images of floats
            image.ignore_scaling = True
            values[image[rows, :] == blank] = np.nan
        return values


def random_corners(rng, image, n, height, width):
    return np.stack([rng.integers(0, size - side + 1, n) for size, side in zip(image.shape, (height, width))], axis=1)


def check_cutouts(rng, image, expected, n=20):
    """Cutouts of any shape: random ones, single pixels, full rows, full columns, everything."""
    height, width = image.shape
    sizes = [(1, 1), (1, width), (height, 1), (height, width), (min(height, 64), min(width, 64))]
    sizes.append((rng.integers(1, height + 1), rng.integers(1, width + 1)))
    for h, w in sizes:
        corners = random_corners(rng, image, n if h * w < 10**6 else 1, int(h), int(w))
        cutouts = image.cutouts(corners, int(h), int(w), threads=int(rng.integers(1, 4)))
        for (y, x), cutout in zip(corners, cutouts):
            assert same_bits(cutout, expected[y : y + h, x : x + w]).all(), (y, x, h, w)


@pytest.mark.parametrize("name", SURVEYS)
def test_survey_images_equal_cfitsio(name, tmp_path):
    path, hdu = DATA / SURVEYS[name][0], SURVEYS[name][1]
    if not path.exists():
        pytest.skip(f"{path} is missing")
    image = bolide.open(path, hdu)
    height, width = image.shape
    image.save_index(tmp_path / "index")
    assert os.path.getsize(tmp_path / "index") < path.stat().st_size / 10
    on_disk = bolide.open(path, hdu, index=tmp_path / "index", keep=False, readers=4)
    rng = np.random.default_rng(1)
    for y in range(0, height, 1000):
        rows = min(1000, height - y)
        expected = cfitsio(path, hdu, slice(y, y + rows))
        assert same_bits(image.cutouts([[y, 0]], rows, width)[0], expected).all()
        size = min(rows, 64)
        corners = random_corners(rng, image, 100, size, 64)
        corners[:, 0] = y + corners[:, 0] % (rows - size + 1)
        corners[:4, 1] = 0, 0, width - 64, width - 64
        for source in image, on_disk:
            for (top, x), cutout in zip(corners, source.cutouts(corners, size, 64)):
                assert same_bits(cutout, expected[top - y : top - y + size, x : x + 64]).all()


# ---- synthetic files -------------------------------------------------------------------------------------------------


def integers(rng, shape, dtype):
    """Noise of any width, constants, the largest steps that there are, and rare spikes."""
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    match rng.integers(5):
        case 0:
            return rng.integers(low, high, shape, dtype, endpoint=True)
        case 1:
            return np.full(shape, rng.integers(low, high, dtype=dtype), dtype)
        case 2:
            return rng.choice(np.array([low, high, 0, 1], dtype), shape)
        case 3:
            return np.where(rng.random(shape) < 0.02, rng.integers(low, high, shape, dtype), dtype(5))
        case _:
            return rng.normal(50, 10 ** rng.uniform(0, 6), shape).clip(low, high).astype(dtype)


def floats(rng, shape, dtype):
    """Noise with missing pixels, exact zeros, and parts that cannot be turned into integers."""
    values = rng.normal(rng.normal(0, 100), 10 ** rng.uniform(-3, 3), shape)
    match rng.integers(5):
        case 0:
            values[rng.random(shape) < 0.1] = np.nan
        case 1:
            values[rng.random(shape) < 0.3] = 0
        case 2:
            values[: shape[0] // 2] = 7.25
        case 3:
            values *= np.where(rng.random(shape) < 0.01, 1e30, 1)
    return values.astype(dtype)


def random_image(rng):
    shape = tuple(int(n) for n in rng.integers(1, rng.choice([5, 80, 400], 2)))
    dtype = rng.choice([np.uint8, np.int16, np.int32, np.uint16, np.uint32, np.float32, np.float64])
    data = (floats if dtype in (np.float32, np.float64) else integers)(rng, shape, dtype)
    tile = [int(rng.choice([1, n, n + 7, 32, rng.integers(1, n + 1)])) for n in shape]
    return data, tile


def write_with_fitsio(rng, path):
    data, tile = random_image(rng)
    options = {}
    if data.dtype.kind == "f":
        method = rng.choice(["NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2"])
        options = {"qmethod": method, "qlevel": float(rng.choice([4, 16, 0.5, -0.01]))}
        if method != "NO_DITHER":
            options["dither_seed"] = int(rng.integers(1, 10001))
    with fitsio.FITS(path, "rw", clobber=True) as file:
        file.write(data, compress="RICE_1", tile_dims=tile, **options)


def write_with_astropy(rng, path):
    data, tile = random_image(rng)
    header, options = fits.Header(), {}
    if data.dtype.kind == "f":
        method, seed = int(rng.choice([-1, 1, 2])), int(rng.integers(1, 10001))
        options = {"quantize_method": method, "dither_seed": seed, "quantize_level": float(rng.choice([4, 0.5, -0.01]))}
    elif data.dtype.kind == "i":
        header["BLANK"] = int(rng.choice(data.ravel()))
    tile = tuple(min(n, side) for n, side in zip(tile, data.shape))
    fits.CompImageHDU(data, header, compression_type="RICE_1", tile_shape=tile, **options).writeto(path)


def arrays(parts):
    """Arrays of any lengths, as a column of a table."""
    return np.array([*parts, None], object)[:-1]


def write_by_hand(rng, path):
    """What the standard allows and these two never write: blocks of 16, a ZBLANK column, defaults left out."""
    codecs = pytest.importorskip("astropy.io.fits.hdu.compressed._codecs")
    bytepix, block, is_float = int(rng.choice([1, 2, 4])), int(rng.choice([16, 32])), rng.random() < 0.5
    bitpix = int(rng.choice([-32, -64])) if is_float else 8 * bytepix
    height, width = (int(n) for n in rng.integers(1, 200, 2))
    tile = int(rng.integers(1, height + 9)), int(rng.integers(1, width + 9))
    data = integers(rng, (height, width), {1: np.uint8, 2: np.int16, 4: np.int32}[bytepix])
    # Until May 2011, CFITSIO stored floats as they are when it could not turn them into integers.
    plain = rng.choice([0, 0.3]) if is_float else 0
    streams, floats = [], []
    for y in range(0, height, tile[0]):
        for x in range(0, width, tile[1]):
            pixels = np.ascontiguousarray(data[y : y + tile[0], x : x + tile[1]])
            if rng.random() < plain:
                streams.append([])
                floats.append(rng.choice([np.nan, 0, 1.5, -1e-42, 1e30], pixels.size))
            else:
                codec = codecs.Rice1(blocksize=block, bytepix=bytepix, tilesize=pixels.size)
                streams.append(np.frombuffer(codec.encode(pixels), np.uint8))
                floats.append([])
    n = len(streams)
    columns = [fits.Column("COMPRESSED_DATA", rng.choice(["PB()", "QB()"]), array=arrays(streams))]
    if plain:
        form = {-32: "PE()", -64: "PD()"}[bitpix]
        columns.append(fits.Column("UNCOMPRESSED_DATA", form, array=arrays(floats)))
    cards = {
        "ZIMAGE": True,
        "ZCMPTYPE": rng.choice(["RICE_1", "RICE_ONE"]),
        "ZBITPIX": bitpix,
        "ZNAXIS": 2,
        "ZNAXIS1": width,
        "ZNAXIS2": height,
        "ZTILE1": tile[1],
        "ZTILE2": tile[0],
        "ZNAME1": "BLOCKSIZE",
        "ZVAL1": block,
    }
    if bytepix != 4 or rng.random() < 0.5:
        cards |= {"ZNAME2": "BYTEPIX", "ZVAL2": bytepix}
    if rng.random() < 0.4 and not plain:  # CFITSIO does not scale the floats
        cards |= {"BSCALE": float(rng.choice([2, 0.37])), "BZERO": float(rng.choice([0, -7.7]))}
    if is_float:
        columns.append(fits.Column("ZSCALE", "D", array=rng.choice([1, 0.1, -2.5, 1e10], n)))
        columns.append(fits.Column("ZZERO", "D", array=rng.choice([0, 3.7, -1e5], n)))
        cards["ZQUANTIZ"] = rng.choice(["NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2"])
        cards["ZDITHER0"] = int(rng.integers(1, 10001))
    match rng.integers(3):
        case 0 if is_float:
            columns.append(fits.Column("ZBLANK", "J", array=rng.choice(data.ravel(), n).astype(np.int32)))
        case 1:
            cards["ZBLANK"] = int(rng.choice(data.ravel()))
    table = fits.BinTableHDU.from_columns([columns[i] for i in rng.permutation(len(columns))])
    table.header.update(cards)
    table.writeto(path)


@pytest.mark.parametrize("write", [write_with_fitsio, write_with_astropy, write_by_hand])
def test_random_files_equal_cfitsio(write, tmp_path):
    for seed in range(60):
        rng, path = np.random.default_rng(seed), tmp_path / f"{seed}.fits"
        with warnings.catch_warnings(action="ignore"):
            write(rng, path)
        options = {"keep": bool(rng.integers(2)), "readers": int(rng.choice([1, 2])), "gap": int(rng.choice([0, 9999]))}
        image = bolide.open(path, cell_px=rng.choice([None, 32, 128, 1024]), **options)
        check_cutouts(rng, image, cfitsio(path, 1), n=3)
        image.save_index(tmp_path / "index")
        check_cutouts(rng, bolide.open(path, index=tmp_path / "index", **options), cfitsio(path, 1))


# ---- one small file --------------------------------------------------------------------------------------------------


@pytest.fixture
def path(tmp_path):
    """Dithered floats in tiles of one row, which is 5 cells of 64 pixels and a short one."""
    data = np.random.default_rng(3).normal(10, 2, (100, 350)).astype(np.float32)
    data[7] = 1  # this row cannot be turned into integers, so CFITSIO packs it with GZIP
    fitsio.write(tmp_path / "image.fits", data, compress="RICE_1", tile_dims=(1, 350), dither_seed=9)
    return tmp_path / "image.fits"


def test_keywords_can_replace_columns(tmp_path):
    """The standard allows ZSCALE and ZZERO as keywords. CFITSIO then takes the stored integers for floats."""
    data = np.random.default_rng(3).normal(10, 2, (50, 60)).astype(np.float32)
    columns, keywords = tmp_path / "columns.fits", tmp_path / "keywords.fits"
    fitsio.write(columns, data, compress="RICE_1", tile_dims=data.shape, qmethod="NO_DITHER")
    keywords.write_bytes(
        columns.read_bytes().replace(b"'ZSCALE  '", b"'OLD1    '").replace(b"'ZZERO   '", b"'OLD2    '")
    )
    with fits.open(columns, disable_image_compression=True) as old, fitsio.FITS(keywords, "rw") as new:
        for name in "ZSCALE", "ZZERO":
            new[1].write_key(name, old[1].data[name][0])
    images = [bolide.open(path) for path in (columns, keywords)]
    assert same_bits(*(image.cutouts([[0, 0]], *data.shape) for image in images)).all()


def test_a_saved_index_gives_the_same_pixels(path, tmp_path):
    image = bolide.open(path, cell_px=96)
    image.save_index(tmp_path / "index")
    again = bolide.open(path, index=tmp_path / "index")
    assert again.cell_px == 96
    assert same_bits(again.cutouts([[0, 0]], *image.shape), image.cutouts([[0, 0]], *image.shape)).all()


def test_an_index_leads_to_its_image(tmp_path):
    path, index = tmp_path / "images.fits", tmp_path / "index"
    images = np.random.default_rng(3).integers(0, 99, (3, 50, 60), np.int16)
    with fitsio.FITS(path, "rw") as file:
        for image in images:
            file.write(image, compress="RICE_1")
    bolide.open(path, hdu=2).save_index(index)
    image = bolide.open(path, index=index)
    assert image.hdu == 2 and (image.cutouts([[0, 0]], 50, 60) == images[1]).all()
    with pytest.raises(OSError, match="another image"):
        bolide.open(path, hdu=1, index=index)


def test_an_index_stays_small(tmp_path):
    """Images that compress well get larger cells, and in the end no states at all."""
    rng, index = np.random.default_rng(3), tmp_path / "index"
    noise, mask = rng.normal(0, 9, (500, 1000)).astype(np.int16), (rng.random((500, 1000)) < 1e-4).astype(np.uint8)
    for name, data, tile, cells in (
        ("noise", noise, (1, 1000), {64}),
        ("mask", mask, (500, 1000), {1024, 2048, 4096}),
        ("small tiles", mask, (10, 10), {64}),
    ):
        path = tmp_path / f"{name}.fits"
        fitsio.write(path, data, compress="RICE_1", tile_dims=tile)
        bolide.open(path).save_index(index)
        assert os.path.getsize(index) <= path.stat().st_size / 10, name
        image = bolide.open(path, index=index)
        assert image.cell_px in cells, name
        assert (image.cutouts([[0, 0]], *data.shape) == data).all()
    assert os.path.getsize(index) == 64


def test_many_can_save_the_same_index(path, tmp_path):
    """Jobs on shared storage that all find no index will do this."""
    index, image = tmp_path / "index", bolide.open(path)
    for _ in range(20):
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(image.save_index, [index] * 8))
        bolide.open(path, index=index)
    assert sorted(tmp_path.iterdir()) == [path, index]


def test_a_wrong_index_is_an_error(path, tmp_path):
    index, other = tmp_path / "index", tmp_path / "other.fits"
    bolide.open(path).save_index(index)
    fitsio.write(other, cfitsio(path, 1), compress="RICE_1", tile_dims=(1, 350), dither_seed=10)
    with pytest.raises(OSError, match="another image"):
        bolide.open(other, index=index)
    good = index.read_bytes()

    def read(tile):
        bolide.open(path, index=index).cutouts([[tile, 0]], 1, 350)

    for at in [*range(0, len(good), 97), len(good) - 1]:
        if (at - 64) // 8 == 7:
            continue  # the entry of a tile that has no states
        for bad in good[:at] + bytes([good[at] ^ 1]) + good[at + 1 :], good[:at]:
            index.write_bytes(bad)
            with pytest.raises(OSError):
                bolide.open(path, index=index).cutouts([[0, 0]], 100, 350)
    # Damage concerns only the tiles that it hits, and tiles cannot be exchanged.
    entry = [slice(64 + 8 * tile, 72 + 8 * tile) for tile in range(100)]
    bad = bytearray(good)
    bad[entry[20]], bad[entry[21]] = good[entry[21]], good[entry[20]]
    index.write_bytes(bad)
    read(19)
    read(23)
    for tile in 20, 21, 22:
        with pytest.raises(OSError, match=f"tile {tile}"):
            read(tile)


def test_the_index_file_is_what_its_description_says(path, tmp_path):
    """A reader that knows nothing but docs/index-format.md."""

    def checksum(start, data):
        lanes, total = [start] * 4, len(data)
        data = data + bytes(-total % 32)

        def step(value, word):
            value = (value ^ word) * 0x9E3779B97F4A7C15 % 2**64
            return (value << 32 | value >> 32) % 2**64

        for i, (word,) in enumerate(struct.iter_unpack("<Q", data)):
            lanes[i % 4] = step(lanes[i % 4], word)
        return functools.reduce(step, lanes, total)

    def numbers(data):
        number = shift = 0
        for byte in data:
            number |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                yield (number >> 1) ^ -(number & 1)
                number = shift = 0

    image = bolide.open(path)
    image.save_index(tmp_path / "index")
    data, file = (tmp_path / "index").read_bytes(), path.read_bytes()
    name, size, start, end, fingerprint, hdu, cell_px, check = struct.unpack("<8s7Q", data[:64])
    assert (name, size, hdu, cell_px, check) == (b"RLCELLS\2", len(file), 1, 64, checksum(0, data[:56]))
    assert file[start:].startswith(b"XTENSION") and fingerprint == checksum(0, file[start:end])
    first = 0
    for tile, (last, check) in enumerate(struct.iter_unpack("<2I", data[64 : 64 + 8 * 100])):
        packed = data[864 + first : 864 + last]
        first = last
        assert check == checksum(tile, packed) % 2**32
        if tile == 7:
            assert not packed
            continue
        pixel, *steps = numbers(packed)
        lengths = np.cumsum(steps[::2])
        states = np.stack([32 + np.cumsum([0, *lengths]), np.cumsum([pixel, *steps[1::2]])], axis=1)
        assert (states.astype(np.uint32) == image._tile(tile)[2]).all()


SLOW_READS = """
    #define _GNU_SOURCE
    #include <dlfcn.h>
    #include <stdlib.h>
    #include <unistd.h>
    ssize_t pread64(int file, void *to, size_t n, off64_t at) {
        ssize_t (*read)(int, void *, size_t, off64_t) = dlsym(RTLD_NEXT, "pread64");
        if (getenv("SLOW")) usleep(100000);
        return read(file, to, n, at);
    }
"""
COUNT_ROUND_TRIPS = """
import os, sys, time
import numpy as np
import bolide

def count(work, slow=True):
    if slow:
        os.environ["SLOW"] = "1"
    start = time.perf_counter()
    result = work()
    trips.append(int((time.perf_counter() - start) / 0.1))
    os.environ.pop("SLOW", None)
    return result

path, index = sys.argv[1:]
corners = np.random.default_rng(1).integers(0, (2900, 900), (64, 2))
for index in None, index:
    for threads in 1, 4:
        trips = []
        image = count(lambda: bolide.open(path, index=index, keep=False))
        count(lambda: image.cutouts(corners[:1], 64, 64, threads=threads))
        count(lambda: image.cutouts(corners, 64, 64, threads=threads))
        image = bolide.open(path, index=index, keep=False)
        count(lambda: image.cutouts(corners, 64, 64, threads=threads))
        print(*trips)
"""


@pytest.mark.skipif(shutil.which("cc") is None or sys.platform != "linux", reason="needs a C compiler and Linux")
def test_few_round_trips_on_slow_storage(tmp_path):
    """Every read takes 0.1 s: to open, for one cutout, for 64 of them, and for 64 when `open` found a fast file."""
    path, index, library = (str(tmp_path / name) for name in ("image.fits", "index", "slow.so"))
    data = np.random.default_rng(3).normal(0, 1000, (3000, 1000)).astype(np.int16)
    fitsio.write(path, data, compress="RICE_1", tile_dims=(1, 1000))
    bolide.open(path).save_index(index)
    subprocess.run(["cc", "-shared", "-fPIC", "-xc", "-o", library, "-"], input=SLOW_READS, text=True, check=True)
    command = [sys.executable, "-c", COUNT_ROUND_TRIPS, path, index]
    done = subprocess.run(command, env=os.environ | {"LD_PRELOAD": library}, capture_output=True, text=True, check=True)
    assert done.stdout.splitlines() == ["1 1 1 2"] * 2 + ["2 1 1 4"] * 2


def test_images_can_be_read_in_any_order_by_many_threads(path, tmp_path):
    expected = cfitsio(path, 1)
    bolide.open(path).save_index(tmp_path / "index")
    for index in None, tmp_path / "index":
        for _ in range(20):
            image = bolide.open(path, index=index, gap=0)

            def read(seed, image=image):
                check_cutouts(np.random.default_rng(seed), image, expected, n=2)

            with ThreadPoolExecutor(4) as pool:
                list(pool.map(read, range(8)))


def test_damage_in_a_tile_concerns_nobody_else(path, tmp_path):
    good = bolide.open(path)
    good.save_index(tmp_path / "index")
    size, data = len(good._tile(50)[1]) - PADDING, bytearray(path.read_bytes())
    at = data.find(good._tile(50)[1][:size].tobytes())
    data[at + 4 : at + size] = b"\xff" * (size - 4)
    (tmp_path / "bad.fits").write_bytes(data)
    for index in None, tmp_path / "index":
        image = bolide.open(tmp_path / "bad.fits", index=index)
        for _ in range(2):
            for rows in slice(0, 50), slice(51, 100):
                corner, height = [[rows.start, 0]], rows.stop - rows.start
                assert same_bits(image.cutouts(corner, height, 350), good.cutouts(corner, height, 350)).all()
            with pytest.raises(OSError, match="tile 50"):
                image.cutouts([[40, 0]], 20, 350)
    with pytest.raises(OSError, match="tile 50"):
        bolide.open(tmp_path / "bad.fits").build_index(threads=2)


def test_explain_counts_what_is_needed(path):
    image = bolide.open(path, cell_px=64, gap=0)
    assert image.explain([[10, 64]], 20, 64) | {"bytes": 0} == {
        "bytes": 0,
        "requests": 20,
        "cells": 20,
        "decoded_per_wanted": 1,
    }
    # Half a cell further, every row needs two cells. A second cutout in the same cells is free.
    assert image.explain([[10, 32]], 20, 64)["cells"] == 40
    assert image.explain([[10, 32], [15, 40]], 15, 64) == image.explain([[10, 32]], 20, 64) | {
        "decoded_per_wanted": 4 / 3
    }
    # The last cell of a row has 30 pixels.
    assert image.explain([[10, 320]], 1, 30)["decoded_per_wanted"] == 1
    # The rows follow each other in the file. Only the first pixel of each is not needed, because the index has it.
    everything = bolide.open(path, gap=4).explain([[0, 0]], *image.shape)
    assert everything["requests"] == 1 and everything["decoded_per_wanted"] == 1


def test_out_is_filled_in_place(path):
    image, corners = bolide.open(path), np.array([[3, 4], [90, 200]])
    out = np.zeros((2, 5, 6), np.float32)
    assert image.cutouts(corners, 5, 6, out=out) is out
    assert same_bits(out, image.cutouts(corners, 5, 6)).all()
    unaligned = np.zeros(out.nbytes + 1, np.uint8)[1:].view(np.float32).reshape(out.shape)
    for wrong in out.astype(np.float64), out[:1], out[:, ::-1], np.broadcast_to(out[:1], out.shape), unaligned:
        with pytest.raises(ValueError, match="out should be"):
            image.cutouts(corners, 5, 6, out=wrong)


def test_corners_can_be_any_integers(path):
    image, corners = bolide.open(path), np.array([[3, 4], [90, 200]])
    expected = image.cutouts(corners, 5, 6)
    unaligned = np.zeros(corners.nbytes + 1, np.uint8)[1:].view(np.int64).reshape(corners.shape)
    unaligned[:] = corners
    twice = np.repeat(corners, 2, axis=1)
    for same in corners.tolist(), corners.astype(">i4"), corners.astype(np.uint8), twice[:, ::2], unaligned:
        assert same_bits(image.cutouts(same, 5, 6), expected).all()


def test_mistakes_have_clear_errors(path, tmp_path):
    image = bolide.open(path)
    assert image.cutouts([], 5, 5).shape == (0, 5, 5)
    for corner in [-1, 0], [0, -1], [96, 0], [0, 346], [2**62, 0]:
        with pytest.raises(ValueError, match="reaches out of the image"):
            image.cutouts([corner], 5, 5)
    for size in (0, 5), (5, 0), (101, 5), (5, 351):
        with pytest.raises(ValueError, match="do not fit"):
            image.cutouts([[0, 0]], *size)
    for corners in [1, 2], [[1.0, 2.0]], [[1, 2, 3]]:
        with pytest.raises(ValueError, match="corners should be"):
            image.cutouts(corners, 5, 5)
    with pytest.raises(ValueError, match="cell_px"):
        bolide.open(path, cell_px=50)
    with pytest.raises(FileNotFoundError):
        bolide.open(tmp_path / "nothing.fits")
    with pytest.raises(ValueError, match="hdu"):
        bolide.open(path, hdu=-1)
    with pytest.raises(OSError, match="HDU 0"):
        bolide.open(path, hdu=0)
    with pytest.raises(OSError, match="2 HDUs"):
        bolide.open(path, hdu=2)
    (tmp_path / "other.fits").write_bytes(path.read_bytes().replace(b"RICE_1  ", b"BZIP2_1 "))
    with pytest.raises(OSError, match="BZIP2_1"):
        bolide.open(tmp_path / "other.fits")


def test_cell_batch(path):
    image = bolide.open(path, cell_px=64)
    batch = image.cell_batch([3, 90, 3], [0, 4, 1])
    assert (batch.bytepix, batch.block, batch.n_px, batch.pixels.shape) == (4, 32, 64, (3, 64))
    assert batch.start[0] == batch.start[2] != batch.start[1]
    assert len(batch.data) == batch.length[:2].sum() + 2 * PADDING
    assert batch.end_bit[0] == batch.bit[2] and batch.end_last[0] == batch.last[2]
    assert (batch.pixels[:, -1] == batch.end_last).all()
    assert image.cell_batch([5], [5]).n_px == 30
    for tiles, cells in ([3, 3], [0, 5]), ([3], [6]), ([3], [2**62]), ([3], [-1]), ([100], [0]), ([7], [0]):
        with pytest.raises(ValueError):
            image.cell_batch(tiles, cells)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_other_kernels(path, tmp_path):
    """A kernel of another library is used, and it is not trusted."""
    (tmp_path / "kernels.c").write_text("""
        #include "bolide_core.h"
        int32_t good(const rl_cell *cells, int64_t n, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                     rl_state *to) {
            return (uintptr_t)out % 64 ? -1 : rl_rice_cells_scalar(cells, n, bytepix, block, n_px, out, to);
        }
        int32_t wrong(const rl_cell *cells, int64_t n, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                      rl_state *to) {
            rl_rice_cells_scalar(cells, n, bytepix, block, n_px, out, to);
            to[n - 1].last ^= 1;
            return 0;
        }
        int32_t idle(const rl_cell *cells, int64_t n, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                     rl_state *to) { return 0; }
        int32_t one(const int32_t *in, int64_t n, const rl_scaling *how, float *out) {
            for (int64_t i = 0; i < n; i++) out[i] = 1;
            return 0;
        }
    """)
    library, include = tmp_path / "kernels.so", Path(__file__).parents[1] / "include"
    command = ["cc", "-shared", "-fPIC", f"-I{include}", "-o", library, tmp_path / "kernels.c", core.library()._name]
    subprocess.run(command, check=True)
    image = bolide.open(path, cell_px=64)
    expected = image.cutouts([[3, 100]], 64, 64)
    image.use("rice_cells", library, "good")
    assert same_bits(image.cutouts([[3, 100]], 64, 64), expected).all()
    for symbol in "wrong", "idle":
        image.use("rice_cells", library, symbol)
        with pytest.raises(OSError, match="tile 5, cell 2"):
            image.cutouts([[5, 128]], 1, 64)
        fresh = bolide.open(path)  # there is no index yet that could disagree
        fresh.use("rice_cells", library, symbol)
        with pytest.raises(OSError, match="cell 0"):
            fresh.cutouts([[8, 128]], 64, 64)
    image.use("rice_cells", library, "good")
    image.use("to_float32", library, "one")
    assert (image.cutouts([[10, 100]], 64, 64) == 1).all()
