"""The core against CFITSIO: survey images, random synthetic files, saved indexes, and kernels from other libraries."""

import os
import shutil
import subprocess
import warnings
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
    on_disk = bolide.open(path, hdu, index=tmp_path / "index", readers=4)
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
    if rng.random() < 0.4:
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
        options = {"cell_px": int(rng.choice([32, 128, 1024])), "readers": int(rng.choice([0, 0, 2]))}
        check_cutouts(rng, bolide.open(path, **options), cfitsio(path, 1))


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
    image = bolide.open(path, cell_px=64)
    image.save_index(tmp_path / "index")
    again = bolide.open(path, index=tmp_path / "index")
    assert again.cell_px == 64
    assert same_bits(again.cutouts([[0, 0]], *image.shape), image.cutouts([[0, 0]], *image.shape)).all()


def test_a_wrong_index_is_an_error(path, tmp_path):
    index, other = tmp_path / "index", tmp_path / "other.fits"
    bolide.open(path).save_index(index)
    fitsio.write(other, cfitsio(path, 1), compress="RICE_1", tile_dims=(1, 350), dither_seed=10)
    with pytest.raises(OSError, match="another image"):
        bolide.open(other, index=index)
    good = index.read_bytes()
    for at in [*range(0, len(good), 97), len(good) - 1]:
        index.write_bytes(good[:at] + bytes([good[at] ^ 1]) + good[at + 1 :])
        with pytest.raises(OSError):
            bolide.open(path, index=index)
        index.write_bytes(good[:at])
        with pytest.raises(OSError):
            bolide.open(path, index=index)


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
    for codec in "GZIP_1", "GZIP_2", "PLIO_1", "HCOMPRESS_1":
        fitsio.write(tmp_path / f"{codec}.fits", np.ones((20, 20), np.int16), compress=codec, tile_dims=(10, 20))
        with pytest.raises(OSError, match=codec):
            bolide.open(tmp_path / f"{codec}.fits")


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
    image.use("rice_cells", library, "good")
    image.use("to_float32", library, "one")
    assert (image.cutouts([[10, 100]], 64, 64) == 1).all()
