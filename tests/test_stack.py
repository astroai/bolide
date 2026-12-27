"""The images of many files, read straight into one tensor."""

import numpy as np
import pytest

from bolide import _native

torch = pytest.importorskip("torch")
fits = pytest.importorskip("astropy.io.fits")

SIDES = (37, 53)


@pytest.fixture
def random():
    return np.random.default_rng(5)


def write(path, *hdus):
    first = [] if isinstance(hdus[0], fits.PrimaryHDU) else [fits.PrimaryHDU()]
    fits.HDUList([*first, *hdus]).writeto(path)
    return str(path)


def files(folder, make, count=7):
    return [write(folder / f"{i}.fits", *make(i)) for i in range(count)]


def check(stack, paths, *hdus):
    """It has what the files have one by one."""
    images = [[_native.read_image(path, hdu) for hdu in hdus] for path in paths]
    assert stack.dtype == images[0][0].dtype
    assert torch.equal(stack, torch.stack([torch.stack(ones) for ones in images]).reshape(stack.shape))


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("dtype", ["u1", "i2", "u2", "i4", "u4", "i8", "f4", "f8"])
def test_it_has_the_images_one_after_the_other(tmp_path, random, dtype, threads):
    def make(i):
        return (fits.ImageHDU(random.integers(0, 200, SIDES).astype(dtype)),)

    paths = files(tmp_path, make)
    before = _native.threads()
    _native.set_threads(threads)
    try:
        for few in (paths, paths[:1], paths[::-1], paths[:3] * 4):
            stack = _native.read_stack(few, 1)
            assert stack.shape == (len(few), *SIDES)
            check(stack, few, 1)
    finally:
        _native.set_threads(before)


def test_images_of_other_kinds(tmp_path, random):
    kinds = {
        "a row": lambda i: fits.ImageHDU(random.normal(size=70).astype("f4")),
        "a cube": lambda i: fits.ImageHDU(random.normal(size=(3, *SIDES)).astype("f4")),
        "scaled": lambda i: fits.ImageHDU(random.integers(0, 99, SIDES).astype("i2")),
        "RICE": lambda i: fits.CompImageHDU(random.integers(0, 99, SIDES).astype("i2"), compression_type="RICE_1"),
        "GZIP": lambda i: fits.CompImageHDU(random.normal(size=SIDES), compression_type="GZIP_2", quantize_level=0),
    }
    for name, make in kinds.items():
        folder = tmp_path / name
        folder.mkdir()
        hdus = [make(i) for i in range(5)]
        for i, hdu in enumerate(hdus):
            if name == "scaled":
                hdu.scale("int16", bscale=0.25, bzero=float(i))
        paths = [write(folder / f"{i}.fits", hdu) for i, hdu in enumerate(hdus)]
        stack = _native.read_stack(paths, 1)
        assert stack.shape == (5, *_native.read_image(paths[0], 1).shape)
        check(stack, paths, 1)


def test_several_hdus_of_each_file(tmp_path, random):
    def make(i):
        return [fits.ImageHDU(random.normal(size=SIDES).astype("f4"), name=band) for band in "GRI"]

    paths = files(tmp_path, make)
    for hdus in ([1, 2, 3], ["R", "I"], [3, "G"], [2]):
        stack = _native.read_stack(paths, hdus)
        assert stack.shape == (len(paths), len(hdus), *SIDES)
        check(stack, paths, *hdus)
    assert _native.read_stack(paths, "R").shape == (len(paths), *SIDES)
    assert _native.read_stack(paths, [1, "NONE"]) is None and _native.read_stack(paths, []) is None


def test_it_is_none_when_the_images_have_to_be_read_one_by_one(tmp_path, random):
    def image(shape=SIDES, dtype="f4"):
        return fits.ImageHDU(random.normal(size=shape).astype(dtype))

    good = files(tmp_path, lambda i: (image(),), 4)
    others = {
        "larger": image((37, 54)),
        "turned": image(SIDES[::-1]),
        "as many": image((53 * 37,)),
        "of another type": image(dtype="f8"),
        "without pixels": fits.ImageHDU(),
        "a table": fits.BinTableHDU.from_columns([fits.Column("A", "E", array=np.zeros(3))]),
    }
    for name, hdu in others.items():
        bad = write(tmp_path / f"{name}.fits", hdu)
        for paths in (good + [bad], [bad] + good, good[:2] + [bad] + good[2:]):
            assert _native.read_stack(paths, 1) is None, name
    short = tmp_path / "short.fits"
    short.write_bytes(open(good[0], "rb").read()[:9000])
    for bad in (str(short), str(tmp_path / "missing.fits"), good[0] + "[1]", ""):
        assert _native.read_stack([*good, bad], 1) is None and _native.read_stack([bad], 1) is None
    assert _native.read_stack([], 1) is None and _native.read_stack(good, 0) is None
    check(_native.read_stack(good, 1), good, 1)


def test_somebody_else_makes_the_room(tmp_path, random):
    paths = files(tmp_path, lambda i: (fits.ImageHDU(random.integers(0, 9, SIDES).astype("u2")),))
    asked = []

    def shared(shape, dtype):
        asked.append((shape, dtype))
        return torch.zeros(shape, dtype=getattr(torch, dtype)).share_memory_()

    stack = _native.read_stack(paths, 1, shared)
    assert asked == [((7, *SIDES), "uint16")] and stack.is_shared()
    check(stack, paths, 1)
    # It can leave it to us, and it is not asked if there is nothing to read.
    check(_native.read_stack(paths, 1, lambda shape, dtype: None), paths, 1)
    assert _native.read_stack(paths, 5, shared) is None and len(asked) == 1

    wrong = [((7, 53, 37), torch.uint16), ((7, *SIDES), torch.int16), ((6, *SIDES), torch.uint16)]
    for shape, dtype in wrong:
        with pytest.raises(ValueError, match=r"room has to give uint16 of the shape \(7, 37, 53\)"):
            _native.read_stack(paths, 1, lambda *_, shape=shape, dtype=dtype: torch.zeros(shape, dtype=dtype))
    with pytest.raises(ZeroDivisionError):
        _native.read_stack(paths, 1, lambda *_: 1 / 0)


def test_what_is_wrong_with_the_arguments():
    for paths, hdu in ((["a.fits"], 1.5), ("a.fits", 1), ([b"a.fits"], 1), ([None], 1), (["a.fits"], None)):
        with pytest.raises(TypeError):
            _native.read_stack(paths, hdu)
