"""Files that are packed as a whole, and what is known about those that somebody cut or damaged."""

import bz2
import gzip
import re
import warnings

import numpy as np
import pytest
from astropy.io import fits

from bolide import _native

PACKERS = {"gz": lambda file: gzip.compress(file, mtime=0), "bz2": lambda file: bz2.compress(file, 1)}


@pytest.fixture(params=PACKERS)
def packed(request, tmp_path):
    """A name, and what puts bytes of a file there after it has packed them, as far as they should go."""
    path = tmp_path / f"image.fits.{request.param}"

    def write(file, size=None):
        path.write_bytes(PACKERS[request.param](file)[:size])
        return str(path)

    return write


def file_of(*images):
    hdus = [fits.PrimaryHDU(images[0]), *(fits.ImageHDU(image) for image in images[1:])]
    return b"".join(hdu.header.tostring().encode() + padded(hdu.data.tobytes()) for hdu in hdus)


def padded(data):
    return data.ljust(-(-len(data) // 2880) * 2880, b"\0")


def warned(function, *args, **options):
    """The result of a function or its error, and how many warnings came with it, each of them about `path`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function(*args, **options)
        except RuntimeError as error:
            result = error
    text = "the end of this packed file is missing, so nobody could check its content"
    assert all(one.category is UserWarning and text in str(one.message) for one in caught)
    return result, len(caught)


NOISE = np.random.default_rng(1).integers(0, 1000, (2, 200, 300)).astype(">i2")


def test_a_cut_file_gives_what_is_there_and_one_warning(packed):
    file = file_of(*NOISE)
    for _version in range(2):
        path = packed(file, -4)
        with pytest.warns(UserWarning, match=f"^{re.escape(path)}: the end of this packed file is missing"):
            image = _native.read_image(path, 0)
        assert np.array_equal(image, NOISE[0])
        # Nobody has to hear that twice about the same version of a file, whatever is still known about it.
        assert warned(_native.read_image, path, 1)[1] == 0
        _native.forget_all_files()
        assert warned(_native.read_num_hdus, path) == (2, 0)
    path = packed(file)
    assert warned(_native.read_num_hdus, path) == (2, 0)


def test_all_ways_to_a_cut_file_have_the_warning(packed):
    file = file_of(*NOISE)
    for read in [
        lambda path: _native.read_image(path, 0),
        lambda path: _native.read_if_image(path, None),
        lambda path: _native.read_images([path], 0),
        lambda path: _native.read_stack([path], 0),
        lambda path: _native.read_padded([path], 0),
        lambda path: _native.read_window(path, 0, 1, 1, 5, 5),
        lambda path: _native.read_windows([(path, 0, 1, 1, 5, 5)]),
        lambda path: _native.cut_if_there(path, 0, [(1, 2)], 4),
        lambda path: _native.read_window(f"{path}[10:20,30:40]", 0, 0, 0, 5, 5),
        lambda path: _native.read_keys_of_files([path], 0, ["NAXIS"]),
        lambda path: _native.read_places(path),
        lambda path: _native.first_with_data(path),
        lambda path: _native.ImageReader(path),
        lambda path: _native.FitsFile(path),
    ]:
        path = packed(file, -4)
        result, count = warned(read, path)
        assert result is not None and not isinstance(result, RuntimeError)
        assert count == 1


def test_whoever_makes_errors_of_warnings_has_one_each_time(packed):
    path = packed(file_of(*NOISE), -4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(3):
            with pytest.raises(UserWarning, match="the end of this packed file"):
                _native.read_image(path, 0)
    assert warned(_native.read_num_hdus, path) == (2, 1)


def test_what_a_cut_file_lacks_is_an_error(packed):
    path = packed(file_of(*NOISE), 75_000)
    error, count = warned(_native.read_image, path, 0)
    assert "truncated" in str(error) and count == 1
    assert warned(_native.read_shape, path, 0) == ((16, (200, 300)), 0)
    error, count = warned(_native.read_shape, path, 1)
    assert isinstance(error, RuntimeError) and count == 0


def test_no_wrong_bit_is_silent(packed):
    image = np.arange(12, dtype=">i2").reshape(3, 4)
    file = file_of(image)
    path = packed(file)
    with open(path, "rb") as whole:
        whole = whole.read()
    silent = 0
    for bit in range(8 * len(whole)):
        damaged = bytearray(whole)
        damaged[bit // 8] ^= 1 << bit % 8
        with open(path, "wb") as damaged_file:
            damaged_file.write(damaged)
        result, count = warned(_native.read_image, path, 0)
        if not isinstance(result, RuntimeError) and count == 0:
            assert np.array_equal(result, image), bit
            silent += 1
    # Some bits hold a time, or who made the file.
    assert silent < 100


def test_a_damaged_file_is_the_same_plain_and_packed(tmp_path):
    header, card = type("Header", (dict,), {}), type("Card", (tuple,), {})
    questions = [
        _native.read_num_hdus,
        _native.first_with_data,
        _native.read_places,
        lambda path: [kind for kind, _header in _native.read_headers(path, header, card)],
        lambda path: _native.find_hdu(path, "nothing"),
        *(lambda path, hdu=hdu: _native.read_image(path, hdu).tolist() for hdu in range(4)),
    ]
    plain, packed = str(tmp_path / "file.fits"), str(tmp_path / "file.fits.gz")
    whole = file_of(np.zeros(0, ">i2"), *(np.arange(12 * i, dtype=">i2").reshape(3, 4 * i) for i in (1, 2, 3)))
    random = np.random.default_rng(2)
    changed = [whole[: random.integers(len(whole))] for _ in range(150)] + [whole[: 2880 * i] for i in range(1, 9)]
    for _ in range(300):
        file = bytearray(whole)
        file[80 * random.integers(len(whole) // 80) + random.integers(30)] = random.choice(list(b" '0123456789-=TFN\0"))
        changed.append(bytes(file))
    errors = 0
    for file in changed:
        for path, bytes_of_file in [(plain, file), (packed, gzip.compress(file, 0))]:
            with open(path, "wb") as out:
                out.write(bytes_of_file)
        for question in questions:
            (ours, count), (theirs, _) = warned(question, packed), warned(question, plain)
            assert str(ours).replace(packed, plain) == str(theirs) and count == 0
            errors += isinstance(ours, RuntimeError)
    assert errors > 500
