"""HDUs by their names, and what is in a file."""

import functools
import re

import fitsio
import numpy as np
import pytest

import bolide

open_image = functools.partial(bolide.open, framework="numpy")
TABLE = np.zeros(3, dtype=[("a", "i4"), ("b", "f8")])


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "image.fits"
    with fitsio.FITS(path, "rw") as file:
        file.write(np.full((10, 12), 1, "i2"), extname="SCI", extver=1)
        file.write(TABLE, extname="mask")
        file.write(np.full((10, 12), 3, "i4"), extname="Mask ", compress="GZIP_2")
        file.write(np.full((5, 10, 12), 4, "f4"), extname="SCI", extver=2)
        file.write(np.full((10, 12), 5, "i2"), header={"HDUNAME": "ERR", "BSCALE": 0.5}, compress="RICE_1")
        file.write(np.full(7, 32768 + 6, "u2"), extname="LINE", extver=3)
    return path


def test_an_hdu_has_a_name_and_a_version(path):
    for hdu, number in {
        "SCI": 0,
        "sci ": 0,
        ("SCI", 0): 0,  # any version, as in CFITSIO
        ("Sci", np.int64(2)): 3,
        "MASK": 2,  # the table with this name is no image
        ("mask", 1): 2,  # which is the version of an HDU that does not say
        "err": 4,
        "LINE": 5,
        4: 4,
    }.items():
        for file in path, path.read_bytes(), path.open("rb"):
            image = open_image(file, hdu=hdu)
            assert image.hdu == number and image.read(raw=True).flat[0] == number + 1, hdu


def test_a_name_without_an_image_is_an_error_that_lists_all(path):
    listed = (
        '. The HDUs are 0 "SCI" of version 1: an image of 10 x 12, 1 "mask": a table, 2 "Mask": an image of 10 x 12, '
        '3 "SCI" of version 2: an image of 5 x 10 x 12, 4 "ERR": an image of 10 x 12, '
        '5 "LINE" of version 3: an image of 7'
    )
    for hdu, text in {
        "DQ": f'there is no image "DQ"{listed}',
        ("SCI", 3): f'there is no image "SCI" of version 3{listed}',
        1: f"HDU 1 is not an image{listed}",
        6: f"the file ends after 6 HDUs, without HDU 6{listed}",
    }.items():
        with pytest.raises(OSError, match=re.escape(f"{path}: {text}") + "$"):
            open_image(path, hdu=hdu)
    with pytest.raises(ValueError, match="the name of an HDU cannot be empty"):
        open_image(path, hdu=" ")
    with pytest.raises(ValueError, match="give neither its number nor its header"):
        open_image(path, hdu="SCI", header=0)


def test_errors_list_only_the_first_of_many_hdus(tmp_path):
    header = b"".join(card.ljust(80) for card in (b"XTENSION= 'IMAGE   '", b"BITPIX  = 8", b"NAXIS   = 0", b"END"))
    first = header.replace(b"XTENSION= 'IMAGE   '", b"SIMPLE  = T         ")
    (tmp_path / "image.fits").write_bytes(first.ljust(2880) + header.ljust(2880) * 999)
    with pytest.raises(OSError, match="ends after 1000 HDUs, without an image. .* 19: no pixels, more$"):
        open_image(tmp_path / "image.fits")


def test_an_index_can_be_about_a_name(path, tmp_path):
    index = tmp_path / "index"
    open_image(path, hdu=4).save_index(index)
    for hdu in None, 4, "ERR", ("err", 1):
        assert open_image(path, hdu=hdu, index=index).hdu == 4
    for hdu, name in {"SCI": '"SCI"', ("ERR", 2): '"ERR" of version 2'}.items():
        with pytest.raises(OSError, match=f"the index is about HDU 4, which is not {name}$"):
            open_image(path, hdu=hdu, index=index)
    with pytest.raises(OSError, match="it is about HDU 4, and not HDU 2$"):
        open_image(path, hdu=2, index=index)


def test_a_name_counts_again_after_a_change(path, tmp_path):
    """Another program writes the file again, and the image with this name is elsewhere in the new one."""

    def content(pixels, more):
        path.unlink(missing_ok=True)
        with fitsio.FITS(path, "rw") as file:
            file.write(np.zeros((4, 5), "i2"), extname="REF")
            file.write(np.zeros((more, 5), "i2"), extname="OTHER")
            file.write(np.full((6, 7), pixels, "i2"), extname="SCI")
        return path.read_bytes()

    path = tmp_path / "changing.fits"
    old, new = content(1, 1), content(2, 9999)
    path.write_bytes(old)
    image = open_image(path, hdu="SCI")
    assert (image.read() == 1).all()
    path.write_bytes(new)
    assert (image.read() == 2).all()
