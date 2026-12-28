"""HDUs by their names, and what is in a file."""

import functools
import re
import sys
import tomllib
from pathlib import Path

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import bolide
from bolide import cli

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


def test_info_and_open_agree_about_names_and_versions(tmp_path):
    """Two quotes on a card are one in the name, and a version can have a decimal point."""
    cards = "BITPIX  = 8", "NAXIS   = 1", "NAXIS1  = 1", "PCOUNT  = 0", "GCOUNT  = 1"
    names = "O''Brien", "O", "it''s''", "''", "''''q''", "a'' / b"
    data, expected = b"", []
    for number, name in enumerate(names):
        first = "XTENSION= 'IMAGE   '" if number else "SIMPLE  = T"
        header = [first, *cards, f"EXTNAME = '{name}' / a name", f"EXTVER  = {number}.", "END"]
        data += "".join(card.ljust(80) for card in header).ljust(2880).encode() + bytes([number]).ljust(2880, b"\0")
        expected.append((name.replace("''", "'"), number))
    assert [(hdu.name, hdu.version) for hdu in bolide.info(data)] == expected
    for number, (name, version) in enumerate(expected):
        assert open_image(data, hdu=name).read() == open_image(data, hdu=(name, version)).read() == number
    with pytest.raises(OSError, match="no image \"it's\"\\. The HDUs are 0 \"O'Brien\" of version 0: .*, 3 \"'\" of ver"):
        open_image(data, hdu="it's")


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


def test_info_says_what_is_in_a_file(path, tmp_path, capsys):
    hdus = bolide.info(path)
    assert [tuple(hdu) for hdu in hdus] == [
        (0, "SCI", 1, "image", (10, 12), "int16", None),
        (1, "mask", 1, "table", (3, 2), None, None),
        (2, "Mask", 1, "image", (10, 12), "int32", "GZIP_2"),
        (3, "SCI", 2, "image", (5, 10, 12), "float32", None),
        (4, "ERR", 1, "image", (10, 12), "float32", "RICE_1"),
        (5, "LINE", 3, "image", (7,), "uint16", None),
    ]
    assert hdus[4]._fields == ("number", "name", "version", "kind", "shape", "type", "compression")
    for hdu in hdus:
        if hdu.kind == "image":
            image = open_image(path, hdu=hdu.number)
            assert (hdu.shape, hdu.type, hdu.compression) == (image.shape, image.read().dtype.name, image.compression)
    assert cli.main(["info", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split() for line in lines[1:4]] == [
        "1 mask table 3 rows, 2 columns".split(),
        "2 Mask image 10 x 12 int32 GZIP_2".split(),
        "3 SCI, 2 image 5 x 10 x 12 float32".split(),
    ]


def test_info_has_no_type_for_what_nobody_can_read(path, tmp_path, capsys):
    fitsio.write(tmp_path / "empty.fits", TABLE)
    assert tuple(bolide.info(str(tmp_path / "empty.fits"))[0]) == (0, None, 1, "image", (), None, None)
    fitsio.write(tmp_path / "cut.fits", np.zeros((99, 99), "i2"), compress="RICE_1")
    content = (tmp_path / "cut.fits").read_bytes()
    (tmp_path / "cut.fits").write_bytes(content[: len(content) - 2880])
    assert tuple(bolide.info(tmp_path / "cut.fits")[1]) == (1, None, 1, "image", (99, 99), None, "RICE_1")
    (tmp_path / "text.fits").write_text("no image")
    with pytest.raises(FileNotFoundError):
        bolide.info(tmp_path / "nothing.fits")
    with pytest.raises(OSError, match="text.fits"):
        bolide.info(tmp_path / "text.fits")
    with pytest.raises(
        TypeError, match="path should be the name of a file, a file that is open, or the bytes of one, and not 5"
    ):
        bolide.info(5)
    assert cli.main(["info", str(tmp_path / "text.fits"), str(path)]) == 2
    out, error = capsys.readouterr()
    assert out.startswith(f"{path}\n   0  SCI") and error.startswith("no answer: ") and "Traceback" not in error


def test_info_shows_images_that_nobody_can_read(tmp_path):
    """The standard allows 999 axes, and no reader here has more than 9. The HDUs around such an image are fine."""
    many = fits.ImageHDU(np.ones((3, *[1] * 11, 2), "i2"), name="MANY")
    fits.HDUList([fits.PrimaryHDU(), many, fits.ImageHDU(np.ones((3, 4), "i2"))]).writeto(tmp_path / "axes.fits")
    assert [(hdu.shape, hdu.type) for hdu in bolide.info(tmp_path / "axes.fits")] == [
        ((), None),
        ((3, *[1] * 11, 2), None),
        ((3, 4), "int16"),
    ]
    with pytest.raises(OSError, match="NAXIS = 13, but an image can have 9 axes at most"):
        open_image(tmp_path / "axes.fits", hdu="MANY")


def test_info_counts_the_rows_that_a_compressed_table_stands_for(tmp_path):
    path = tmp_path / "table.fits"
    cards = {"ZTABLE": True, "ZTILELEN": 400, "ZNAXIS1": 12, "ZNAXIS2": 1000, "ZPCOUNT": 0, "EXTVER": "new"}
    cards |= {"ZFORM1": "1J", "ZCTYP1": "RICE_1", "ZFORM2": "1D", "ZCTYP2": "GZIP_2"}
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(TABLE, fits.Header(cards), name="CAT")]).writeto(path)
    assert tuple(bolide.info(path)[1]) == (1, "CAT", 1, "table", (1000, 2), None, "GZIP_2, RICE_1")


def test_damage_makes_info_fail_with_the_name_of_the_file(tmp_path):
    fitsio.write(tmp_path / "image.fits", TABLE, extname="CAT")
    content = (tmp_path / "image.fits").read_bytes()
    for old, new in (
        (b"NAXIS   =", b"NIXAS   ="),
        (b"TFORM1  = 'J", b"TFORM1  = '?"),
        (b"NAXIS2  =     ", b"NAXIS2  =    -"),
    ):
        assert old in content[2880:]
        (tmp_path / "image.fits").write_bytes(content[:2880] + content[2880:].replace(old, new, 1))
        with pytest.raises(OSError, match="image.fits"):
            bolide.info(tmp_path / "image.fits")


def test_the_package_knows_its_version():
    project = Path(__file__).parents[1] / "pyproject.toml"
    assert bolide.__version__ == tomllib.loads(project.read_text())["project"]["version"]
    assert {"Image", "__version__", "cutouts", "info", "keep_unpacked", "open"} <= {
        *dir(bolide)
    } and "info" in sys.modules["bolide"].__all__
