"""Files that other people test their readers with, and small ones that are odd in the same way as theirs.

The files of others are those that Astropy brings with it. Many more, from the packages of other projects, from missions
and from the first tapes with FITS files, have shown what the small files here are about. Each of them says where one
meets that.
"""

from pathlib import Path

import numpy as np
import pytest

import bolide
from bolide import _native

fits = pytest.importorskip("astropy.io.fits")
pytest.importorskip("pyarrow")

from against_astropy import differences

FILES = Path(fits.__file__).parent / "tests" / "data"

# What is different on purpose, or is no fault of ours.
KNOWN = {
    "group_invalid.fits": "Astropy shows another header than the file has, to make random groups of it",
    "lzw.fits.Z": "Astropy needs one more package for files of compress",
    "memtest.fits": "Astropy fails with a DATASUM that is a text of blanks",
    "verify.fits": "Astropy accepts an extension whose second card is not BITPIX, and CFITSIO does not",
}


@pytest.fixture(autouse=True)
def numpy_arrays():
    _native.set_library("numpy")
    yield
    _native.set_library(None)


@pytest.mark.parametrize("path", sorted(FILES.rglob("*.fits*")), ids=lambda path: path.name)
def test_files_of_astropy(path):
    if path.name in KNOWN:
        pytest.skip(KNOWN[path.name])
    found = differences(path)
    assert not found, "\n".join(found[:20])


def cards(*lines):
    """A header with these cards, as bytes."""
    text = "".join(f"{line:80}" for line in (*lines, "END"))
    return f"{text:{-(-len(text) // 2880) * 2880}}".encode("latin-1")


def block(data, fill=b"\0"):
    return data.ljust(-(-len(data) // 2880) * 2880, fill)


EMPTY = cards("SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0")


def table(kind, width, rows, *more, heap=0):
    """The header of a table."""
    return cards(
        f"XTENSION= '{kind:8}'",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        f"NAXIS1  = {width:20}",
        f"NAXIS2  = {rows:20}",
        f"PCOUNT  = {heap:20}",
        "GCOUNT  =                    1",
        *more,
    )


def write(tmp_path, *parts):
    path = tmp_path / "odd.fits"
    path.write_bytes(b"".join(parts))
    return str(path)


def header(path, number=0):
    return [tuple(card) for card in _native.parse_header(_native.read_header_string(path, number), tuple, {})]


def test_several_texts_in_one_card(tmp_path):
    """The tapes that the first users of FITS wrote in 1979 and 1980 have such cards. The first text is the value."""
    first = EMPTY[:240].decode("latin-1")
    path = write(tmp_path, cards(first, "DATE    = '18/04/80' '10.11.54' 'DCWGF2T'  / DATE TIME JOBNAME"))
    assert header(path)[-1] == ("DATE", "18/04/80", "DATE TIME JOBNAME")


def test_zeros_in_the_history(tmp_path):
    """AIPS filled its cards up with zeros on some tapes."""
    path = write(tmp_path, cards(EMPTY[:240].decode("latin-1"), "HISTORY UVLOD OUTNAME='3C348'" + "\0" * 51))
    assert header(path)[-1] == ("HISTORY", "UVLOD OUTNAME='3C348'", "")
    assert bolide.info(path)[0].kind == "image"


@pytest.mark.parametrize("name", ["BINTABLE", "A3DTABLE"])
def test_the_first_name_of_binary_tables(tmp_path, name):
    """AIPS wrote A3DTABLE before the standard had chosen another name."""
    cells = np.array([(1, 1.5), (-2, 2.5)], [("a", ">i2"), ("b", ">f4")])
    path = write(
        tmp_path, EMPTY, table(name, 6, 2, "TFIELDS = 2", "TFORM1  = '1I'", "TFORM2  = '1E'"), block(cells.tobytes())
    )
    assert [column.tolist() for column in _native.Table(path, 1).read().values()] == [[1, -2], [1.5, 2.5]]


@pytest.mark.parametrize("tail", [b"", b"\0" * 2880, b" " * 2880, b"no FITS at all " * 700, b"\0" * 77])
def test_anything_behind_the_last_hdu(tmp_path, tail):
    """Tapes and some archives fill files up, and the standard allows special records there."""
    pixels = np.arange(6, dtype=">i2")
    first = cards(
        "SIMPLE  = T", "BITPIX  = 16", "NAXIS   = 2", "NAXIS1  = 3", "NAXIS2  = 2", "COMMENT numbers can be anywhere"
    )
    path = write(tmp_path, first, block(pixels.tobytes()), tail)
    assert _native.read_num_hdus(path) == len(bolide.info(path)) == 1
    assert _native.read_image(path, 0).tolist() == [[0, 1, 2], [3, 4, 5]]


def test_a_file_that_ends_with_its_numbers(tmp_path):
    """Many programs forget the zeros that fill up the last block, or somebody has cut them off."""
    cells = np.arange(5, dtype=">i4").tobytes()
    path = write(tmp_path, EMPTY, table("BINTABLE", 4, 5, "TFIELDS = 1", "TFORM1  = 'J'"), cells)
    assert _native.Table(path, 1).read()["COL1"].tolist() == [0, 1, 2, 3, 4]
    assert len(bolide.info(path)) == 2


def test_numbers_as_people_wrote_them_in_texts(tmp_path):
    """The Astronomical Data Center sold catalogues whose tables have signs far from their digits, and no points."""
    rows = [
        "- 23  12345  1.5D+02 NGC  1",
        "  7   -1.25          M 31  ",
        "      .5     -2.D-1        ",
        "+0009        3E2     *     ",
    ]
    form = "I5", "F6.2", "D9.3", "A6"
    starts = 1, 7, 13, 22
    names = "RA", "RA", "FLUX", "NAME"
    more = [f"TFIELDS = {len(form)}"]
    for i, (letter, start, name) in enumerate(zip(form, starts, names), 1):
        more += [f"TTYPE{i}  = '{name}'", f"TBCOL{i}  = {start}", f"TFORM{i}  = '{letter}'"]
    path = write(tmp_path, EMPTY, table("TABLE", 27, 4, *more), block("".join(rows).encode(), b" "))
    first, second, flux, name = _native.Table(path, 1).read().values()
    assert first.tolist() == [-23, 7, 0, 9]
    # Two digits belong behind the point that is not there, and three in the next column.
    assert second.tolist() == np.float32([123.45, -1.25, 0.5, 0]).tolist()
    assert flux.tolist() == [150, 0, -0.2, 0.3]
    assert [bytes(text).rstrip() for text in name] == [b"NGC  1", b"M 31", b"", b"*"]


def test_arrays_behind_a_gap(tmp_path):
    """Files of NRAO and of the mission ROSAT have room between the rows and the arrays, and arrays in any order."""
    rows = np.array([[2, 4], [0, 0], [1, 0], [2, 4]], ">i4").tobytes()
    heap = np.array([9, 9, 5, 6], ">i2").tobytes()
    more = "TFIELDS = 1", "TFORM1  = '1PI(2)'", "THEAP   = 100"
    data = rows.ljust(100, b"\xff") + heap
    path = write(tmp_path, EMPTY, table("BINTABLE", 8, 4, *more, heap=len(data) - len(rows)), block(data))
    numbers, ends = _native.Table(path, 1).read()["COL1"]
    assert np.asarray(ends).tolist() == [0, 2, 2, 3, 5]
    assert np.asarray(numbers).tolist() == [5, 6, 9, 5, 6]


def test_several_texts_in_a_cell(tmp_path):
    """`20A5` is how CFITSIO writes four texts of five characters, and others use TDIM."""
    cell = b"ab   cde  \0\0\0\0\0fghij"
    for form in (["TFORM1  = '20A5'"], ["TFORM1  = '20A'", "TDIM1   = '(5,4)'"]):
        path = write(tmp_path, EMPTY, table("BINTABLE", 20, 1, "TFIELDS = 1", *form), block(cell))
        texts = np.asarray(_native.Table(path, 1).read()["COL1"])
        assert texts.tobytes().replace(b"\0", b" ") == cell.replace(b"\0", b" ")
        assert _native.Table(path, 1).read_arrow(["COL1"]) is not None
