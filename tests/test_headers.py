"""Headers through the functions for FITS files, against Astropy."""

import itertools
import warnings

import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.card import Undefined
from astropy.io.fits.verify import VerifyError

from bolide import _native

VALUES = """1.D5|1.0D+05|1d5|-0|-0.0|-0.|+0|1E400|-1E400|1E-400|.5|5.|1e5|1E5 / x|1.7976931348623159E308|4.9E-324|0.1|007|+7
9223372036854775807|9223372036854775808|-9223372036854775809|123456789012345678901234567890|0.30000000000000004|T|F|  5
T / comment|T/comment|5/comment|5 /|/ only a comment||'abc'|'abc'/c|'abc' / it's a / comment|'it''s' / x|'a/b' / c|''|' '
'   lead'|'trail   '|'a'''|'''a'|(1.0, 2.0)|(1.D0,2)|( 1 , 2 ) / c|'&'|'a&'|'&&'|3.141592653589793238462643|1D-400"""
VALUES = VALUES.replace("\n", "|").split("|")
TEXTS = ["  col1   col2", " x  ", "text", "= 5", "= 'a'", "", "/ 1", "     indented"]


def cards_of(text):
    return [tuple(card) for card in _native.parse_header(text, type("Card", (tuple,), {}), {})]


def as_astropy_says(card):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        card = fits.Card.fromstring(card)
        return card.keyword, None if isinstance(card.value, Undefined) else card.value, card.comment


@pytest.mark.parametrize("start", ["KEY     = ", "HIERARCH ESO DET = ", "COMMENT ", "HISTORY ", "WITHOUT "])
def test_cards_are_what_astropy_says(start):
    for value in VALUES if "=" in start else TEXTS:
        card = f"{start}{value}".ljust(80)
        try:
            expected = as_astropy_says(card)
        except VerifyError:
            continue
        # The types have to be the same as well, and -0.0 is not 0.0.
        if card.rstrip() != "WITHOUT":
            assert repr(cards_of(card)) == repr([expected]), card


def test_tables_in_comments_keep_their_form(tmp_path):
    lines = ["step one", "  col1   col2", "     1      2", "", "end"]
    header = fits.Header([("HISTORY", line) for line in lines] + [("COMMENT", line) for line in lines])
    fits.PrimaryHDU(header=header).writeto(tmp_path / "image.fits")
    found = _native.read_header_dict(str(tmp_path / "image.fits"), 0)
    for name in "HISTORY", "COMMENT":
        assert [value for key, value, _comment in found if key == name][-5:] == lines


SCALES = None, 1, 0, -1, 2.5, 1.0000001
ZEROS = None, 0, -128, 32768, 2147483648, 9223372036854775808, -0.5
BLANKS = None, 0, -32768, 300, 10**20, 1.0


@pytest.mark.parametrize("dtype", ["u1", ">i2", ">i4", ">i8", ">f4", ">f8"])
def test_scales_are_what_astropy_says_and_scale_info_knows_them(dtype, tmp_path):
    kind = np.dtype(dtype).kind
    ends = [np.iinfo(dtype).min, np.iinfo(dtype).max] if kind != "f" else [-1.5, np.nan, np.inf]
    stored = np.array([*ends, 0, 1, 127], dtype).reshape(1, -1)
    path = str(tmp_path / "image.fits")
    for scale, zero, blank in itertools.product(SCALES, ZEROS, BLANKS):
        image = fits.PrimaryHDU(stored)
        cards = {"BSCALE": scale, "BZERO": zero, "BLANK": blank}
        header = image.header.tostring(endcard=False).rstrip()
        header = header.ljust(-(-len(header) // 80) * 80)
        header += "".join(f"{name:8}= {value}".ljust(80) for name, value in cards.items() if value is not None)
        file = (header + "END").ljust(2880).encode() + stored.tobytes().ljust(2880, b"\0")
        with open(path, "wb") as out:
            out.write(file)
        opened = _native.FitsFile(path)
        found, raw = np.asarray(opened.read_image(0)), np.asarray(opened.read_image(0, raw=True))
        changes, is_sound, by, plus = opened.scale_info(0)
        assert is_sound and (by, plus) == (1.0 if scale is None else scale, zero or 0.0), cards
        is_same = found.dtype == raw.dtype and np.array_equal(found, raw, equal_nan=kind == "f")
        # A number for missing pixels counts as a change, also when no pixel has it.
        assert changes or is_same, cards
        with np.errstate(invalid="ignore"):
            values = np.where(np.isnan(found), np.nan, raw.astype("f8") * by + plus)
        assert is_same or np.allclose(found, values, 1e-6, equal_nan=True), cards
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                expected = fits.getdata(path)
        except ValueError:
            continue  # It has no NaN for signed bytes.
        # Astropy adds in float32, where a sum around 0 has fewer digits.
        most = 1e-6 * (abs(plus) + 200)
        assert np.allclose(found.astype("f8"), expected.astype("f8"), 1e-6, most, equal_nan=True), cards
