"""Headers through the functions for FITS files, against Astropy."""

import warnings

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
