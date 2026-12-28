"""Headers through the functions for FITS files, against Astropy."""

import itertools
import math
import warnings
from random import Random

import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.card import Undefined
from astropy.io.fits.verify import VerifyError

from bolide import _native

VALUES = """1.D5|1.0D+05|1d5|-0|-0.0|-0.|+0|1E400|-1E400|1E-400|.5|5.|1e5|1E5 / x|1.7976931348623159E308|4.9E-324|0.1
007|+7|9223372036854775807|9223372036854775808|-9223372036854775809|123456789012345678901234567890
0.30000000000000004|T|F|  5|T / comment|T/comment|5/comment|5 /|/ only a comment||'abc'|'abc'/c
'abc' / it's a / comment|'it''s' / x|'a/b' / c|''|' '|'   lead'|'trail   '|'a'''|'''a'|(1.0, 2.0)|(1.D0,2)
( 1 , 2 ) / c|'&'|'a&'|'&&'|3.141592653589793238462643|1D-400"""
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


def any_value(random):
    """What can be on a card behind the `=`."""
    digits = "".join(random.choices("0123456789", k=random.choice([1, 2, 5, 17, 25])))
    point = random.randint(0, len(digits))
    real = f"{digits[:point]}.{digits[point:]}{random.choice(['', 'E', 'D+', 'e-'])}"
    real += str(random.choice([1, 5, 30, 310])) if real[-1] in "ED+e-" else ""
    # Two quotes stand for one. Astropy takes them for the end if a blank or a slash follows them.
    text = "".join(random.choices(["a", "B", " ", "''x", "/", "&", "=", "(", "1"], k=random.randint(0, 30)))
    sign = random.choice(["", "", "-", "+"])
    return random.choice(
        [sign + digits, sign + real, sign + real, f"'{text}'", f"({real}, {sign}1{digits})", "T", "F", ""]
    )


def test_random_cards_are_what_astropy_says():
    random, compared = Random(3), 0
    for _ in range(4000):
        name = random.choice(["KEY", "LONGNAME", "A-B_1", "HIERARCH ESO DET", "HIERARCH a b"])
        equals = "= " if len(name) <= 8 else random.choice([" = ", "= ", "="])
        value = any_value(random).rjust(random.choice([0, 0, 20]))
        comment = "".join(random.choices("abc /=&(1.", k=random.randint(0, 20)))
        slash = random.choice(["", " / ", "/", " /", "   /  "])
        # Some programs put the `=` right behind the name.
        width = random.choice([8, 8, 8, 0])
        card = f"{name:{width}}{equals}{value}{slash and slash + comment}"
        if len(card) > 80:
            continue
        try:
            expected = as_astropy_says(card.ljust(80))
        except VerifyError:
            continue
        assert repr(cards_of(card.ljust(80))) == repr([expected]), card
        compared += 1
    assert compared > 3000


def test_random_long_strings_are_what_astropy_says():
    """Some programs fill their texts up with blanks, and then whole cards have nothing else."""
    random = Random(5)
    for _ in range(3000):
        parts = ["".join(random.choices(["a", "b/", "''", " ", "   ", "&"], k=random.randint(0, 20))) for _ in range(4)]
        parts = [random.choice([part, "", " " * len(part), f"{part:40}"]) for part in parts[: random.randint(1, 4)]]
        # A `&` at the end of the last part belongs to the text, says the standard. Astropy drops it.
        parts[-1] = parts[-1].rstrip("& ") + random.choice(["", "  "])
        ends = [random.choice(["", "", " / note"]) for _ in parts]
        starts, more = ["KEY     = ", *["CONTINUE  "] * (len(parts) - 1)], [*["&"] * (len(parts) - 1), ""]
        cards = [f"{start}'{part}{go_on}'{end}" for start, part, go_on, end in zip(starts, parts, more, ends)]
        text = "".join(card.ljust(80) for card in cards)
        assert repr(cards_of(text)) == repr([as_astropy_says(text)]), cards


def test_quotes_that_astropy_cuts_in_two():
    """A list of names without any blank is such a text: the two quotes that stand for one are on two cards."""
    random, cut = Random(6), 0
    quotes = "'", "''", "'''", "'/'", "'&'"
    texts = ["x" * count + some + "y" * 70 for count in range(55, 75) for some in quotes]
    texts += ["".join(random.choices(["name", "'", "''", "/", "&", ","], k=100)) + "." for _ in range(1000)]
    for text in texts:
        cards = str(fits.Card("KEY", text, "note"))
        cut += any(cards[start : start + 80].count("'") % 2 for start in range(0, len(cards), 80))
        assert cards_of(cards) == [("KEY", text, "note")], cards
    assert cut > 100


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


# Cards that are twice there, elsewhere, or that hold something else than they should.
ODD = """NAXIS1  = 7|NAXIS   = 1|BITPIX  = 8|PCOUNT  = 10|PCOUNT  = 0|GCOUNT  = 2|GCOUNT  = 0|PCOUNT  = 2880
PCOUNT  = -5|PCOUNT  = 1.0|PCOUNT= 5000|pcount  = 5000|PCOUNT  = '5000'|GCOUNT  = 3.0|GROUPS  = T|GROUPS  = 'T'
ZIMAGE  = T|TFIELDS = 0|THEAP   = 9999|XTENSION= 'BINTABLE'|XTENSION= 'TABLE   '|SIMPLE  = F|BSCALE  = 2.0
BZERO   = 32768|BLANK   = 3||END     x|ENDX|END=|PCOUNT  =|PCOUNT|PCOUNT  /|NAXIS1  = junk|CONTINUE  'abc'
HIERARCH NAXIS1 = 9|HISTORY = 5"""
ODD = ODD.replace("\n", "|").split("|")
STARTS = """XTENSION= 'IMAGE   '|XTENSION= 'IUEIMAGE'|XTENSION= 'FOO     '|XTENSION=IMAGE|XTENSION= ''|XTENSION=
XTENSION= 'TABLE   '|XTENSION= 'TABLEX  '|xtension= 'IMAGE   '"""
STARTS = STARTS.replace("\n", "|").split("|")


def odd_hdu(random, number):
    dtype, bitpix = random.choice([("u1", 8), (">i2", 16), (">i4", 32), (">f4", -32)])
    shape = random.choices([0, 1, 2, 3, 5, 40], k=random.choice([0, 1, 2, 2, 3]))
    pixels = (np.arange(math.prod(shape)) % 100 + number).astype(dtype)
    cards = [random.choice(STARTS[:1] * 9 + STARTS) if number else "SIMPLE  = T", f"BITPIX  = {bitpix}"]
    cards += [f"NAXIS   = {len(shape)}", *(f"NAXIS{axis}  = {side}" for axis, side in enumerate(shape[::-1], 1))]
    for _ in range(random.choice([0, 0, 1, 2])):
        first = 3 + len(shape) if random.random() < 0.8 else 1
        cards.insert(random.randint(first, len(cards)), random.choice(ODD))
    cards += ["COMMENT"] * random.choice([0, 0, 0, 40, 150])
    header = "".join(card.ljust(80) for card in [*cards, "END"]).encode()
    data = pixels.tobytes()
    return header.ljust(-(-len(header) // 2880) * 2880) + data.ljust(-(-len(data) // 2880) * 2880, b"\0")


def answer(function, *args):
    try:
        return function(*args)
    except (RuntimeError, ValueError) as error:
        return error


def image_of(path, hdu):
    pixels = np.asarray(_native.read_image(path, hdu))
    return pixels.shape, pixels.dtype.str, pixels.tobytes()


def test_everybody_understands_an_odd_header_in_the_same_way(tmp_path):
    random, path = Random(1), str(tmp_path / "file.fits")
    agreed = refused = 0
    for _ in range(250):
        with open(path, "wb") as out:
            out.write(b"".join(odd_hdu(random, number) for number in range(3)))
        # At once, when nobody knows what is in front of it, and after somebody has looked at all of them.
        quickly = []
        for hdu in range(3):
            _native.forget_all_files()
            quickly.append(answer(image_of, path, hdu))
        answer(_native.read_num_hdus, path)
        file = answer(_native.FitsFile, path)
        for hdu, image in enumerate(quickly):
            assert str(answer(image_of, path, hdu)) == str(image)
            shape = answer(_native.read_shape, path, hdu)
            if isinstance(shape, Exception):
                assert isinstance(image, Exception), (hdu, shape)
                refused += 1
            elif "truncated" not in str(image):
                assert image[0] == (shape[1] or (0,)), (hdu, shape, image)
                assert file.hdu_type(hdu) == "IMAGE" and len(file.scale_info(hdu)) == 4
                agreed += 1
    assert agreed > 350 and refused > 70, (agreed, refused)
