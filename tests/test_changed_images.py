"""Pixels that take the place of others in a file. A reader finds the values that were given, or there is an error."""

import math
from fractions import Fraction

import numpy as np
import pytest
from astropy.io import fits

from bolide import _native

TYPES = ["?", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8", ">i2", ">u8", ">f4"]
WHOLE = {0, 1, 2, 14, 1000, 2**53 + 1}
WHOLE |= {sign * (2**bits + more) for bits in (7, 8, 15, 16, 31, 32, 63, 64) for sign in (-1, 1) for more in (-1, 0, 1)}
REAL = [0.5, 1.5, 2.5, -0.5, 0.1, -32.0, 77.0, 127.5, 65535.4, 2.0**63 - 1024, 2.0**64 - 2048, 65504.0]
REAL += [3.4e38, 3.5e38, -3.5e38, 1e300, 1e-300, math.nan, math.inf, -math.inf]
STORED = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
# BSCALE, BZERO and BLANK. The first one is that of the types that FITS does not have.
MEANINGS = [(1, {8: -128, 16: 2**15, 32: 2**31, 64: 2**63}, None), (1, 0, None), (1, 0, 77), (1, 5, None)]
MEANINGS += [(1, -(2**40), None), (0.5, 10, 77), (2, -7.25, None), (1e-30, 0, None)]


def values_of(dtype):
    """Values that numbers of this type have exactly, among them the first and the last one."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return [False, True]
    if dtype.kind in "iu":
        return sorted(value for value in WHOLE if np.iinfo(dtype).min <= value <= np.iinfo(dtype).max)
    values = [*REAL, *map(float, sorted(WHOLE)), float(np.finfo(dtype).max)]
    return [value for value in values if value != value or float(dtype.type(value)) == value]


def in_file(value, bitpix, scale, zero, blank):
    """The number that stands for a value in the file, or None if there is none."""
    is_plain = (scale, zero) == (1, 0)
    if bitpix < 0:
        number = np.array([value if is_plain else (float(value) - zero) / scale]).astype(STORED[bitpix])[0].item()
        return number if math.isfinite(number) or not math.isfinite(value) else None
    if value != value:
        return blank
    number = value if scale == 1 else (float(value) - zero) / scale
    if math.isinf(number):
        return None
    # Without a scale, every digit counts.
    number = round(number) - (zero if scale == 1 else 0)
    limits = np.iinfo(STORED[bitpix])
    # What reads as NaN is not the number that was given. Integers have no other way to say that a pixel has no value.
    is_hidden = isinstance(value, float) and number == blank
    return number if limits.min <= number <= limits.max and not is_hidden else None


def meaning(number, scale, zero, blank):
    """The value that a reader finds."""
    if number == blank or not math.isfinite(number):
        return math.nan if number == blank else number
    return float(Fraction(number) * Fraction(scale) + Fraction(zero))


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("bitpix", STORED)
def test_every_pair_of_types(tmp_path, bitpix):
    path, stored = str(tmp_path / "a.fits"), np.dtype(STORED[bitpix])
    for scale, zero, blank in MEANINGS:
        if bitpix < 0 and (blank or isinstance(zero, dict)):
            continue
        zero = zero[bitpix] if isinstance(zero, dict) else zero
        cards = {"BSCALE": scale, "BZERO": zero} | ({"BLANK": blank} if blank else {})
        _native.write_file(path, [{"data": np.zeros((1, 80), stored), "header": cards}], replace=True)
        for dtype in TYPES:
            which = (dtype, scale, zero, blank)
            before = open(path, "rb").read()
            wanted = [(value, in_file(value, bitpix, scale, zero, blank)) for value in values_of(dtype)]
            for value in [value for value, number in wanted if number is None]:
                with pytest.raises(ValueError, match="stored range|BLANK"):
                    _native.write_box(path, 0, [0, 0], np.array([[value]], dtype))
                    pytest.fail(f"{value} in {which}")
            assert open(path, "rb").read() == before, which
            wanted = [(value, number) for value, number in wanted if number is not None]
            values, numbers = [value for value, _ in wanted], [number for _, number in wanted]
            _native.write_box(path, 0, [0, 0], np.array([values], dtype))
            found = np.fromfile(path, stored, len(numbers), offset=2880)
            assert np.array_equal(found, np.array(numbers, stored), equal_nan=bitpix < 0), which
            means = np.array([meaning(number, scale, zero, blank) for number in numbers])
            for pixels in (_native.read_image(path, 0), fits.getdata(path)):
                pixels = np.asarray(pixels)[0, : len(values)]
                same = means.astype(pixels.dtype) if pixels.dtype.kind == "f" else means
                assert np.allclose(pixels.astype("f8"), same, 1e-6, 1e-6, equal_nan=True), which
