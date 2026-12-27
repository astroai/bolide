"""Images of a sky that does not exist, for examples that get no files of yours. It needs NumPy only.

    python made_up_sky.py        # writes everything into the folder made-up-sky

The other examples import this file. Nothing here has to do with bolide, and you need none of it for your own images.
"""

import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

FOLDER = Path("made-up-sky")
SIDE = 800  # pixels of an image on each side
SCALE = 0.5 / 3600  # degrees for a pixel
CENTRES = [(150.0, 2.2), (150.09, 2.2), (150.045, 2.29)]  # of the images, which overlap
STAR, GALAXY = 0, 1
WIDTHS = 1.2, 2.6  # pixels, of a star and of a galaxy


class Sky(NamedTuple):
    images: list[Path]  # each has the HDUs SCI and MASK
    catalogue: Path  # a line `ra,dec,label,flux` for each object, also for some outside of all images
    positions: Path  # a line `image,y,x,label` for each object in each image, with its pixel counted from 0


def survey(folder=FOLDER, objects=1500, seed=1):
    """Write three images that overlap, and a catalogue of the stars and galaxies in them."""
    folder, rng = Path(folder), np.random.default_rng(seed)
    ra, dec = rng.uniform(149.93, 150.16, objects), rng.uniform(2.13, 2.36, objects)
    label, flux = rng.integers(0, 2, objects), 10 ** rng.uniform(2.8, 4, objects)
    images, positions = [], []
    for number, centre in enumerate(CENTRES):
        x, y = pixels_of(ra, dec, centre)
        pixels = rng.normal(100, 1, (SIDE, SIDE))
        for one in range(objects):
            add(pixels, x[one], y[one], WIDTHS[label[one]], flux[one])
        mask = np.zeros((SIDE, SIDE), "i4")
        for column in rng.integers(0, SIDE, 12):  # a detector has some bad columns
            pixels[:, column], mask[:, column] = 60000, 1
        images.append(folder / f"field-{number}.fits")
        cards = {"EXTNAME": "SCI", "OBJECT": f"field {number}", **wcs_of(centre)}
        write_fits(images[-1], (None, {}), (pixels.astype("f4"), cards), (mask, {"EXTNAME": "MASK"}))
        is_inside = (0 <= np.rint(x)) & (np.rint(x) < SIDE) & (0 <= np.rint(y)) & (np.rint(y) < SIDE)
        for one in np.flatnonzero(is_inside):
            positions.append((images[-1], round(y[one]), round(x[one]), label[one]))
    write_csv(folder / "catalogue.csv", ("ra", "dec", "label", "flux"), zip(ra, dec, label, flux))
    write_csv(folder / "positions.csv", ("image", "y", "x", "label"), positions)
    return Sky(images, folder / "catalogue.csv", folder / "positions.csv")


def pixels_of(ra, dec, centre):
    """The column and the row of positions, counted from 0, in the projection that FITS calls TAN."""
    ra, dec, (ra_0, dec_0) = np.radians(ra), np.radians(dec), np.radians(centre)
    depth = np.sin(dec_0) * np.sin(dec) + np.cos(dec_0) * np.cos(dec) * np.cos(ra - ra_0)
    east = np.cos(dec) * np.sin(ra - ra_0) / depth
    north = (np.cos(dec_0) * np.sin(dec) - np.sin(dec_0) * np.cos(dec) * np.cos(ra - ra_0)) / depth
    middle = (SIDE - 1) / 2
    return middle - np.degrees(east) / SCALE, middle + np.degrees(north) / SCALE


def wcs_of(centre):
    """The same as cards of a header, in which the first pixel has the number 1."""
    return {
        **{"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": centre[0], "CRVAL2": centre[1]},
        **{"CRPIX1": (SIDE + 1) / 2, "CRPIX2": (SIDE + 1) / 2, "CDELT1": -SCALE, "CDELT2": SCALE},
    }


def add(pixels, x, y, width, flux):
    """Put an object into an image, if some of it is there."""
    reach = int(5 * width) + 1
    left, low = round(x) - reach, round(y) - reach
    rows, columns = (np.arange(max(first, 0), min(first + 2 * reach + 1, SIDE)) for first in (low, left))
    if len(rows) and len(columns):
        distance = (rows[:, None] - y) ** 2 + (columns - x) ** 2
        pixels[np.ix_(rows, columns)] += flux / (2 * np.pi * width**2) * np.exp(-distance / (2 * width**2))


def write_fits(path, *images):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(fits_of(*images))


def fits_of(*images):
    """The bytes of a FITS file with images that are not compressed, each of them its pixels, or None, and more cards."""
    parts = []
    for number, (pixels, more) in enumerate(images):
        kind = {"XTENSION": "IMAGE"} if number else {"SIMPLE": True}
        if pixels is None:
            pixels, sides = np.zeros(0, "u1"), {}
        else:
            sides = {f"NAXIS{axis}": side for axis, side in enumerate(reversed(pixels.shape), 1)}
        bitpix = 8 * pixels.itemsize * (-1 if pixels.dtype.kind == "f" else 1)
        count = {"PCOUNT": 0, "GCOUNT": 1} if number else {}
        cards = {**kind, "BITPIX": bitpix, "NAXIS": len(sides), **sides, **count, **more}
        header = "".join(f"{name:8}= {value_of(value)}".ljust(80) for name, value in cards.items()) + "END"
        parts.append(blocks(header.encode(), b" "))
        parts.append(blocks(pixels.astype(pixels.dtype.newbyteorder(">")).tobytes(), b"\0"))
    return b"".join(parts)


def blocks(data, filler):
    """Everything in a FITS file takes a multiple of 2,880 bytes."""
    return data.ljust(-(-len(data) // 2880) * 2880, filler)


def value_of(value):
    if isinstance(value, str):
        return f"'{value:8}'"
    return f"{'FT'[value] if isinstance(value, bool) else value!s:>20}"


def write_csv(path, names, rows):
    with open(path, "w", newline="") as file:
        csv.writer(file).writerows([names, *rows])


if __name__ == "__main__":
    print(*survey(), sep="\n")
