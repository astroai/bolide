"""Find the image of each object of a catalogue, and write all cutouts into one file.

    python cutouts_for_a_catalogue.py                                       # with a sky that it makes itself
    python cutouts_for_a_catalogue.py catalogue.csv stk-1.fits stk-2.fits   # with your files
    python cutouts_for_a_catalogue.py --size 128 --hdu SCI --ra RAJ2000 --dec DEJ2000 --keep type cat.fits stk-*.fits
    python cutouts_for_a_catalogue.py --keep label --out list.csv cat.fits stk-*.fits    # the list that train.py reads

The catalogue can be any table that astropy reads, with positions in degrees. Each object comes from the image in which
it is the farthest from an edge. Pixels that this image does not have are NaN. An object that is in none of the images
gets no cutout.

The file, cutouts.fits, has the cutouts as one image of shape (n, size, size), and a table with a row for each of them:
`row`, which is its row in the catalogue, `image`, its pixel `y` and `x` there, and the columns of the catalogue that
`--keep` names. If `--out` ends with .csv, that is only the table, and no pixel is read. It needs NumPy and astropy.
"""

import argparse
import math
import warnings

import numpy as np
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import bolide


def choose(images, hdu, sky):
    """For each position, the number of the best image, or -1, and its pixel (y, x) there."""
    chosen = np.full(len(sky), -1)
    centres = np.zeros((len(sky), 2), "i8")
    depth = np.full(len(sky), -0.5)  # pixels to the nearest edge. The outermost pixel reaches half a pixel beyond 0
    for number, path in enumerate(images):
        with bolide.open(path, hdu=hdu, framework="numpy") as image:
            height, width = image.shape[-2:]
            x, y = WCS(image.header).celestial.world_to_pixel(sky)
        to_edge = np.min([y, x, height - 1 - y, width - 1 - x], axis=0)
        is_better = to_edge > depth  # also False for NaN, which stands for positions on the other side of the sky
        chosen[is_better], depth[is_better] = number, to_edge[is_better]
        centres[is_better] = np.rint(np.stack((y, x), axis=1)[is_better])
    return chosen, centres


def cut(images, hdu, chosen, centres, size):
    """The cutouts, in the order of the positions."""
    cutouts = np.empty((len(chosen), size, size), "f4")
    for number, path in enumerate(images):
        here = np.flatnonzero(chosen == number)
        with bolide.open(path, hdu=hdu, framework="numpy") as image:
            # One call for all positions of an image. Each corner is the lowest pixel (y, x) of its cutout.
            cutouts[here] = image.cutouts(centres[here] - size // 2, size, size, fill=math.nan)
    return cutouts


def make(catalogue, images, out="cutouts.fits", hdu=None, size=64, ra="ra", dec="dec", keep=()):
    warnings.simplefilter("ignore", units.UnitsWarning)  # about units of other columns
    table = Table.read(catalogue)
    sky = SkyCoord(table[ra], table[dec], unit=units.deg)
    chosen, centres = choose(images, hdu, sky)
    rows = np.flatnonzero(chosen >= 0)
    chosen, centres = chosen[rows], centres[rows]
    of_each = Table({"row": rows, "image": np.array(images, str)[chosen], "y": centres[:, 0], "x": centres[:, 1]})
    for name in keep:
        of_each[name] = table[name][rows]
    if out.endswith(".csv"):
        of_each.write(out, overwrite=True)
        print(f"{out}: {len(rows)} of {len(table)} objects")
        return
    cutouts = cut(images, hdu, chosen, centres, size)
    fits.HDUList([fits.PrimaryHDU(cutouts), fits.table_to_hdu(of_each)]).writeto(out, overwrite=True)

    at_edges = np.isnan(cutouts).any(axis=(1, 2)).sum()
    print(f"{out}: {len(rows)} cutouts of {len(table)} objects. {at_edges} of them have missing pixels.")
    look(out)


def look(path):
    """What a training does with this file: any cutouts in any order, and their rows in the table."""
    with bolide.open(path, framework="numpy") as image:
        some = np.random.default_rng(1).permutation(image.shape[0])[:3]
        batch = image.read([(one, 0, 0) for one in some], (1, *image.shape[1:]))[:, 0]
    table = Table.read(path, hdu=1)[some]
    print(f"A batch of shape {batch.shape} from it:")
    print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("catalogue", nargs="?")
    parser.add_argument("images", nargs="*")
    parser.add_argument("--out", default="cutouts.fits")
    parser.add_argument("--hdu", help="the name or the number of the image in each file")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--ra", default="ra")
    parser.add_argument("--dec", default="dec")
    parser.add_argument("--keep", default="", help="columns of the catalogue, with commas between them")
    options = parser.parse_args()
    options.keep = options.keep.split(",") if options.keep else []
    if options.catalogue is None:
        import made_up_sky

        sky = made_up_sky.survey()
        options.catalogue, options.images, options.keep = sky.catalogue, sky.images, ["label"]
    if options.hdu and options.hdu.isdigit():
        options.hdu = int(options.hdu)
    make(**vars(options))
