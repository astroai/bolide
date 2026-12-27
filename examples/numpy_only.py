"""Add up the cutouts of many faint objects with NumPy, to see what none of them shows alone.

    python numpy_only.py                             # with an image that it makes itself
    python numpy_only.py image.fits positions.csv    # with yours, and a line `y,x` for each object, from 0 on

It takes a batch of cutouts at a time into the same memory, so any number of objects will do. Numbers have 64 bits,
because sums of many float32 lose digits.
"""

import math
import sys

import numpy as np

import bolide

SIZE = 33  # odd, so that one pixel is in the middle
BATCH = 256


def stacked(path, centres):
    """The mean of the cutouts around these pixels (y, x). Missing pixels do not count."""
    total, count = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE), "i8")
    room = np.empty((BATCH, SIZE, SIZE), "f8")
    corners = np.asarray(centres) - SIZE // 2
    with bolide.open(path, framework="numpy") as image:
        for first in range(0, len(corners), BATCH):
            some = corners[first : first + BATCH]
            cutouts = room[: len(some)]
            image.cutouts(some, SIZE, SIZE, out=cutouts, dtype="float64", threads=4, fill=math.nan)
            total += np.nansum(cutouts, axis=0)
            count += np.isfinite(cutouts).sum(axis=0)
    return total / count


def make(objects=2000):
    """An image with objects that are fainter than its noise, and where they are."""
    import made_up_sky

    path, rng = made_up_sky.FOLDER / "faint.fits", np.random.default_rng(2)
    pixels = rng.normal(0, 1, (1000, 1200))
    centres = np.stack((rng.integers(0, 1000, objects), rng.integers(0, 1200, objects)), axis=1)
    pixels[tuple(centres.T)] += 0.5
    made_up_sky.write_fits(path, (pixels.astype("f4"), {}))
    return path, centres


if __name__ == "__main__":
    if len(sys.argv) == 3:
        path, centres = sys.argv[1], np.loadtxt(sys.argv[2], "i8", delimiter=",", skiprows=1, ndmin=2)
    else:
        path, centres = make()
    mean = stacked(path, centres)
    middle = mean[SIZE // 2, SIZE // 2]
    others = np.delete(mean.ravel(), mean.size // 2)
    print(f"The mean of {len(centres)} cutouts: {middle:.2f} in the middle, and {others.std():.2f} of noise around it")
