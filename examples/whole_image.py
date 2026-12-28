"""Run a network over a whole image, piece by piece, and write what it finds for DS9 and TOPCAT.

    python whole_image.py                       # on an image that it makes itself
    python whole_image.py stk-r.fits.fz SCI     # on yours, with the name or the number of its HDU

It writes two files. `score.fits` is an image with the answer of the network for each pixel. It has the header of the
first image, so DS9 can lay one over the other. `found.fits` is a table for TOPCAT with the places where the score is
high, as pixels and on the sky.

The network here is a filter for stars. Put yours in its place, and make MARGIN as wide as it looks around a pixel. It
needs PyTorch and astropy.
"""

import math
import sys

import torch
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from torch import nn

import bolide

SIZE, MARGIN = 512, 8  # The answer for the outer pixels of a piece counts in the next piece, which sees what is around.
BATCH = 8


def filter_for_stars(width=1.5):
    """For white noise of 1, its answer is the significance of a star in the pixel. A flat background gives 0."""
    distance = torch.arange(-MARGIN, MARGIN + 1.0).square()
    star = torch.exp(-(distance[:, None] + distance) / (2 * width**2))
    star -= star.mean()
    layer = nn.Conv2d(1, 1, len(star), padding="same", bias=False)
    layer.weight.data[:] = star / star.square().sum().sqrt()
    return layer


@torch.no_grad()
def scores_of(image, network, device):
    height, width = image.shape
    step = SIZE - 2 * MARGIN
    # The same background and noise for all pieces, or one would see in the scores where they meet.
    torch.manual_seed(1)
    places = torch.rand(200, 2) * torch.tensor([max(height - 64, 1), max(width - 64, 1)])
    some = image.cutouts(places.long(), 64, 64, fill=math.nan)
    background = some.nanmedian()
    noise = 1.4826 * (some - background).abs().nanmedian()

    scores = torch.empty(height, width)
    corners = [(y, x) for y in range(0, height, step) for x in range(0, width, step)]
    for first in range(0, len(corners), BATCH):
        batch = corners[first : first + BATCH]
        pieces = image.cutouts(torch.tensor(batch) - MARGIN, SIZE, SIZE, fill=math.nan, threads=4)
        pieces = ((pieces.to(device) - background) / noise).nan_to_num(0)  # nothing can be found in missing pixels
        answers = network(pieces[:, None])[:, 0, MARGIN:-MARGIN, MARGIN:-MARGIN].cpu()
        for (y, x), answer in zip(batch, answers):
            scores[y : y + step, x : x + step] = answer[: height - y, : width - x]
    return scores


def search(path, hdu=None, least=6):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with bolide.open(path, hdu=hdu) as image:
        header = fits.Header.fromstring(image.header)
        header.remove("BLANK", ignore_missing=True)  # It is for integers, and the scores are floats.
        scores = scores_of(image, filter_for_stars().to(device), device)
    fits.PrimaryHDU(scores.numpy(), header).writeto("score.fits", overwrite=True)

    highest = nn.functional.max_pool2d(scores[None], 9, stride=1, padding=4)[0]
    y, x = ((scores == highest) & (scores > least)).nonzero().numpy().T
    found = Table({"x": x + 1, "y": y + 1, "score": scores[y, x].numpy()})  # DS9 counts pixels from 1
    if (wcs := WCS(header)).has_celestial:
        sky = wcs.celestial.pixel_to_world(x, y).icrs
        found["ra"], found["dec"] = sky.ra, sky.dec  # in degrees, which the table says as well
    found.write("found.fits", overwrite=True)
    print(f"score.fits: {scores.shape[0]} x {scores.shape[1]} pixels. found.fits: {len(found)} rows")


def make():
    """A compressed image with 300 stars."""
    import made_up_sky as sky
    import numpy as np

    path, rng = sky.FOLDER / "whole.fits.fz", np.random.default_rng(7)
    pixels = rng.normal(100, 1, (sky.SIDE, sky.SIDE))
    for x, y in rng.uniform(0, sky.SIDE, (300, 2)):
        sky.add(pixels, x, y, 1.5, 100)
    path.parent.mkdir(exist_ok=True)
    header = fits.Header(sky.wcs_of(sky.CENTRES[0]))
    fits.CompImageHDU(pixels.astype("f4"), header, compression_type="RICE_1").writeto(path, overwrite=True)
    return path


if __name__ == "__main__":
    path, hdu = sys.argv[1] if len(sys.argv) > 1 else make(), sys.argv[2] if len(sys.argv) > 2 else None
    search(path, int(hdu) if hdu and hdu.isdigit() else hdu)
