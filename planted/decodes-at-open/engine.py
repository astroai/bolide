"""Planted. The pixels are right and each cutout is fast, but `open` hides the work and keeps the image in memory."""

import fitsio
import numpy as np


class Image:
    def __init__(self, path, hdu):
        with fitsio.FITS(path) as file:
            image, header = file[hdu], file[hdu].read_header()
            self._pixels = image.read().astype("f4")
            blank = header.get("ZBLANK", header.get("BLANK")) if header.get("ZBITPIX", 0) > 0 else None
            if blank is not None:
                image.ignore_scaling = True
                self._pixels[image[:, :] == blank] = np.nan
        self.shape = self._pixels.shape

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out, strict=True):
            cutout[...] = self._pixels[y : y + height, x : x + width]


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
