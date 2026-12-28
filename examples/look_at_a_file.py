"""Look at a FITS file: what is in it, a header, the shape and the type of an image, and some of its pixels.

    python look_at_a_file.py                    # a file that it makes itself
    python look_at_a_file.py stk-r.fits         # the first image of your file
    python look_at_a_file.py stk-r.fits MASK    # the image with this name, or with this number

It needs NumPy, and astropy for the header.
"""

import sys

import numpy as np
from astropy.io import fits

import bolide


def look(path, hdu=None):
    print(f"{path} has these HDUs:")
    for one in bolide.info(path):
        print(one)

    # Without a name or a number, this takes the first HDU that holds pixels.
    with bolide.open(path, hdu=hdu, framework="numpy") as image:
        print(f"\nHDU {image.hdu} is an image of shape {image.shape} and type {image.dtype.__name__}.")
        print(f"The file has it as {image.stored.__name__}, {image.compression or 'not compressed'}.")

        header = fits.Header.fromstring(image.header)
        for name in "OBJECT", "FILTER", "BUNIT", "EXPTIME", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2":
            if name in header:
                print(f"{name:8} {header[name]}")

        # A box in the middle, with a start and a side for each axis: (y, x) for an image, (plane, y, x) for a cube.
        shape = [min(side, 64) for side in image.shape]
        start = [(side - length) // 2 for side, length in zip(image.shape, shape)]
        pixels = image.read(start, shape)
        median = np.nanmedian(pixels)  # missing pixels are NaN
        print(f"\nThe {' x '.join(map(str, pixels.shape))} pixels from {tuple(start)} on have the median {median:.5g}.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path, hdu = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
        look(path, int(hdu) if hdu and hdu.isdigit() else hdu)
    else:
        import made_up_sky

        look(made_up_sky.survey().images[0])
