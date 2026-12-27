"""The brightness of objects, measured on batches of cutouts in a function that JAX compiles.

    python jax_cutouts.py                             # on an image that it makes itself
    python jax_cutouts.py image.fits positions.csv    # on yours, with a line `y,x` for each object, from 0 on

Reading happens outside of `jax.jit`, because a compiled function cannot open files, and the positions have to be there
as numbers. The batch is an argument of the function.
"""

import math
import sys

import jax

jax.config.update("jax_enable_x64", True)  # before the first array. Without it, float64 and int64 are errors

import jax.numpy as jnp
import numpy as np

import bolide

SIZE = 33
BATCH = 128  # All batches have the same shape, so JAX compiles the function once.


@jax.jit
def brightness(cutouts):
    """The sum of the pixels near the middle of each cutout, above the background around them."""
    y, x = jnp.mgrid[:SIZE, :SIZE] - SIZE // 2
    distance = jnp.hypot(y, x)
    background = jnp.nanmedian(jnp.where(distance > 13, cutouts, jnp.nan), axis=(1, 2), keepdims=True)
    return jnp.nansum(jnp.where(distance < 10, cutouts - background, 0), axis=(1, 2))


def measure(path, centres):
    corners = np.asarray(centres) - SIZE // 2
    # The last batch gets places beside the image, whose cutouts have nothing but `fill`.
    missing = -len(corners) % BATCH
    corners = np.concatenate((corners, np.full((missing, 2), -SIZE)))
    found = []
    with bolide.open(path, framework="jax") as image:
        for first in range(0, len(corners), BATCH):
            cutouts = image.cutouts(corners[first : first + BATCH], SIZE, SIZE, dtype="float64", fill=math.nan)
            cutouts = jax.device_put(cutouts, jax.devices()[0])  # bolide's arrays are in the memory of the CPU
            found.append(brightness(cutouts))
    return np.concatenate(found)[: len(centres)]


def make():
    """An image with stars on a grid, where they are, and how bright."""
    import made_up_sky as sky

    path, rng = sky.FOLDER / "stars.fits", np.random.default_rng(3)
    pixels = rng.normal(100, 1, (sky.SIDE, sky.SIDE))
    centres = np.stack(np.mgrid[25:775:50, 25:775:50], axis=-1).reshape(-1, 2)
    fluxes = rng.uniform(5e3, 5e4, len(centres))
    for (y, x), flux in zip(centres, fluxes):
        sky.add(pixels, x, y, 1.5, flux)
    sky.write_fits(path, (pixels.astype("f4"), {}))
    return path, centres, fluxes


if __name__ == "__main__":
    if len(sys.argv) == 3:
        path, centres = sys.argv[1], np.loadtxt(sys.argv[2], "i8", delimiter=",", skiprows=1, ndmin=2)
        print(*measure(path, centres), sep="\n")
    else:
        path, centres, fluxes = make()
        found = measure(path, centres)
        print(f"{len(found)} stars, {found.dtype}: the largest error is {abs(found / fluxes - 1).max():.1%}")
