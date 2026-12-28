# First steps

This page goes from a FITS file to its pixels in Python. For positions on the sky, go on with [cutouts](cutouts.md), and
for the training of a network with [training](training.md).

The programs on these pages read images of a sky that does not exist. This writes them into the folder `made-up-sky`:

    python examples/made_up_sky.py

It needs NumPy, and everything about headers and the sky needs Astropy. Or put the name of a file of yours in the place
of these.

```python
import bolide

path = "made-up-sky/field-0.fits"
for hdu in bolide.info(path):
    print(hdu)

with bolide.open(path) as image:
    print(image.shape, image.dtype)
    cutouts = image.cutouts([(368, 368), (100, 200)], 64, 64)

print(cutouts.shape, cutouts.dtype)
```

```text
   0                           image          no pixels
   1  SCI                      image          800 x 800                float32
   2  MASK                     image          800 x 800                int32
(800, 800) torch.float32
torch.Size([2, 64, 64]) torch.float32
```

The cutouts are one tensor of PyTorch, with a place for each corner. `bolide.open(path, framework="numpy")` gives arrays
of NumPy, and `framework="jax"` those of JAX. Whatever it is, `np.asarray(image)` reads the whole image as an array, and
`plt.imshow(image)` shows it.

## Which image

A file has one or more HDUs, and each can hold an image or a table. `bolide.info` lists them, and so does
`bolide info FILE` in a shell. `bolide.open(path)` takes the first one with pixels. For another one, say

```python
bolide.open(path, hdu=2)  # its number, counted from 0
bolide.open(path, hdu="MASK")  # its name, in letters of any size
bolide.open(path, hdu=("MASK", 1))  # its name and its version, which is EXTVER
```

Numbers are those of astropy and of `bolide.info`. DS9 counts in the same way, as in `field-0.fits[2]`, but bolide takes
no such brackets in the name of a file.

## Where a pixel is

A position is always (y, x): the row and then the column, both counted from 0. So `cutouts[0]` above holds the pixels
`data[368:432, 368:432]` of the array that astropy reads, and the corner of a cutout is its pixel with the lowest
numbers.

               x = 200         x = 263
    y = 163      +----------------+
                 |                |        image.cutouts([(100, 200)], 64, 64)
                 |  64 x 64       |
                 |                |        cutouts[0][0, 0] is the pixel (100, 200),
    y = 100      +----------------+        and cutouts[0][0, 1] is its neighbour (100, 201)

This is how DS9 shows it, with row 0 at the bottom. Matplotlib needs `origin="lower"` for that:

```python
import matplotlib.pyplot as plt

plt.imshow(cutouts[0], origin="lower")
plt.savefig("cutout.png")
```

DS9 and the headers of FITS files count from 1 and say (x, y). So the pixel that DS9 calls (201, 101) is (100, 200)
here.

## A box of any size

`cutouts` is for many places of one size. `read` gives the whole image, or a box with a start and a side for each axis:

```python
image = bolide.open(path)
image.read()  # everything
image.read((0, 100))  # everything from this pixel on
image.read((10, 20), (200, 300))  # 200 rows and 300 columns
```

They differ in the type of their results. `read` returns the type that holds all values of the image, and `cutouts`
mostly float32. [Types and missing pixels](types-and-missing-pixels.md) has the details.

A cube works in the same way, with a number more for each axis: `read((3, 10, 20), (1, 200, 300))` is a part of plane 3.
`cutouts` returns all planes, as [n, planes, height, width].

## Headers, tables, and writing

`image.header` is the header as text, from which astropy makes one with values and comments. `WCS(image.header)` of
`astropy.wcs` knows where on the sky a pixel is.

```python
from astropy.io import fits

header = fits.Header.fromstring(image.header)
print(header["OBJECT"])
```

```text
field 0
```

For tables, and to write files, use astropy or torchfits. There, `image.hdu` is the number of the HDU. The page about
cutouts [writes a table and an image](cutouts.md#results-for-ds9-and-topcat).

## Close it

An open image keeps its file open, and a part of it in memory. `with`, as above, closes it at the end of the block. In a
notebook, `image.close()` does the same, and so does Python when nobody uses `image` any more.
