# bolide

bolide reads cutouts from large FITS images. It works out which bytes of a compressed image hold the pixels that you
want, reads only those, and decodes only the part of each tile that is needed. Files stay as the archive wrote them. The
pixels come as NumPy arrays of float32, and equal those of CFITSIO bit for bit.

It is made for programs that read many small pieces: cutouts at the positions of a catalogue, or training data for a
neural network. It needs NumPy and nothing else.

## Install

bolide is not on PyPI yet. In a copy of this repository, with Rust 1.88 or later and a C compiler:

    pip install .

It is tested on Linux with x86-64 processors. The code for 64-bit ARM has only run in an emulator, and nobody has tried
macOS yet.

## Use

```python
import numpy as np
import bolide

image = bolide.open("stk-r.fits")  # the first image with two axes, or for example hdu=1, counted from 0
image.shape  # (height, width)

corners = [(3000, 2000), (10, 4500)]  # the lowest pixel (y, x) of each cutout, counted from 0
cutouts = image.cutouts(corners, 64, 64)  # float32 [2, 64, 64]
```

`cutouts[0]` holds the pixels `data[3000:3064, 2000:2064]` of the image that astropy reads. Their last digits can
differ, because astropy scales 16-bit integers in float32, and CFITSIO and bolide in float64. Missing pixels are NaN.
A cutout has to lie inside the image. For positions on the sky, astropy finds the corners:

```python
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

wcs = WCS(fits.getheader("stk-r.fits", image.hdu))
rows, columns = wcs.world_to_array_index(SkyCoord([150.1, 150.2], [2.2, 2.3], unit="deg"))
corners = np.stack([rows, columns], axis=1) - 32
inside = ((corners >= 0) & (corners <= np.array(image.shape) - 64)).all(axis=1)
```

**Ask for many cutouts in one call.** Each one then takes about a third of the time or less.

**Save an index** when you will read many cutouts from a file again. It has at most a tenth of the size of the
compressed image, and lets the first cutout from a tile start in the middle of it. For a single cutout it gains nothing,
because it has to be read as well. Without one, bolide builds the index in memory while you read.

```python
image.save_index("stk-r.index")
image = bolide.open("stk-r.fits", index="stk-r.index")
```

**Threads and processes.** Any number of threads can use one image, and `cutouts(..., threads=4)` starts some itself. An
image can also be sent to another process, which opens the file again. So it works in a PyTorch `DataLoader`:

```python
import torch

class Cutouts(torch.utils.data.Dataset):
    def __init__(self, path, index, corners):
        self.image, self.corners = bolide.open(path, index=index), corners

    def __len__(self):
        return len(self.corners)

    def __getitems__(self, numbers):  # a whole batch at once
        return self.image.cutouts(self.corners[numbers], 64, 64)

data = Cutouts("stk-r.fits", "stk-r.index", corners[inside])
loader = torch.utils.data.DataLoader(data, batch_size=256, shuffle=True, num_workers=4, collate_fn=torch.from_numpy)
```

`help(bolide.open)` describes the other options.

## How fast it is

Microseconds for a cutout of 64 x 64 pixels at a random position, from images that are open and in the page cache:

| | Pan-STARRS | MegaCam | Legacy Survey | DES |
| --- | --- | --- | --- | --- |
| bolide, 2,000 in a call | 11 | 6 | 8 | 10 |
| bolide, one in a call | 31 | 22 | 30 | 57 |
| torchfits 1.4.1 | 1,750 | 520 | 100 | 2,800 |
| astropy, `section` | 4,700 | 2,300 | 510 | 6,950 |
| fitsio 1.4.2 (CFITSIO) | 6,800 | 2,000 | 400 | 10,700 |

These are medians on one thread of an Intel Xeon with AVX-512, which had other work to do, and bolide had a saved
index. The images are compressed with RICE_1, in tiles of one row or, for the Legacy Survey, of 100 x 100 pixels.

The gate described below times whole visits, with `open`, to copies of 15 compressed images, among them small masks, for
10 and for 1,000 cutouts. There bolide was 5.0 times as fast as torchfits (95% range 4.6 to 5.3).

The gain depends on what you do:

- **One cutout from a file that is not open yet** takes 0.1 to 1 ms from the page cache. From a cold disk it takes 0.4
  to 1.3 ms without an index, and up to 2 ms with one. torchfits needs 0.5 to 3.2 ms and 0.6 to 4.2 ms.
- **100 cutouts from a file on a cold disk** take 7 to 60 ms with a saved index, and 7 to 83 ms without. torchfits needs
  45 to 580 ms.
- **Whole images** of the table take torchfits 2.3 to 2.8 times as long, and fitsio 8 to 10 times.
- **Other compression** has no states inside a tile to start from. HCOMPRESS_1 with tiles of 100 x 100 pixels took 21 to
  37 µs, and torchfits 225 µs.
- **Images without compression gain nothing.** torchfits and astropy map the file into memory and need 13 µs for a
  cutout, where bolide needs 44 µs. Whole images take bolide 1.7 times as long as torchfits.

## When to use something else

- **To write files, or to read tables, cubes and headers:** astropy, or fitsio, which wraps CFITSIO.
- **For images without compression, tables as tensors, or data on a GPU:** torchfits.
- **For exact integers above 16,777,216, or float64:** any other reader, because bolide returns float32.

bolide reads images with two axes, plain or compressed as tiles with RICE_1, GZIP_1, GZIP_2, HCOMPRESS_1 or PLIO_1. A
file that gzip has packed as a whole (`.fits.gz`) has to be unpacked first, and a URL has to be downloaded.

## How it stays correct

The inner loops are *engines*, small programs in any language. An engine only gets into bolide when the *gate* accepts
it: a program that compares every bit of its answers on thousands of real, synthetic and damaged images, and then races
it against the best one so far. To add a faster engine, start with [AGENTS.md](AGENTS.md).

- [The contract](docs/contract.md): what an engine has to do, and where CFITSIO and bolide differ
- [The gate](docs/gate.md), [the test images](docs/corpus.md) and [the limits of the machine](docs/limits.md)
- [How the parts fit](docs/interfaces.md) and [the format of the index](docs/index-format.md)
