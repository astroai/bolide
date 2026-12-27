# bolide

bolide reads cutouts from large FITS images. It works out which bytes of a compressed image hold the pixels that you
want, reads only those, and decodes only the part of each tile that is needed. Files stay as the archive wrote them. The
pixels come as tensors of PyTorch, or as arrays of JAX or NumPy. They are float32, or have the type of the image, and
equal those of CFITSIO bit for bit.

It is made for programs that read many small pieces: cutouts at the positions of a catalogue, or training data for a
neural network. It needs nothing but Python and the library whose tensors you want. Its name is that of a very bright
meteor, and in French also of a very fast car.

## Install

bolide is not on PyPI yet. In a copy of this repository, with Rust 1.89 or later and a C compiler:

    pip install .

It is tested on Linux with x86-64 processors, and on macOS with an Apple M2. On Linux with 64-bit ARM it has only run in
an emulator.

## Use

```python
import bolide

image = bolide.open("stk-r.fits")  # the first HDU that holds pixels, or for example hdu=1 or hdu="SCI"
image.shape  # (height, width)

corners = [(3000, 2000), (10, 4500)]  # the lowest pixel (y, x) of each cutout, counted from 0
cutouts = image.cutouts(corners, 64, 64)  # a torch.Tensor of float32 [2, 64, 64]
```

A corner is (y, x), the row and then the column, as in `image.shape` and in NumPy. In torchfits it is (x, y). Rows and
columns that come as two arrays, `(rows, columns)`, have to become one with `np.stack((rows, columns), axis=1)`.

`cutouts[0]` holds the pixels `data[3000:3064, 2000:2064]` of the image that astropy reads. Their last digits can
differ, because astropy scales 16-bit integers in float32, and CFITSIO and bolide in float64. Missing pixels are NaN.
For positions on the sky, astropy finds the corners:

```python
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

wcs = WCS(fits.getheader("stk-r.fits", image.hdu))
rows, columns = wcs.world_to_array_index(SkyCoord([150.1, 150.2], [2.2, 2.3], unit="deg"))
corners = np.stack((rows, columns), axis=1) - 32
cutouts = image.cutouts(corners, 64, 64, fill=np.nan)
```

**Over the edge.** With `fill`, a cutout may reach out of the image, or lie beside it, and all pixels that the image
does not have get this number. It has to fit into the type of the cutouts. Without `fill`, such a cutout is an error.

**What is in a file.** `bolide.info(path)` lists the HDUs, and so does `bolide info stk-r.fits` in a shell. An HDU has a
number, counted from 0, and often a name. `hdu="SCI"` takes the first image with this name, and `hdu=("SCI", 2)` the one
whose EXTVER is 2.

**Close an image** with `image.close()`, or let `with bolide.open(path) as image:` do it. Otherwise its file stays open
as long as `image` exists.

**JAX, NumPy and others.** The same with `bolide.open(path, framework="jax")` or `framework="numpy"`, and any module
that has `from_dlpack` will do as well. Nothing is copied on the way. The arrays of JAX are on its CPU device, and
`jax.device_put` sends them to a GPU. Pixels of 64 bits need `jax_enable_x64`, and raise an error without it, because
JAX would change them. Corners can be lists, or tensors of any of these libraries, and `cutouts(..., out=tensor)`
writes into a tensor of PyTorch or NumPy that is already there.

**Whole images, cubes and other types.** `image.read()` returns everything, in the type that can hold all values, and
`image.read(start, shape)` a box, with a number for every axis. `cutouts` returns all planes of a cube, and also takes a
`dtype`. Without it, cutouts are float32, unless that could change them: it holds whole numbers of 24 bits, so cutouts
from an image of int32, such as a mask, are int32.

```python
cube = bolide.open("cube.fits")
cube.shape, cube.dtype  # for example (5, 4000, 4000) and uint16
cube.read()  # uint16 [5, 4000, 4000]
cube.read((2, 3000, 2000), (1, 64, 64))  # uint16 [1, 64, 64]
cube.cutouts(corners, 64, 64, dtype=cube.dtype)  # uint16 [2, 5, 64, 64]
```

**Ask for many cutouts in one call.** Each of them then takes about a third of the time.

**Save an index** when you will read many cutouts from a file again. It has at most a tenth of the size of the
compressed image, and lets the first cutout from a tile start in the middle of it. Without one, bolide builds the
index in memory while you read. For a single cutout from a cold file a saved index gains little, because it has to be
read as well, unless the tiles are very large.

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
        return self.image.cutouts(self.corners[numbers], 64, 64, fill=float("nan"))

data = Cutouts("stk-r.fits", "stk-r.index", corners)
as_it_is = torch.utils.data.default_convert
loader = torch.utils.data.DataLoader(data, batch_size=256, shuffle=True, num_workers=4, collate_fn=as_it_is)
```

`help(bolide.open)` describes the other options.

## How fast it is

Microseconds for a cutout of 64 x 64 pixels at a random place, from images that are open and in the page cache, and from
which somebody has taken many cutouts already:

| | Pan-STARRS | MegaCam | Legacy Survey | DES | ZTF | mask | not compressed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bolide, 2,000 in a call | 2.8 | 2.4 | 2.1 | 6.1 | 1.3 | 2.3 | 5.8 |
| bolide, one in a call | 7.7 | 7.9 | 7.7 | 15 | 6.8 | 7.8 | 9.5 |
| torchfits 1.4.1 | 1,720 | 520 | 97 | 2,790 | 2,650 | 117 | 9.3 |
| rustfits 0.2.0 | 30 | 18 | 72 | 2,820 | 93,800 | 53 | 46 |
| astropy 8.0.3, `section` | 4,570 | 2,270 | 500 | 6,880 | 155,000 | 424 | 413 |
| fitsio 1.4.2 (CFITSIO) | 6,140 | 1,970 | 401 | 10,700 | 2,660 | 531 | 129 |

These are medians on one thread of an Intel Xeon with AVX-512. torchfits 1.4.1, here and below, is built on CFITSIO, and
torchfits 2.0 on bolide. The first five images are compressed with RICE_1, in tiles of one row, of 100 x 100 pixels
(Legacy Survey), or in a single one (ZTF). The mask is one of the Legacy Survey, in HCOMPRESS_1, and the last image has
the pixels of the DES one as float32. bolide keeps pixels that it has unpacked, up to 256 MB for all images, and
rustfits up to the size of the file. `benchmarks/times.py` makes such tables on any machine.

What to expect elsewhere:

- **The first cutout from an open image** takes 0.02 to 0.21 ms, and 7.4 ms from the single tile of ZTF, or 0.6 ms with
  a saved index. torchfits needs 0.06 to 2.8 ms, and 45 ms for ZTF.
- **One cutout from a file that is not open** takes 0.05 to 0.7 ms with a saved index, and torchfits needs 0.04 to 71
  ms. From a cold disk these are 0.3 to 1.3 ms and 0.6 to 76 ms.
- **100 cutouts from a file on a cold disk** take 1 to 39 ms, and torchfits needs 16 to 330 ms.
- **On storage that is shared over a network**, nearly all of the time is waiting. bolide notices this and reads up to
  64 ranges at once. On `/arc` at CANFAR it opened a file and read 65 cutouts in 70 to 340 ms, and torchfits in 260 to
  1,490 ms.
- **Whole images** take torchfits 2 to 8 times as long, and fitsio 4 to 29 times.
- **Without compression**, torchfits is as fast for single cutouts when the page cache has the file. From a cold disk it
  takes six times as long.

The gate described below times whole visits, with `open`, to copies of 15 compressed images, among them small masks, and
to two without compression, for 10 and for 1,000 cutouts. There bolide was 21 times as fast as CFITSIO (95% range 19.7
to 21.2), and 6.0 times as fast as torchfits 1.4.1 (5.2 to 6.4). torchfits 2.0 was 15 times as fast as CFITSIO (14.6 to
16.0).

## When to use something else

- **To write files, or to read tables and headers:** torchfits 2.0, which has them as tensors, also on a GPU, or
  astropy. torchfits 2.0 is Python on top of this package: everything that it does with files is in the
  [crates](docs/crates.md) of this repository.
- **To read another format:** torchhdf5 for HDF5, and torchvisibility for radio visibilities. They use the same crates
  for arrays, threads, files and codecs, and so can a reader of your own.

bolide reads images with up to 9 axes, and compressed ones with up to 6, from tiles that are packed with RICE_1,
GZIP_1, GZIP_2, BZIP2_1, HCOMPRESS_1 or PLIO_1, or not at all (NOCOMPRESS). A file that gzip has packed as a whole
(`.fits.gz`) has to be unpacked first, and `open` takes the bytes. A URL has to be downloaded.

## How it stays correct

The inner loops are *engines*, small programs in any language. An engine only gets into bolide when the *gate* accepts
it: a program that compares every bit of its answers on thousands of real, synthetic and damaged images, and then races
it against the best one so far. To add a faster engine, start with [AGENTS.md](AGENTS.md).

If another program writes to a file while somebody reads it, they get one of its versions as a whole, or an error if it
never rests for 2 seconds. An image from `bolide.open` gives the new version from then on, as long as its shape, type
and tiles are the same. bolide sees changes in the times of the file, and two ways of writing do not always show there:
to memory to which the file is mapped (astropy's `mode="update"` with memmap), and directly to the disk (`O_DIRECT`).
Whoever changes files in such a way while others read them has to write a new file and give it the old name.

- [The engines](engines/README.md), and the verdict of the gate on each of them
- [The contract](docs/contract.md): what an engine has to do, and where CFITSIO and bolide differ
- [The gate](docs/gate.md), [the test images](docs/corpus.md) and [the limits of the machine](docs/limits.md)
- [How the parts fit](docs/interfaces.md) and [the format of the index](docs/index-format.md)
- [The crates](docs/crates.md) under torchfits 2.0, torchhdf5 and torchvisibility

## Licence

[MIT](LICENSE). Much of bolide follows the source of CFITSIO, whose licence is in [LICENSE-CFITSIO](LICENSE-CFITSIO).
The packages of other people in the wheel have theirs in [LICENSE-CRATES](LICENSE-CRATES).
