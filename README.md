# bolide

bolide reads cutouts from large FITS images. It works out which bytes of a compressed image hold the pixels that you
want, reads only those, and decodes only the part of each tile that is needed. Files stay as the archive wrote them. The
pixels come as tensors of PyTorch, or as arrays of JAX or NumPy. They are float32, or have the type of the image, and
equal those of CFITSIO bit for bit.

It is made for programs that read many small pieces: cutouts at the positions of a catalogue, or training data for a
neural network. It needs nothing but Python and the library whose tensors you want. Its name is that of a very bright
meteor, and in French also of a very fast car.

This is version 0.1. It is not released yet, and its functions can still change.

## Install

bolide is not on PyPI yet. In a copy of this repository, with Rust 1.89 or later and a C compiler:

    pip install .

If somebody has given you a wheel, `pip install FILE.whl` needs neither of them.

It is tested on Linux with x86-64 processors, and on macOS with an Apple M2. On Linux with 64-bit ARM it has only run in
an emulator.

## Use

```python
import math

import bolide

image = bolide.open("stk-r.fits")  # the first HDU that holds pixels, or for example hdu=1 or hdu="SCI"
image.shape  # (height, width)

corners = [(3000, 2000), (10, 4500)]  # the lowest pixel (y, x) of each cutout, counted from 0
cutouts = image.cutouts(corners, 64, 64, fill=math.nan)  # a torch.Tensor of float32 [2, 64, 64]
```

`cutouts[0]` holds the pixels `data[3000:3064, 2000:2064]` of the image that astropy reads. A cutout may reach over the
edges of the image, and pixels that the image does not have are `fill`. With `bolide.open(path, framework="jax")` or
`framework="numpy"`, the same call returns an array of JAX or NumPy.

Without an image at hand, `python examples/look_at_a_file.py` makes one and looks at it. It needs NumPy and Astropy.

## Where to go next

- **With images and positions:** [first steps](docs/first-steps.md), then
  [from a catalogue to cutouts](docs/cutouts.md), and [training](docs/training.md) with PyTorch, JAX or NumPy.
- **In C, C++ or Rust:** [from C](docs/from-c.md) and [from Rust](docs/from-rust.md).
- **With files of another format:** [a reader for your format](docs/a-reader-for-your-format.md).
- **To look something up:** [all functions of the Python package](docs/reference.md), and
  [errors with their causes](docs/when-something-goes-wrong.md).
- **To make bolide better:** [AGENTS.md](AGENTS.md), for people and for agents.

[The list of all documents](docs/README.md) says more about each of them, and also has the programs in
[`examples/`](examples), which are made to be copied.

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

Whole images take torchfits 2 to 8 times as long, and fitsio 4 to 29 times. Without compression, torchfits is as fast
for single cutouts when the page cache has the file, and takes six times as long from a cold disk.
[Slow storage](docs/storage-and-index.md#how-long-it-takes) has times for a first cutout, cold disks and networks.

The gate described below times whole visits, with `open`, to copies of 15 compressed images, among them small masks, and
to two without compression, for 10 and for 1,000 cutouts. There bolide was 21 times as fast as CFITSIO (95% range 19.7
to 21.2), and 6.0 times as fast as torchfits 1.4.1 (5.2 to 6.4). torchfits 2.0 was 15 times as fast as CFITSIO (14.6 to
16.0).

## When to use something else

- **To write files, or to read tables:** torchfits 2.0, which has them as tensors, also on a GPU, or
  astropy. torchfits 2.0 is Python on top of this package: everything that it does with files is in the
  [crates](docs/crates.md) of this repository.
- **To read another format:** torchhdf5 for HDF5, and torchvisibility for radio visibilities. They use the same crates
  for arrays, threads, files and codecs, and so can a reader of your own.

bolide reads images with up to 9 axes, and compressed ones with up to 6, from tiles that are packed with RICE_1,
GZIP_1, GZIP_2, BZIP2_1, HCOMPRESS_1 or PLIO_1, or not at all (NOCOMPRESS). It also opens files that gzip or bzip2 has
packed as a whole (`.fits.gz`), and then keeps all of them in memory. A URL has to be downloaded.

## How it stays correct

The inner loops are *engines*, small programs in any language. An engine only gets into bolide when the *gate* accepts
it: a program that compares every bit of its answers on thousands of real, synthetic and damaged images, and then races
it against the best one so far. To add a faster engine, start with [AGENTS.md](AGENTS.md).

[The engines](engines/README.md) lists them with the verdict of the gate on each, and
[the contract](docs/contract.md) says where CFITSIO and bolide differ.

While another program writes to a file, a call gives one of its versions as a whole, or an error. Only
[two ways of writing](docs/when-something-goes-wrong.md#files-that-another-program-changes) can escape it.

## Licence

[MIT](LICENSE). Much of bolide follows the source of CFITSIO, whose licence is in [LICENSE-CFITSIO](LICENSE-CFITSIO).
The packages of other people in the wheel have theirs in [LICENSE-CRATES](LICENSE-CRATES).
