# The cell index, and its file, version 2

A tile that is compressed with RICE_1 can only be decoded from its start, unless the state of the decoder is known at
some place inside it. The cell index holds such states, so that a cutout decodes little more than its own pixels.

**It fills itself.** `bolide.open(path)` reads the header and the table, and decodes nothing. The first request that
touches a tile decodes it from its start to the last pixel that is wanted, as any other reader has to do. The second
one decodes it to its end and notes its states, and all later ones use them. `image.build_index()` does this for all
tiles at once.

**It can be saved.** `image.save_index(path)` completes the index and writes it to a file. With
`bolide.open(..., index=path)`, a request reads the states of the tiles that it touches, and no tile is ever decoded
as a whole.

## What it holds

Every tile is cut into cells of `cell_px` pixels, and its last cell can be shorter. The index has one state for the
start of each cell and one more for the end of the tile, so cell `i` lies between states `i` and `i + 1`. A tile of `p`
pixels has `ceil(p / cell_px) + 1` states. A tile that is not compressed with RICE_1 has none, for example one that
holds floats because CFITSIO could not turn them into integers.

A state is the `rl_state` of [`include/bolide.h`](../include/bolide.h): `bit` counts the bits of the tile before
this place, and `last` is the pixel before it. The first state of a tile lies behind the raw pixel with which every tile
starts. That pixel is also its `last`, because the first block begins with a difference of 0.

## The bytes

The file has a head of 64 bytes, a directory with 8 bytes for every tile, and then the states of all tiles without gaps.
Tiles are numbered from 0 in the order of the table. Numbers of fixed width are little-endian and unsigned.

| Offset | Type | Content of the head |
| --- | --- | --- |
| 0 | 8 bytes | `RLCELLS` and the version, a byte with the value 2 |
| 8 | uint64 | the size of the FITS file |
| 16 | uint64 | the first byte of the HDU's header in the FITS file |
| 24 | uint64 | the first byte after the rows of its table |
| 32 | uint64 | the checksum of the bytes between these two, started with 0 |
| 40 | uint64 | the number of the HDU, counted from 0 |
| 48 | uint64 | `cell_px`, a multiple of the block size and at most 2^20. When it is 0, the file ends after the head |
| 56 | uint64 | the checksum of the 56 bytes before, started with 0 |

| Offset | Type | Entry of tile `t` in the directory |
| --- | --- | --- |
| 64 + 8 t | uint32 | where its states end, counted in bytes from the end of the directory. They start where those of tile `t - 1` end |
| 68 + 8 t | uint32 | the low 32 bits of the checksum of its packed states, started with `t` |

**States.** Those of a tile are packed on their own, as a list of numbers with a sign: first `last` of the first state,
whose `bit` is always `8 * BYTEPIX`. Then every cell has two numbers for the state at its end:

1. Its length in bits, minus the length of the cell before it. For the first cell, that length counts as 0.
2. `last`, minus the `last` of the state before.

Both are taken modulo 2^32, as signed 32-bit integers `d`. Each becomes `(d << 1) ^ (d >> 31)`, which keeps small
numbers of either sign small. The result takes one byte for every seven bits, the lowest first, and the highest bit of a
byte says that more follow. For example, take a tile with `BYTEPIX = 4` that starts with the pixel 5 and has two cells.
The first one ends at bit 100 with the pixel 7, and the second one at bit 166 with the pixel 6. So the states are
(32, 5), (100, 7) and (166, 6), the numbers are 5, 68, 2, -2, -1, and the bytes are `0A 88 01 04 03 01`.

**Checksum.** It has a start value of 64 bits and takes bytes in groups of 32. The last group is filled up with zeros.
All numbers have 64 bits, and `*` drops what does not fit:

```
step(h, word) = rotate_left((h ^ word) * 0x9E3779B97F4A7C15, 32)

lanes[0..4] = start, start, start, start
for each group, for i in 0..4:   lanes[i] = step(lanes[i], little-endian word i of the group)
h = the number of bytes, without the zeros that were filled in
for i in 0..4:                   h = step(h, lanes[i])
```

`tests/test_core.py` has a reader in Python that was written from this page.

## What a reader checks

When it opens the file, it refuses it if

- the version or the checksum of the head is wrong,
- the size of the FITS file, or the checksum of header and table, is not that of the image,
- `cell_px` is not a multiple of the block size, or larger than 2^20.

When a request touches a tile for the first time, it is an error if

- the checksum of the tile is wrong, which also notices entries that were exchanged,
- a `bit` does not grow, or lies behind the end of the tile, or a `last` does not fit into `BYTEPIX` bytes,
- the states end too early or too late.

This error concerns only the requests that touch the tile. The checksum of header and table does not cover the
compressed pixels, because opening an image should not have to read them. When they are damaged later, a cell hardly
ever ends in the state that the index gives, and reading it is an error. In a test with 36,000 single flipped bits in
four survey images, 10 went unnoticed that changed something, 2 to 5 pixels each. Others changed nothing, because they
hit the raw pixel at the start of a tile, which the index has as well, or the unused bits at the end.

**The checksums find accidents, not attacks.** An index that was forged on purpose can make an image show wrong pixels,
although it can never make the reader leave the file. Take an index only from someone whose images you would trust.

## Size

Cells have 64 pixels, unless the caller of `open` chooses `cell_px`. A state then takes 2.1 to 3.1 bytes on four survey
images, because a cell is about as long as the one before it. In images that compress very well, such as masks, that can
be too much. So `save_index` doubles the size of the cells until the file has at most a tenth of the bytes of the image.
When that never happens, or when no tile is compressed with RICE_1, it writes only the head, which still says where the
image is.

In memory a state takes 8 bytes. For images of more than 400 million pixels, the automatic choice starts with larger
cells, so that all states together stay below 48 MB.

## What it costs

With a saved index, `open` takes two reads in a row, one of the index and one of the image. The first cutout takes two
more, for its states and for its pixels, and a third one when its tile is not among the first 8,184. Without an index,
`open` reads the headers up to the image and its table, and the first cutout takes one read.

These times were measured by hand and not by the gate, on a busy machine with an Intel Xeon processor, on one thread,
with 64 x 64 pixels at random positions. Each one is the best of at least 3 runs that took turns with the others, and a
run gives a median.

**One cutout from a file that is not open**, with opening and closing. The second number is for files that the page
cache had to drop first, on a local disk.

| ms | PS1 | CFHT | LS10 | DES |
| --- | --- | --- | --- | --- |
| with a saved index | 0.22 / 1.17 | 0.14 / 0.43 | 0.09 / 0.51 | 0.33 / 1.64 |
| without one | 1.37 / 1.55 | 0.44 / 0.91 | 0.22 / 0.27 | 1.81 / 2.87 |
| version 1, with a saved index | 22.5 / 44.1 | 2.00 / 6.10 | 2.79 / 10.4 | 33.6 / 63.1 |
| torchfits 1.4.1 | 2.04 / 2.42 | 0.87 / 1.42 | 0.21 / 0.55 | 2.88 / 3.51 |
| fitsio 1.4.2 | 9.17 / 7.85 | 9.63 / 19.2 | 0.90 / 1.22 | 11.4 / 12.2 |

**Cutouts from an open image**, with a saved index. The first number is for version 1 of the index, which was read as a
whole by `open`. The kernels are the built-in ones, or those with AVX-512 from `engines/`, loaded with `image.use`.

| µs | PS1 | CFHT | LS10 | DES |
| --- | --- | --- | --- | --- |
| `open` | 21,700 → 136 | 2,030 → 83 | 3,910 → 39 | 34,300 → 191 |
| the first cutout | 86 → 113 | 74 → 58 | 100 → 54 | 89 → 127 |
| a later one | 41 → 38 | 49 → 32 | 46 → 43 | 58 → 36 |
| one of 16 in a call | 48 → 37 | 39 → 28 | 36 → 34 | 46 → 33 |
| one of 2,000 in a call | 33 → 28 | 15 → 14 | 20 → 21 | 36 → 27 |
| a later one, AVX-512 kernels | 19 | 14 | 16 | 18 |
| one of 2,000, AVX-512 kernels | 9 | 5 | 8 | 10 |
| a later one, torchfits | 1,880 | 538 | 239 | 3,000 |
| a later one, fitsio | 8,640 | 2,730 | 493 | 10,800 |
