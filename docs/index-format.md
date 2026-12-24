# The index file, version 1

A tile that is compressed with RICE_1 can only be decoded from its start, unless the state of the decoder is known at
some place inside it. The cell index holds such states. `image.save_index(path)` writes it to a file, and
`bolide.open(..., index=path)` reads it back instead of decoding the image.

## What it holds

Every tile is cut into cells of `cell_px` pixels, and its last cell can be shorter. The index has one state for the
start of each cell and one more for the end of the tile, so cell `i` lies between states `i` and `i + 1`. A tile of `p`
pixels has `ceil(p / cell_px) + 1` states. A tile that holds floats, because CFITSIO could not turn them into integers,
has none.

A state is the `rl_state` of [`include/bolide.h`](../include/bolide.h): `bit` counts the bits of the tile before
this place, and `last` is the pixel before it. The first state of a tile lies behind the raw pixel with which every tile
starts. That pixel is also its `last`, because the first block begins with a difference of 0.

## The bytes

Numbers of fixed width are little-endian.

| Offset | Type | Content |
| --- | --- | --- |
| 0 | 8 bytes | `RLCELLS` and the version, a byte with the value 1 |
| 8 | uint64 | the size of the FITS file |
| 16 | uint64 | the hash of the HDU's header with its padding, followed by the rows of its table |
| 24 | uint64 | the number of the HDU, counted from 0 |
| 32 | uint32 | `cell_px`, a multiple of the block size and at most 2^20 |
| 36 | | the states, tile by tile in the order of the table |
| end - 8 | uint64 | the hash of all bytes before this one |

Both hashes are FNV-1a with 64 bits.

A state is stored as two differences from the state before it:

1. `bit` minus the `bit` before it in the same tile. For the first state of a tile, the difference is taken from
   `8 * BYTEPIX`, where it always lies, so it is 0.
2. `last` minus the `last` before it, wrapped to 32 bits. This one runs on from tile to tile, and starts from 0. A
   difference `d` is written as `(d << 1) ^ (d >> 31)`, which keeps small numbers of either sign small.

Each number takes one byte for every seven bits, the lowest first. The highest bit of a byte says that more follow. For
example, take a first tile with `BYTEPIX = 4` that starts with the pixel 5 and has one cell, which ends at bit 100 with
the pixel 7. Its two states are the bytes `00 0A 44 04`.

## What a reader checks

It refuses the file when

- the version or the hash at the end is wrong,
- the size of the file, the hash of header and table, or the number of the HDU is not that of the image,
- `cell_px` is not a multiple of the block size, or larger than 2^20,
- a `bit` does not grow within its tile, or lies behind the end of the tile,
- a `last` does not fit into `BYTEPIX` bytes,
- the states end too early or too late.

The hash of header and table does not cover the compressed pixels, because opening an image should not have to read
them. When they are damaged later, a cell hardly ever ends in the state that the index gives, and reading it is an
error. In a test with 9,000 single flipped bits, 6 went unnoticed, and each of them changed 2 or 3 pixels.

**The hashes find accidents, not attacks.** An index that was forged on purpose can make an image show wrong pixels,
although it can never make the reader leave the file. Take an index only from someone whose images you would trust.

## Size

On images with 4 to 14 bits per pixel, a state takes 3 to 4 bytes, and cells of 128 pixels make the index 2 to 5% as
large as the compressed pixels. Masks and other images that are almost constant can compress so well that the index
becomes larger than the image. They need larger cells, for example `cell_px=4096`.
