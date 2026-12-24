# Fast cutouts from HCOMPRESS_1 tiles

The masks and exposure-count maps of the Legacy Surveys, and many other survey products, are stored with the
`HCOMPRESS_1` codec. Reading a small cutout from such a tile with CFITSIO costs almost as much as decoding the whole
tile, because CFITSIO always decodes the whole tile. On the real mask file a 160 x 160 cutout took about 410
microseconds on one core. This page describes a decoder that returns the same pixels in about 20 microseconds, and
explains how.

The operation is `hcompress_boxes`; its C types are in
[`../engines/hcompress/hcompress.h`](../engines/hcompress/hcompress.h). Two engines implement it: `scalar`, a plain
version written to be read, and `planes`, the fast one.

All timings on this page are from my own benchmark, [`../engines/hcompress/bench.py`](../engines/hcompress/bench.py),
not from the gate: the gate does not know this operation yet. Run it with

    BOLIDE_DATA=/path/to/data python engines/hcompress/bench.py --cfitsio /path/to/cfitsio/src

## What the operation does

A stream is one tile compressed with `HCOMPRESS_1`, as section 10.4.4 of the FITS standard 4.0 describes the transform
and as CFITSIO writes the bytes. A box is a rectangle inside a tile. The caller gives an array of boxes, each with its
own stream, and the kernel fills each box with 32-bit stored integers, exactly the integers that CFITSIO's
`fits_hdecompress` would produce for those pixels. `to[i]` receives the bit position just after the last sign of box
`i`, so that the caller can tell whether the stream was read to its end, or 0 when the kernel noticed damage.

1. **Integers are exact.** The result equals CFITSIO bit for bit, for `scale` 0 and above, with and without smoothing,
   for the 32-bit coefficients that CFITSIO uses when `ZBITPIX` is 8 or 16 and the 64-bit coefficients it uses
   otherwise. `RL_WIDE` picks the 64-bit variant, `RL_SMOOTH` turns smoothing on.
2. **A kernel reads inside `src[0 .. len + RL_PADDING)` and nowhere else.** Bits past `len` count as zero.
3. **A kernel writes only the pixels of the boxes**, each at its own `out` and `pitch`.
4. **Damaged streams are safe.** Any bytes may arrive. The kernel returns in bounded time, never reads or writes out of
   bounds, never loops forever, and never makes a huge allocation. A tile larger than `RL_TILE_PIXELS` or
   `RL_TILE_ROWS` counts as damaged, so that a wrong header cannot ask for all the memory of the machine.
5. **Calls are independent.** Scratch memory belongs to one call and is freed when it returns; nothing is kept between
   calls or shared between threads.

These rules follow `rice_cells` in [`contract.md`](contract.md) wherever they can. The contract and `bolide.h` do not
yet mention this operation; see "Proposed changes" at the end.

## The method in plain words

HCOMPRESS stores an image tile as a pyramid. Think of four neighbouring pixels. Replace them by their sum and three
differences: one between the two rows, one between the two columns, one across the diagonals. The sums alone form a
picture of half the width and half the height. Do the same to that picture, and again, until a single sum is left. This
is a two-dimensional Haar transform, and it is exactly reversible with integer arithmetic. A smooth image turns into a
few large sums at the top and a sea of small differences, most of them zero.

The differences are then written in a way that spends few bits on the zeros. The tile is split into four quarters (the
top sum and the three kinds of difference). Each quarter is cut into bit planes, the highest plane first. A plane is a
grid of ones and zeros that says which coefficients have that bit set. Most planes are nearly empty, so each is stored
either as a quadtree -- a node is present only where one of its four children holds a one -- or, where the tree would be
longer, as a plain bitmap. After the planes come the signs, one bit for each coefficient that is not zero.

To rebuild a pixel you need the sum above it in the pyramid and the three differences beside it, and the same for that
sum one level up, and so on to the top. That is the key to cutouts: **a pixel depends only on the coefficients above it
in the pyramid, a cone that shrinks by half at every level.** A 64 x 64 cutout of a 256 x 256 tile touches about a
sixteenth of the area at the bottom level and less above it. If the decoder could visit only those coefficients it would
do a small fraction of the work.

CFITSIO cannot, for two reasons. First, it decodes a plane into a full-size array and then transforms the whole tile.
Second, the stream is not addressable: the planes and the quadtree nodes are Huffman-coded and packed with no markers,
so the only way to reach coefficient number N is to decode every code before it.

The fast decoder attacks the first reason head-on and the second with an optional index.

## Where CFITSIO spends its time

`build/dev/prof_cf.c` times each stage of `fits_hdecompress`. Nanoseconds per pixel of a full tile:

| image | whole | reading the quadtrees | signs | inverse transform | of which byte shuffles |
|---|---:|---:|---:|---:|---:|
| mask (100 x 100) | 6.9 | 4.1 | 0.4 | 2.5 | 1.3 |
| CFHT lossless (256 x 256) | 23.1 | 12.6 | 5.6 | 4.9 | 3.6 |
| PS1 lossless (256 x 256) | 44.4 | 34.2 | 5.4 | 5.0 | 3.7 |

Reading the quadtrees dominates on every image. It is serial -- one Huffman code after another -- and it keeps one
coefficient per byte, so it leaves most of the register empty. The inverse transform spends more than half its time
moving bytes between the two halves of each 2 x 2 block.

## How the fast decoder works

It keeps the data as bit planes for as long as it can, and turns coefficients into pixels only where a box needs them.

**Bit planes stay packed.** A plane is stored as rows of 64-bit words, the leftmost coefficient in the highest bit. A
*cell* is 64 coefficients. Sixty-four coefficients travel together through almost every step. Only the planes that are
not empty get a *slot*; eight slots form a group whose eight words lie side by side, one cache line, so that all bits of
a coefficient are gathered with one load and one transpose.

**Reading the trees is split from placing them.** One pass reads the Huffman codes of a plane into one byte per node,
appending them to a per-level string; this is the only serial step. A second pass expands the strings of many planes at
once, level by level, so that each step works on whole words instead of waiting for the one before it. On AVX-512 the
four children of up to 32 nodes are produced with one `vpexpandb` and two `vpshufbitqmb`.

**Bitmaps expand with a shuffle.** The 4-bit codes of a bitmap plane become two rows of ones with a byte permute
followed by a bit-shuffle (`vpshufbitqmb`), 32 blocks at a time.

**Signs are scattered with `pdep`.** One `pdep` per cell places the sign bits onto the coefficients that are not zero.

**The inverse transform works on vectors and only where the box is.** For each strip of 64 blocks the planes of a
quarter are transposed into numbers with one bit-matrix product (`gf2p8affineqb`), the three differences and the sum
are combined, and the four pixels of each block are written. A row of blocks whose differences are all zero copies the
sum straight down -- common in masks, where most of the tile is constant. The planner computes, for each level, the
rectangle of blocks the box needs (one block wider on each side when smoothing is on, because smoothing reads the eight
neighbours of a block), so the transform runs over a shrinking cone rather than the whole pyramid.

There are three builds behind one run-time check: AVX-512 (needs `avx512bitalg`, `avx512vbmi2`, `avx512vbmi`, `gfni`,
`bmi2`), AVX2 (needs `avx2`, `bmi2`), and a portable fallback that uses only standard C and compiler vector types. The
portable build was tested on emulated aarch64 as well. The AVX2 and portable builds reach the numbers below mostly by
avoiding needless work -- packed planes, skipped empty rows, no per-pixel branches -- rather than by wide shuffles.

## Smoothing and the 64-bit case

Smoothing (`ZVAL2` not zero) nudges each difference toward the slope its neighbours suggest. It reads the sums of the
eight neighbouring blocks, so the planner widens each level's rectangle by one block on every side, and the decoder can
still skip the rest of the tile. Smoothing is handled in the portable path of the inverse; the AVX-512 strip handles
only the common case of no smoothing and a scale below 2^15, and falls back to the portable path otherwise. The results
are identical either way; the test covers both.

CFITSIO uses 64-bit coefficients whenever `ZBITPIX` is not 8 or 16. Most such tiles do not actually need 64 bits: when
there is no smoothing and the largest sum and difference are small enough, the decoder proves 32 bits suffice and uses
the faster path. The proof is a pair of inequalities on the sum of all pixels, the scale, and the number of planes.
When they do not hold it uses 64-bit arithmetic, which is slower but exact. Damaged streams that overflow are allowed to
wrap around, exactly as CFITSIO's `-fwrapv` arithmetic does; the engine is built with `-fwrapv` for the same reason.

## Results

Microseconds per cutout and per full tile, median of nine rounds, one core, AVX-512 unless noted. CFITSIO decodes the
whole tile and copies out the box, which is what a reader does today.

| image | box | CFITSIO | scalar | portable | AVX2 | AVX-512 |
|---|---|---:|---:|---:|---:|---:|
| mask, 100 x 100 | 64 x 64 | 159 | 198 | 9.8 | 5.6 | 5.3 |
| mask, 100 x 100 | 160 x 160 | 412 | 554 | 36 | 23 | 20 |
| mask, 100 x 100 | full tile | 60 | 100 | 5.8 | 3.6 | 2.9 |
| exposure count, 100 x 100 | 64 x 64 | 148 | 201 | 19 | 10 | 8.7 |
| exposure count, 100 x 100 | 160 x 160 | 378 | 547 | 61 | 38 | 31 |
| exposure count, 100 x 100 | full tile | 57 | 101 | 13 | 7.7 | 5.2 |
| CFHT lossless, 256 x 256 | 64 x 64 | 2285 | 2762 | 119 | 50 | 41 |
| CFHT lossless, 256 x 256 | 160 x 160 | 3551 | 4568 | 229 | 105 | 78 |
| CFHT lossless, 256 x 256 | full tile | 1462 | 2143 | 161 | 84 | 47 |
| CFHT scale 2.5, 256 x 256 | 64 x 64 | 1740 | 1973 | 92 | 35 | 28 |
| CFHT scale 2.5 smoothed, 256 x 256 | 64 x 64 | 2074 | 1984 | 104 | 44 | 40 |
| LS image q4, 100 x 100 | 64 x 64 | 597 | 750 | 61 | 31 | 21 |
| PS1 lossless, 256 x 256 | 64 x 64 | 1033 | 1104 | 78 | 30 | 26 |
| PS1 lossless, 16 x 3072 | 64 x 64 | 2567 | 3219 | 209 | 84 | 73 |

On the mask the AVX-512 decoder is 20 to 30 times faster than CFITSIO. A 160 x 160 mask cutout, the case that cost two
fifths of a training sample, drops from about 410 to 20 microseconds. On the noisier 256 x 256 tiles, where reading the
quadtrees dominates, the speed-up is 30 to 60 times for a 64 x 64 cutout, because the cutout reads far fewer codes.

Correctness is checked in [`../tests/test_hcompress.py`](../tests/test_hcompress.py): every pixel of random images
(masks, noise, star fields, blocks of arbitrary values) at random tile shapes, scales, smoothing, and the 32- and
64-bit variants, plus the three real files, equals CFITSIO. All three builds are tested. `fuzz.c` gives damaged,
truncated and random streams to every build and to the scalar engine, checks that they agree on `to` and on every pixel,
and under AddressSanitizer and UBSan finds any read or write out of bounds; 180,000 rounds passed.

## The index, and why it is not in the engine

The second reason CFITSIO cannot skip -- the stream is not addressable -- can be removed with a small sidecar index. I
built a working prototype (in `build/dev`, not committed). The index stores, for each dense tree plane, one byte per
group of 32 nodes giving the bits that group occupies, and one byte per cell giving the sign count, so the decoder can
jump over the runs of nodes and signs the box does not need. It only indexes the two finest levels, which hold most of
the codes.

The prototype is correct (it agrees with the plain decoder on every box of every real file). Its measured effect, size
as a fraction of the stream, and build time:

| image | index size | 64 x 64 cutout | 160 x 160 cutout | full tile | build time |
|---|---:|---:|---:|---:|---:|
| mask, 100 x 100 | 141% | 4.5 -> 6.3 | 18 -> 23 | slower | 3.3 us |
| LS image q4, 100 x 100 | 4.7% | 20 -> 24 | 62 -> 76 | slower | -- |
| CFHT lossless, 256 x 256 | 5.8% | 40 -> 31 | 81 -> 78 | slower | 26 us |
| PS1 lossless, 256 x 256 | 2.1% | 75 -> 52 | 140 -> 121 | slower | 50 us |
| PS1 lossless, 16 x 3072 | 2.0% | 179 -> 121 | 403 -> 289 | slower | 37 us |

The index pays only for large or wide tiles, and only for cutouts well below the tile size: 1.3 to 1.5 times faster for
a 64 x 64 cutout of a 256 x 256 or a 16 x 3072 tile. It does not pay, and often hurts, in exactly the case that started
this work: the mask tiles are 100 x 100, mostly constant, and dominated by signs and by the fixed cost of visiting the
cells, which the index makes larger, not smaller. Its sidecar for the mask would be larger than the file itself. For a
full tile it is always a loss, because then nothing is skipped and the run bookkeeping is pure overhead.

So the index is a real speed-up for 256 x 256 and wider tiles and a real slowdown for the masks. Because the task's
bottleneck is the masks, and because the committed engine is already 20 to 30 times faster there, I left the index out
of the engine and the contract. If a later workload is dominated by cutouts of large tiles, the prototype shows the way:
add `const uint8_t *index; uint32_t index_len;` to `rl_box`, let `index_len == 1` mean "record the index into `out`
instead of decoding", and spend the two inequalities' worth of planning to turn runs into jumps.

## The limit, and how close this comes

Three costs bound a decode.

**Reading the codes is serial.** Every Huffman code must be read before the next, because its length is known only once
it is decoded. The table-driven reader does about four codes per iteration and spends roughly 2 to 3 cycles per code.
The mask's non-constant tiles hold about 650 codes and 210 signs; at ~2.7 GHz that is near 2 microseconds of pure
reading, and the decoder reaches about 2.9. The 256 x 256 tiles hold 10,000 to 18,000 codes, so reading alone is 10 to
18 microseconds for a full tile, and the measured full-tile times (47 to 48) are within a factor of three of that
floor, the rest being the expansion and the transform. A cutout reads only the codes of the planes and nodes it
reaches, which is why a 64 x 64 cutout of a 256 x 256 tile is three to five times faster than its full tile.

**A constant tile is bound by the output write.** Two thirds of the mask tiles are a single value. For those the decoder
fills the box directly; the cost is one streaming write of the box, and a 160 x 160 int32 cutout is about 100 kB, near
a microsecond.

**A cutout cannot be faster than writing its pixels.** A 160 x 160 int32 cutout is 100 kB; at the machine's write
bandwidth that is on the order of a microsecond, and the mask cutout at 20 microseconds is still bound by reading, not
writing.

The serial code reader is the real floor. Two ideas could lower it and were not finished: reading two independent dense
levels at once by exploiting the self-synchronising Huffman code (estimated 10 to 13 percent on noisy tiles), and
interleaving the reading of one tile with the inverse transform of another across a batch. Both trade clarity for speed
and would need their own correctness story.

## What did not work, or did not pay

Numbers are per non-constant tile unless stated.

- **A smaller inverse transform alone**: rewriting only the pixel arithmetic with fewer instructions gave nothing; the
  stage is bound by the plane-to-number transpose, not the arithmetic.
- **Placing one plane at a time**: latency-bound at about 5,200 cycles against 1,800 when many planes are expanded
  together.
- **Letting the compiler vectorise the AVX-512 inverse**: 273,000 cycles against 26,000 for the intrinsics.
- **Plain vector C instead of intrinsics in the AVX-512 strip**: 5 to 17 percent slower.
- **Choosing the vector count at run time instead of four compiled copies**: 4 to 6 percent slower, so four copies stay.
- **`pext` instead of a byte-and-bit shuffle for bitmaps**: 2.5 to 10 percent slower, and far more code.
- **`BMI2` instead of AVX-512 for the children of nodes**: 4.5 to 6 percent slower.
- **Skipping runs of empty planes with a leading-zero count**: made the tree reader slower, because empty planes are
  already ten cheap bits.
- **16-bit arithmetic at the finest level** (estimated ~5 percent) and **two-way speculative reading of dense levels**
  (estimated ~10 percent): not attempted, judged not worth the complexity for now.
- **The index**: see above. A clear result -- it helps large and wide tiles and hurts the masks.

## Proposed changes to the fixed files

These files are fixed and I did not edit them; the proposals are for the coordinator.

- **`include/bolide.h`**: merge the contents of `engines/hcompress/hcompress.h` (the `rl_box` struct, the two flags,
  the `rl_hcompress_boxes` function type, and the two size limits). Until that merge, each engine folder carries its own
  copy of the header so that the gate, which copies only the engine's own folder, can build it. `hcompress.h` includes
  it with `#include "../hcompress.h"`, which the gate resolves because the copy sits one level up inside the engine; if
  the merge moves the types into `bolide.h`, the engines should include `bolide.h` instead.
- **`docs/contract.md`**: add an `hcompress_boxes` section with the five rules above. The gate rejects an operation it
  does not know, so it cannot score these engines until the contract lists the operation.

## What the next step would be

The engine is correct and fast enough to remove the mask as a bottleneck. If more speed is wanted, the serial code
reader is the place: the two-level speculative read and the batch interleave are the ideas with the most headroom. If a
workload shifts to cutouts of large tiles, finish the index along the lines the prototype shows. Before any of that,
the operation needs to enter the contract so that the gate, not this page, measures it.
