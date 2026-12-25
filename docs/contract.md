# The contract, version 1

An engine is any program that does one operation. It is correct when its answer equals the reference bit for bit, and it
is good when it comes close to the limit of the machine. This page says what each operation must do. The gate checks
every rule here, and nothing else counts.

The reference is CFITSIO for FITS files, casacore for Measurement Sets and the HDF5 library for HDF5. Nothing else uses
them: an answer has to equal theirs, but bolide never calls them. Two floats are equal when their bits are equal, or
when both are NaN. So the smallest numbers stay what they are, and minus zero is not zero.

## Operation `rice_cells`

A kernel. It turns compressed bytes into stored integers. The C types are in [`include/bolide.h`](../include/bolide.h).

A stream is one tile compressed with RICE_1, which some files call RICE_ONE, as section 10.4.1 of the FITS standard 4.0
defines it: the first pixel raw and big-endian, then blocks of `block` pixels, each with its own field for the number of
low bits. A cell starts where a block starts. Its state holds everything a decoder needs: the bit position and the
previous pixel.

1. **Integers are exact.** For `bytepix` 1 a pixel is an unsigned byte. For 2 it is a signed 16-bit integer, and for 4 a
   signed 32-bit integer. Differences wrap around in the same width. `last` in a state follows the same rule.
2. **All cells of one call have `n_px` pixels.** `n_px` can be any number from 1 up. When it is not a multiple of
   `block`, the cell ends its tile, and its last block is short.
3. **The end state is exact.** `to[i]` holds the bit position just after the last pixel of the cell, and that pixel. The
   caller compares it with the next entry of the index. This is how damage is noticed.
4. **A kernel reads inside `src[0 .. len + RL_PADDING)` and nowhere else.** The padding can hold any bytes, and they
   never change an answer. Bits past `len` count as zero.
5. **A kernel writes `out[0 .. n_cells * n_px)` and `to[0 .. n_cells)` and nowhere else.** `out` is aligned to 64 bytes.
   `src` has no alignment.
6. **Damaged streams are safe.** A stream may hold any bytes, and a state may point anywhere, even past the end. The
   kernel returns in bounded time, within the rules for reading and writing. What it writes to `out` is unspecified.
   When it returns -1, so is `to`. When it returns 0, the end states are those of rule 3, because the caller notices
   damage by them. A cell that runs past the end of its stream has any position past the end, and one that starts there
   has any end state.
7. **Calls are independent.** Many threads may call at once. A kernel starts no threads, keeps no results, and opens no
   files. It may keep scratch memory per thread, and gives back what it takes from the heap. Static memory that all
   threads share can be filled in the first call, and does not change after it.
8. **A kernel is a guest in its caller's thread.** It uses at most 256 KB of stack, and works for at most 0.25 s while
   it is loaded. It keeps the registers that belong to its caller, and leaves the processor as it was: how it rounds,
   how it treats the smallest numbers, and no MMX registers in use. A library that is built with `-ffast-math` can
   change that when it is loaded.

## Operation `to_float32`

A kernel. It turns stored integers into physical values.

    value = (float) (stored * scale + zero)                    without dithering
    value = (float) ((stored - dither + 0.5) * scale + zero)   with dithering

1. **Every step is a separate float64 operation**, rounded to nearest, in the order written. The result is rounded to
   float32 once. Multiplication and addition are never fused. On four survey images a fused multiply-add changed 14% of
   all pixels, among them every pixel that is exactly zero in one image.
2. **Missing pixels become NaN**, when `RL_HAS_BLANK` is set and the stored value equals `blank`. This comes before
   the next rule, when `blank` is `RL_ZERO_CODE`.
3. **`RL_EXACT_ZERO`** makes the stored value `RL_ZERO_CODE` exactly 0. This is how SUBTRACTIVE_DITHER_2 keeps zeros.
4. `in` and `out` never overlap. They and `dither` are aligned to 4 bytes, and each may start at another distance from a
   multiple of 64. `n` can be any number from 0 up.
5. **Calls are independent, and a kernel is a guest**, as for `rice_cells`.

## Operation `image_cutouts`

A reader. It takes a file and positions, and returns pixels. The engine is a Python module, which can wrap anything:

```python
def prepare(path, hdu, sidecar):  # optional: write one file that speeds up later reads
def open(path, hdu, sidecar=None):  # returns an object with .shape and .cutouts
image.shape  # (height, width)
image.cutouts(corners, height, width, out)  # fills out, a float32 array of shape (n, height, width)
```

`corners` is an int64 array of n pairs `(y, x)`, the lowest pixel of each cutout, counted from zero. Every cutout lies
inside the image.

1. **Values equal CFITSIO's** for `TFLOAT`, with NaN for missing pixels, for every codec that it reads and for images
   without compression. Rule 6 lists the exceptions.
2. **A keyword that is absent takes the default of the FITS standard.** `BYTEPIX` is 4 and `BLOCKSIZE` is 32.
3. **Damage raises an exception, or returns.** It never crashes, hangs, or touches memory it does not own. This holds for
   the reference too. CFITSIO 4.6 crashes on some damaged files, so its pixels are the answers, but as an engine it is
   rejected.
4. **Preparation is declared.** The sidecar holds at most a tenth of the bytes of the file. The time of `open` counts,
   both for a request of a thousand cutouts and for one of ten. After `open`, the memory of the process has grown by at
   most the size of the file plus 64 MB, which is there for libraries and tables. Decoding a whole image in advance
   breaks this rule, also when the image is small enough to fit.
5. **One thread**, unless the request says otherwise.
6. **Where CFITSIO surprises, astronomers get what the file says:**
   - Floats that are stored as floats keep their value: infinite ones, the smallest ones and minus zero too. When
     CFITSIO looks for missing pixels, it takes infinite ones for missing and the other two for 0.
   - A float64 beyond the range of float32 becomes infinite. CFITSIO reports an error.
   - `BSCALE` and `BZERO` apply to all tiles. CFITSIO forgets them for tiles in the columns `GZIP_COMPRESSED_DATA` and
     `UNCOMPRESSED_DATA`.
   - 64-bit integers are read from `GZIP_1`, `GZIP_2` and `NOCOMPRESS` tiles too, which CFITSIO 4.6 and 4.8 cannot do.
     An integer that is not scaled is rounded to float32 once, not first to float64.
   - One thing is taken from CFITSIO although the standard does not know it: when `BZERO` is 32768, the integers in
     `PLIO_1` tiles, and so `BLANK` among them, are 32768 higher than `BZERO` and `BLANK` say.

## Speed

Time is wall-clock time, measured outside the engine's process. An engine and the one it wants to replace run in turns,
in the same session, on the same probes. No position is used twice. The score is the limit of the machine divided by the
measured time. A score above 1 means that the limit is wrong or that work was hidden, and the gate finds out which.

An engine replaces the current one when the lower end of the 95% confidence range of its gain is above 5%.

## Changes to this page

Anyone may add a test or tighten a rule at any time. A rule is loosened, and a test removed, only at a release review.
