# The functions of CFITSIO that torchfits called, without CFITSIO

torchfits 1.x is written in C++ on top of CFITSIO. This library has the functions that it called, with the same names
and types ([include/fitsio.h](include/fitsio.h)). It reads and writes the same bytes, and is written in Rust on top of
bolide. In the library itself, each name begins with `bolide_`, so that a program can have CFITSIO too.

torchfits 2.0 has no C++ any more, and nothing but the tests calls these functions. They stay because they can be
compared with CFITSIO itself, call by call and byte by byte. The Rust modules below them are what counts:
[`bolide-fits`](../crates/bolide-fits/src/lib.rs) asks them what a header means, and has them write headers, tables and
images. So a file from torchfits 2.0 has the cards and the layout that CFITSIO would have given it. Reading goes other
ways, for speed.

## What must hold

1. **The same answers.** The reference is CFITSIO 4.7.0 with the patches of torchfits 1.4.1. For every call that
   torchfits makes, the status, the results, the messages on the error stack and the bytes in the file are equal. Tests
   call both libraries side by side ([tests/both.py](tests/both.py)).
2. **Files are untrusted.** Whatever is in a file, the answer is a status. Never a crash, never an endless loop, never
   memory that the size of the file does not explain. Where CFITSIO crashes or reads outside of its memory, this library
   returns the status that fits best.
3. **No state is shared.** CFITSIO has global tables behind one lock. Here a handle owns all that it needs, so threads
   that read, or write files of their own, never wait for each other. A handle is used by one thread at a time. The
   stack of messages belongs to the thread. Only files that are open for writing are in a list: who opens one of them
   for writing again gets a handle on the same open file, because two that know nothing of each other would undo each
   other's changes. Other threads can have such handles too, and wait for each other in every call. That keeps the file
   sound, but not together what takes several calls, like looking for the last row and writing behind it.
   A fork waits for the lock of the list, so that the child does not find it locked for ever.
4. **Fast by default.** Opening a file and moving to an HDU takes as few reads as possible, a header is parsed once, and
   large arrays go straight between the file and the memory of the caller.

### Where it differs from CFITSIO, on purpose

- File names: `file.fits`, `file.fits.gz`, `file.fits[2]`, `file.fits[SCI,1]`, and sections of images such as
  `file.fits[1:100,1:200]`. No expressions that select rows, columns or pixels, no histograms, no templates, no IRAF
  images. They end with status 125 (URL_PARSE_ERROR) and a message that says so, and `[1:100]` behind a table with 233
  (NOT_IMAGE).
- A section with steps backwards, such as `[13:4:2,*]`, begins with the first pixel that it names. In compressed images,
  CFITSIO begins with pixel 12 here, although CRPIX1 of the section is that of pixel 13.
- Drivers: files on disk, and files packed as a whole with gzip, compress or bzip2, which are unpacked into memory. The
  first bytes of a file tell that, not its name, and if several packed files follow each other, all of them count. No
  networks, no shared memory, no pipes (status 124).
- A file that is open for reading can be opened for writing as well, which CFITSIO refuses (104). Writing to a file that
  is open for reading fails at once (112), and not when it is closed.
- When a header, a table or its heap has to grow and the disk is full, the file stays as it was. CFITSIO has overwritten
  data by then.
- In a damaged file, the next HDU always starts behind the header of this one, where CFITSIO can go in circles. A header
  that is cut has no END, and that is an error every time. CFITSIO accepts some of them once, without their last card.
  The search for END gives up after 2^20 cards.
- Pixels are written with `fits_write_pixels`, which takes a number of threads. A compressed image gets its pixels once,
  right after it was created: all at once, or whole rows of tiles, one band behind the other. CFITSIO can also change
  parts of tiles, for which it has to unpack and pack them again.
- What cannot be compressed fails when the image is created, before anything is written.
- Tables: a table whose rows are cut off, or whose heap starts within its rows, gets no new rows, and loses neither rows
  nor columns (an error comes before any change). CFITSIO clears bytes of such a heap's rows whenever it closes the
  table, as if the data ended with the heap. In the heap, a new array takes the place of the old one only when both are
  inside of the heap, and arrays that share bytes stay as they are. When a row is appended to a table whose heap is
  empty, THEAP follows.
- `ffgerr` knows the statuses that this library returns, and no others.
- Columns with the codes S, U and V (signed bytes, and unsigned numbers of 16 and 32 bits) can be written. CFITSIO knows
  the codes, but not what to do with them.
- Numbers of a wrong type are refused before the table grows for them, and there is no limit of 28,799 bytes for a text.
- The bytes of tiles that are compressed with GZIP or BZIP2 differ, because they come from other encoders. They unpack to
  the same numbers.
- The stack of messages says why the system did not write something. It says nothing about ZSCALE and ZZERO when a
  compressed image does not need them.

## The parts

| Module | What it does |
| --- | --- |
| `errors`, `status` | the stack of messages, and the status codes with their texts |
| `names` | what a file name asks for |
| `open` | opening and creating files, and going to what their names ask for |
| `packed` | files that are packed as a whole |
| `section` | a copy of a file in memory with nothing but a part of its image |
| `storage` | bytes of a file on disk or in memory, read and written through a few windows |
| `file` | an open file: its HDUs, the one that is current, moving, inserting and removing blocks, checksums |
| `header` | the cards of the current HDU: finding, reading, adding, changing, removing |
| `structure` | from a header to the layout of an image or a table |
| `cards` | one card: from a name, a value and a comment to 80 bytes, and back |
| `formats` | TFORM and what follows from it |
| `numbers` | conversions from all number types to those of a file, with scaling and overflow, and from and to text |
| `keys` | keywords with typed values, on top of `header` and `cards` |
| `images` | creating images, and writing their pixels |
| `compressed` | the same for compressed ones |
| `tables` | creating tables, reading and writing whole rows, inserting and removing rows, and removing columns |
| `cells` | writing values into columns: numbers, truth values, bits, texts and missing ones |
| `heap` | arrays of variable length: their descriptors, a place for new ones, and throwing away what nobody uses |
| `c` | the C interface: one function per name in `fitsio.h`, each a few lines long |

`errors`, `names`, `cards`, `formats` and `numbers` know nothing about files. `File`, the struct in `file`, is what C
calls `FITSfile`. It is `#[repr(C)]` and starts with the members that `fitsio.h` shows, which are the truth and not a
copy. What only Rust needs comes after them.

Everything outside of `c` is safe Rust. A function there takes the status, turns pointers into references and slices,
and calls one function of a module. Functions of the modules return `Done<T>`, which is `Result<T, Fail>`, and a `Fail`
means that the messages are on the stack already:

```rust
return fail(status::BAD_DIMEN, format!("this image has {naxis} axes"));
```

## Tests

    export CFITSIO_TREE=…/torchfits/extern/cfitsio     # the patched source, which extern/vendor.sh makes
    pytest compat/tests                                # builds both libraries when they are not there

A test for a function calls it on many inputs, ordinary and odd ones, in both libraries. Where a function takes a
number, text or a header, a loop over random ones finds what nobody thought of. Rust's own tests are for what no C
function shows.

One of them, [tests/attack.rs](tests/attack.rs), calls the functions at random on damaged files and compares nothing:
the library only has to survive. Whoever changes how files are read should let it run for some minutes, with checks for
overflows:

    BOLIDE_FUZZ=100000 CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true \
        cargo test --release -p bolide-compat --test attack
