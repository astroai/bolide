# Documents

Begin with the first page of the group that fits you. Most pages show a program that you can copy, and then say what
there is to decide.

**You have FITS images, and want pixels in Python**

| You want to | Read |
| --- | --- |
| open a file, find the right image in it, and read a part | [First steps](first-steps.md) |
| cut out the objects of a catalogue, and write the results | [From a catalogue to cutouts](cutouts.md) |
| train a network with PyTorch or JAX, or work with NumPy alone | [Training](training.md) |
| know which type the numbers have, and what NaN means | [Types and missing pixels](types-and-missing-pixels.md) |
| read from a network or a slow disk, or keep an index | [Slow storage, and an index](storage-and-index.md) |
| understand an error, or a result that surprises you | [When something goes wrong](when-something-goes-wrong.md) |
| look up a function or an argument | [Reference](reference.md) |

**You write a program or a library**

| You want to | Read |
| --- | --- |
| read FITS images in C, C++, or another language that calls C | [From C](from-c.md) |
| read headers, images and tables in Rust | [From Rust](from-rust.md) |
| bring files of another format to PyTorch, JAX and NumPy | [A reader for your format](a-reader-for-your-format.md) |
| know what each crate has, and what we have learnt about files, threads and memory | [The crates](crates.md) |

**You want to make bolide better**

[AGENTS.md](../AGENTS.md) says how to work on it. These pages are about how it works inside: [the contract](contract.md)
of its inner loops and where it differs from CFITSIO, [how the parts fit](interfaces.md),
[the format of the index](index-format.md), [HCOMPRESS](hcompress.md), [the gate](gate.md) that judges engines,
[its test images](corpus.md), and [the limits of the machine](limits.md).

## Programs to copy

Each of them works at once, on files that it makes itself, and with yours as arguments. Its first lines say how.

- [`look_at_a_file.py`](../examples/look_at_a_file.py) shows the HDUs, the header, the shape and the type, and reads a
  part.
- [`cutouts_for_a_catalogue.py`](../examples/cutouts_for_a_catalogue.py) goes from positions on the sky to a file with
  all cutouts and their rows of the catalogue, or to the list that the next one reads.
- [`train.py`](../examples/train.py) trains a small network with PyTorch, with several workers.
- [`whole_image.py`](../examples/whole_image.py) runs a network over a whole image, and writes an image and a table for
  DS9 and TOPCAT.
- [`jax_cutouts.py`](../examples/jax_cutouts.py) measures how bright stars are in a compiled function of JAX, with 64
  bits.
- [`numpy_only.py`](../examples/numpy_only.py) adds up the cutouts of thousands of objects.
- [`many_cutouts_from_slow_storage.py`](../examples/many_cutouts_from_slow_storage.py) makes an index, keeps it, and
  shows what it saves.
- [`c/cutouts.c`](../examples/c/cutouts.c) cuts out pixels in C.
- [`rust/look`](../examples/rust/look/src/main.rs) shows HDUs, a keyword, an image and columns of a table in Rust.
- [`npy_reader`](../examples/npy_reader/src/lib.rs) is a Python module in Rust that reads another format.
