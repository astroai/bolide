# bolide

bolide has what every quick reader of scientific files needs, whatever their format is. Whoever knows where the numbers
are in their files writes that part, and gets the rest from here:

- arrays that PyTorch, JAX and NumPy take over without a copy,
- threads that all readers of a process share, and that work in the child processes of a `DataLoader`,
- files on quick disks, on the shared storage of a cluster, and on servers such as S3, whose files can stay on a disk
  here,
- codecs from DEFLATE to zstd, Blosc, szip and zfp,
- many small pieces of a file with few reads, such as a box of an array or a column of a table,
- answers that never mix two versions of a file that another program writes to (macOS does not tell while it writes over
  old bytes, so it has to make a new file there), and changes that leave the old file or the new one, even if the
  program ends in the middle.

It is written in Rust, and there is nothing in it about any format or any science. Its name is that of a very bright
meteor, and in French also of a very fast car.

This is version 0.1. It is not released yet, and its functions can still change.

## What stands on it

| Library | Files |
| --- | --- |
| torchfits 2.0 | FITS, for images and tables of astronomy |
| torchhdf5 | HDF5 and netCDF-4, in any field |
| torchvisibility | Measurement Sets, UVFITS and UVH5 of radio telescopes, and Zarr |

They read real files several times as fast as the libraries that people use for these formats today, and give the same
numbers. Each of them says how that was measured.

## The crates

| Crate | What it is for |
| --- | --- |
| [`bolide-base`](crates/bolide-base/README.md) | arrays, open files, threads, memory, errors, and the way to Python. Every reader begins here |
| [`bolide-map`](crates/bolide-map/src/lib.rs) | files in memory without a copy, and an error instead of a crash when somebody cuts them off |
| [`bolide-pack`](crates/bolide-pack/README.md) | DEFLATE and BZIP2 for blocks of numbers, and loops for wide registers |
| [`bolide-codecs`](crates/bolide-codecs/README.md) | the other codecs for chunks of arrays |
| [`bolide-gather`](crates/bolide-gather/README.md) | many small pieces of a file with few and short reads |
| [`bolide-far`](crates/bolide-far/README.md) | parts of files on servers, many at the same time, whole small files that are new, a folder on a disk where files of servers stay, and files that only Python can read |

None is on crates.io yet, so name a commit of this repository. Rust has to be 1.89 or later:

```toml
bolide-base = { git = "https://github.com/astroai/bolide", rev = "…", features = ["python"] }
```

It is tested on Linux with x86-64 and 64-bit ARM processors, on macOS with Apple's own, and on Windows with x86-64.

## Where to go next

- **You have files of a format that nobody reads quickly:** [a reader for your format](docs/a-reader-for-your-format.md)
  goes through a small one step by step, and says which of the usual parts of a format are here already.
- **You know what you need:** [the crates](docs/crates.md) says how to use files, threads and memory, with what we have
  learnt about them.
- **You want to make bolide better:** [AGENTS.md](AGENTS.md), for people and for agents.
