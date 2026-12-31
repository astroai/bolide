# Handoff: bolide

State on 31 December 2026. For whoever goes on with it, a person or an agent. [AGENTS.md](AGENTS.md) has the rules,
[docs/crates.md](docs/crates.md) says how the crates work, and
[docs/a-reader-for-your-format.md](docs/a-reader-for-your-format.md) how to write a reader on them.

## What this is

What every quick reader of scientific files needs, whatever their format: files and threads that survive a `fork`,
memory for tensors, files on servers, codecs, and the way to PyTorch, JAX and GPUs. It knows no format and no science.
It is public, MIT, and not on PyPI or crates.io.

| Branch | What it is |
| --- | --- |
| `main` | the core |
| `ledger` | which implementation won on which machine, from the first days. Nothing depends on it |

## Who stands on it

The shared commit is `8ca5861c7400232ad6732adb9f7f406a4c88a452`. torchfits and torchzarr name it, and the others are on
their way to it from `0f38c1bb744b532e16ed5fddc1d3b21f0da20462`. What has come after it is below, and they take it
together.

| Library | Reads | Where |
| --- | --- | --- |
| torchfits 2.0 | FITS, reads and writes | `sfabbro/torchfits`, branch `torchfits-2.0` |
| torchhdf5 | HDF5, reads and writes | `astroai/torchhdf5` |
| torchvisibility | Measurement Sets, UVFITS, UVH5 | `astroai/torchvisibility` |
| torchasdf | ASDF | `astroai/torchasdf` |
| torchzarr | Zarr 2 and 3 | `astroai/torchzarr` |
| torchpulsar | SIGPROC, PSRFITS | `astroai/torchpulsar` |

torchhats (HATS and Parquet) is Python on pyarrow and does not use bolide. `astroai/io-harness` checks the answers of
these libraries and races them.

**One commit for all.** A module can only have one bolide. So a new commit here is taken by all libraries together, or by
none: change `rev` in each `Cargo.toml`, run their tests, then push. torchvisibility also names commits of torchfits and
torchhdf5, which have to name the same bolide.

## New since that commit

Nothing that was there has another name, other arguments or another result.

- A file that was changed less than 3 seconds ago did not stay open, so each request opened it and parsed it again. On
  the file systems of Linux whose times are known to be fine, that is only so for 20 ms now, and the file is opened
  once more after the 3 seconds. A small read by torchasdf took 150 µs before, or 2,500 µs with a large header, and
  takes 8 to 12 µs now. A library that asks `File::is_settled` for a cache of its own, as torchzarr does, has nothing
  of it.
- On Windows, `File` hears of every write by another program, also while it is under way (`Watch` in
  `system/windows.rs`). Before, nothing told when a program wrote over old bytes and kept the file open, and whoever
  read it meanwhile could get a part of both versions. It costs about 7 µs for each file.
- On Windows, `File` and `Folder` of bolide-far read from a file that is open in Python without moving its place there,
  and go on when somebody closes it. Ctrl-C ends the wait for a server, a pipe is an error, and a folder is no file.
- Short pieces that are far from each other come 2 to 4 times as quickly from a file in memory, or 4 to 13 times if their
  bytes are in the other order: a column of a table, two of four polarizations, every second pixel. `scatter` turns
  words around while it copies them, and of two loops the longer one runs inside. It now does this for whoever has
  unpacked a chunk, too, with 0.3 to 0.8 ns for each value.

## State

All tests pass on Linux with x86-64 and with ARM, on macOS, and on Windows with x86-64, there without those that need a
`fork`. On overlays and on a shared network disk, they passed for `0f38c1bb`. The fuzz targets ran for 16 hours on 16
cores before the frames of LZ4 and the parts of gzip had theirs, and these ran for 1.7 hours on 2 cores, without a find.
macOS does not tell that a write of another program over old bytes is under way, so the tests of that do not run there,
and `docs/crates.md` says what it means for others. torchfits 2.0 is 6.2 times as fast as 1.4.1 on 16 cores, torchhdf5 6
times as fast as h5py, and torchvisibility 7.4 times as fast as casacore.

No machine with a GPU has run `Goal`. Its way to CUDA is the one of `into_torch_on`, which has. For JAX, several devices
of the CPU stood for others.

## Open

1. Old commits still have the FITS code that is in torchfits now.
2. A file that grows by `set_len` ahead of its data is up to 4.7 times slower to write on CephFS than one that grows by
   zeros. torchhdf5 has changed that for its own writer. The writers here have not been tried, which takes a machine
   with that file system.
3. Not there yet, because nobody has asked for them: LZW as in old GeoTIFF files (torchfits has the one of `.Z`), arrays
   of 10 or 12 bits as a whole, and a helper that takes a grid of chunks and a box. For the last one, torchzarr,
   torchhdf5 and torchvisibility each have their own.
4. Decoding on the GPU is an experiment, in `lab/gpu` of torchfits. It takes a machine with a GPU to go on.
5. On Windows, no file stays open for the next request, because nobody could replace it. An oplock that also has
   `OPLOCK_LEVEL_CACHE_HANDLE` tells when somebody wants to do that, and lets them wait until the file is closed here.
   That takes a thread that listens, and nobody has tried it.

## Tried, and not worth another try

Thread homes on NUMA nodes, `RWF_NOWAIT`, copy-on-write mappings, streaming stores in decoders, leases and inotify to
notice changes of files on Linux, 22 questions to macOS that could have waited for a write, a cache of mappings in the
main process, page-aligned blocks for all columns, a thread for `posix_fadvise`, and holding Python's import lock over a
fork.
