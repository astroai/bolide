# Handoff: bolide

State on 30 December 2026. For whoever goes on with it, a person or an agent. [AGENTS.md](AGENTS.md) has the rules,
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

All of these name commit `8983c4bdd4722bb80947142a97f5ceb53e170dd0`. What has come after it is below, and they take it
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

Nothing that was there has another name, other arguments or another result, except for two errors.
`Array::into_torch_on` itself says that the GPU of a Mac has no float64, and not PyTorch any more. And a server that is
busy when somebody asks for the size of a file gets the question again, where it was a missing file before.

- `python::Goal` and `python::index` take the place of the code for `library=`, `device=` and `file[...]` that each
  library has a copy of. A library deletes its `Goal` and most of its `select.rs`. torchpulsar and torchasdf did so in a
  trial, and all of their tests passed without a change. JAX has devices as well then.
- `python::View::fetch` takes tensors from any device, for a file that somebody writes.
- `Far::put`, `Far::delete` and `Store::sizes`, for arrays that go to a server.
- `lz4_frames`, `Encoder::lz4_frame`, `Encoder::gzip`, `crc32`, `adler32` and `crc32c` in `bolide-codecs`.
- A forked child begins with an empty list of the files that it has changed.
- A hint is no longer than what the disk takes at once. On disks that take 128 KB, three quarters of what was asked for
  never came ahead.
- On macOS, a file that this process has just changed does not count as one that somebody else changes.
- On macOS, a signal could end a forked child when it waited for its threads. `lock::Awaited` can wait there.

## State

All tests pass on Linux with x86-64 and with ARM, and on macOS. On Windows, those in Rust pass, without the two examples
that are Python modules, and nobody has run those in Python. On overlays and on a shared network disk, they passed
before what is new. The fuzz targets ran for 16 hours on 16 cores then, so `lz4_frames` has only seen what the tests of
`fuzz/checks` give it. Only Linux tells that a write of another program is under way, so the tests of that only run
there, and `docs/crates.md` says what it means for others. torchfits 2.0 is 6.2 times as fast as 1.4.1 on 16 cores,
torchhdf5 6 times as fast as h5py, and torchvisibility 7.4 times as fast as casacore.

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

## Tried, and not worth another try

Thread homes on NUMA nodes, `RWF_NOWAIT`, copy-on-write mappings, streaming stores in decoders, leases and inotify to
notice changes of files, a cache of mappings in the main process, page-aligned blocks for all columns, a thread for
`posix_fadvise`, and holding Python's import lock over a fork.
