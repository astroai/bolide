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

All of these name commit `0f38c1bb744b532e16ed5fddc1d3b21f0da20462`, torchpulsar and torchvisibility in pull requests
that are still open. What has come after it is below, and they take it together.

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

- With `OMP_PROC_BIND` or `OMP_PLACES`, OpenMP binds the thread that loads it to one core. The pool asks it for all of
  its cores then, and only found it if everybody could see its functions. In PyTorch for ARM nobody can, so everything
  ran on one core there.
- `changing::open` and `changing::hold` wait for the bytes of a file that `Draft::at_once` has just made. Before, `hold`
  could give an empty file, and both a file whose first write was still under way.
- On Windows, a file that another program removes or replaces is not forbidden for a moment any more. A library that
  removes files itself does it with `system::patiently`.

## State

All tests pass on Linux with x86-64 and with ARM, and on macOS. On Windows, those in Rust pass, without the two examples
that are Python modules, and nobody has run those in Python. The tests in Python of torchzarr, torchasdf, torchhdf5 and
torchvisibility do run there. On overlays and on a shared network disk, they passed before what is new. The fuzz targets
ran for 16 hours on 16 cores then, so `lz4_frames` has only seen what the tests of `fuzz/checks` give it. Only Linux
tells that a write of another program is under way, so the tests of that only run there, and `docs/crates.md` says what
it means for others. torchfits 2.0 is 6.2 times as fast as 1.4.1 on 16 cores, torchhdf5 6 times as fast as h5py, and
torchvisibility 7.4 times as fast as casacore.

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
