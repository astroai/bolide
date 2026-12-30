# Handoff: bolide

State on 29 December 2026. For whoever goes on with it, a person or an agent. [AGENTS.md](AGENTS.md) has the rules,
[docs/crates.md](docs/crates.md) says how the crates work, and
[docs/a-reader-for-your-format.md](docs/a-reader-for-your-format.md) how to write a reader on them.

## What this is

What every quick reader of scientific files needs, whatever their format: files and threads that survive a `fork`,
memory for tensors, files on servers, codecs, and the way to PyTorch, JAX and GPUs. It knows no format and no science. It
is private, MIT, and not on PyPI or crates.io.

| Branch | What it is |
| --- | --- |
| `main` | the core |
| `ledger` | which implementation won on which machine, from the first days. Nothing depends on it |

## Who stands on it

All of these name commit `8983c4bdd4722bb80947142a97f5ceb53e170dd0`. Later commits only add this page.

| Library | Reads | Where |
| --- | --- | --- |
| torchfits 2.0 | FITS, reads and writes | `sfabbro/torchfits`, branch `torchfits-2.0`, public |
| torchhdf5 | HDF5, reads and writes | `astroai/torchhdf5`, private |
| torchvisibility | Measurement Sets, UVFITS, UVH5 | `astroai/torchvisibility`, private |
| torchasdf | ASDF | `astroai/torchasdf`, private |
| torchzarr | Zarr 2 and 3 | `astroai/torchzarr`, private |
| torchpulsar | SIGPROC, PSRFITS | `astroai/torchpulsar`, private |

torchhats (HATS and Parquet, private) is Python on pyarrow and does not use bolide. `astroai/io-harness` (private) checks
the answers of these libraries and races them.

**One commit for all.** A module can only have one bolide. So a new commit here is taken by all libraries together, or by
none: change `rev` in each `Cargo.toml`, run their tests, then push. torchvisibility also names commits of torchfits and
torchhdf5, which have to name the same bolide.

## State

All tests pass on Linux (x86-64, and ARM in an emulator), on local disks, overlays and a shared network disk. The fuzz
targets ran for 16 hours on 16 cores. On a Mac it ran on 25 December. torchfits 2.0 is 6.2 times as fast as 1.4.1 on 16
cores, torchhdf5 6 times as fast as h5py, and torchvisibility 7.4 times as fast as casacore.

## Open

1. Should bolide become public? torchfits 2.0 is on a public fork and cannot be built without it. Old commits still have
   the FITS code that is in torchfits now, so somebody may want a fresh history first.
2. For the next commit of the core: `OURS` in `bolide-base/src/files.rs` goes to a forked child, which should begin
   without it.
3. A file that grows by `set_len` ahead of its data is up to 4.7 times slower to write on CephFS than one that grows by
   zeros. torchhdf5 has changed that for its own writer. The writers here have not been tried.
4. Not there yet: LZW (old GeoTIFF files), arrays of 10 or 12 bits as a whole, CRC32C outside of a codec, and a helper that
   takes a grid of chunks and a box.
5. Decoding on the GPU is an experiment, in `lab/gpu` of torchfits.

## Tried, and not worth another try

Thread homes on NUMA nodes, `RWF_NOWAIT`, copy-on-write mappings, streaming stores in decoders, leases and inotify to
notice changes of files, a cache of mappings in the main process, page-aligned blocks for all columns, a thread for
`posix_fadvise`, and holding Python's import lock over a fork.
