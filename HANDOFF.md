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

The shared commit is `952abc6b59bba180ff965654535aaaa657ed3999`, and the libraries are on their way to it from
`8ca5861c7400232ad6732adb9f7f406a4c88a452` or from `0f38c1bb744b532e16ed5fddc1d3b21f0da20462`. What has come after it is
below, and they take it together. The tests of torchzarr, torchasdf, torchpulsar and torchvisibility pass with it.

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

- A `FarFile` notices when somebody replaces the file on S3 or on a web server while it is open. Before, whoever read on
  got a mix of two versions, without a word. Now that is an error, and whoever opens the file again gets the new one.
  The answers bring their version along, so it takes no further question. A `Store` in Rust can say it with
  `size_with_edition` and `wait_with_edition`, and one that does not works as before.
- Web servers that say of a `.gz` file that its content is packed, or that pack any file on the way, gave wrong bytes
  for a part, or no file at all. Now the bytes are those of the file.
- **Files of servers can stay on a disk of the machine** (`Cache` and `Cached` in `bolide-far`, `BOLIDE_CACHE` for
  users). A file that is read again takes a question about its tag and no bytes: 0.7 s instead of 8.6 s for 5 MB from
  Zenodo, and 0.4 s instead of 2.7 s from LIneA. It holds for S3 and for web servers.
- Numbers whose bytes are in the other order come about 2 to 5 times as quickly from memory on processors with AVX2 if
  20 or more bytes of them lie side by side, and `swap` is up to 8 times as quick. `bolide-gather` now stands on
  `bolide-pack` as well, which has the loops for that.
- A server that is busy and says for how long is asked again after that time, if it is no more than 90 seconds.

Tried on real servers: Zenodo (says to wait, and names no length with its parts), Hugging Face (sends on to another
address) and LIneA. The one of the CDS for catalogues in pieces knows no parts and names no length, which is an error
here.

## State

All tests pass on Linux with x86-64 and with ARM, on macOS, and on Windows with x86-64, there without those that need a
`fork`. On overlays and on a shared network disk, they passed for `0f38c1bb`. The fuzz targets ran for 16 hours on 16
cores before the frames of LZ4 and the parts of gzip had theirs, and these ran for 2.7 hours on 2 cores, without a find.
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
6. Files on servers. Google's and Azure's own file systems say the version of a file in ways that `far.py` does not know
   yet, so there nobody notices that a file is replaced, and nothing stays on a disk. A server that knows no parts or
   names no length could give all of a file to the cache first. Two processes that want the same file for the first time
   both ask for it. And the cache asks about each file each time: somebody who knows that nothing changes, or who has no
   server for a while, may want to say that it need not.

## Tried, and not worth another try

Thread homes on NUMA nodes, `RWF_NOWAIT`, copy-on-write mappings, streaming stores in decoders, leases and inotify to
notice changes of files on Linux, 22 questions to macOS that could have waited for a write, a cache of mappings in the
main process, page-aligned blocks for all columns, a thread for `posix_fadvise`, and holding Python's import lock over a
fork.
