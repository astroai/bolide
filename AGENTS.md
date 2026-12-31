# Working on bolide

bolide is what every quick reader of scientific files needs, whatever their format is. People and agents work on it in
the same way, and this page is for both.

## What belongs here

**No format, and no science.** What only one format needs goes into the library for that format. What a second library
needs as well comes here, once, and without a word about where it came from. A test refuses the names of formats in the
code of the crates.

**Bytes and not numbers.** bolide is for I/O that is quick, that adapts to the machine and does not break: files of any
size, on disks and on servers, caches, and transfers to any device, from one core to a cluster. It has as little math as
possible. So it finds, moves, unpacks and keeps bytes, and turns them around. It does not change what a number says:
scale and offset, other types, missing values, statistics, resampling and gradients are for others. A codec may compute,
as zfp does, when the bytes in the file mean nothing without that.

**For any library of arrays.** NumPy, PyTorch and JAX take the arrays today, and what comes next may be written in Rust.
So everything works without Python, what is about one of them stays in `src/python`, and nothing else may depend on it.
What only one of them is good at belongs into a library for that one.

**Others stand on it:** torchfits, torchhdf5 and torchvisibility, each on a commit that it names. So public functions
keep their names, arguments and results. If one has to change, say in the commit what its users have to do.

## Set up

You need Rust 1.89 or later, a C compiler for libdeflate and zstd, and for some of the tests Python 3.11 or later:

    python3 -m venv .venv && . .venv/bin/activate
    pip install pytest ruff numpy

The tests of a library skip what is not installed, so add as much as you like of `torch`, `jax`, `pyarrow`, and of
`fsspec`, `aiohttp` and `s3fs` for files on servers.

## Where things are

| | Code | Tests |
| --- | --- | --- |
| arrays, files, threads, memory | `crates/bolide-base`. `src/lib.rs` names its parts | next to the code, `crates/bolide-base/tests` |
| the way to PyTorch, JAX, NumPy and GPUs | `crates/bolide-base/src/python` | `tests/test_base.py`, with the module `examples/handoff.rs` |
| files in memory | `crates/bolide-map` | `crates/bolide-map/tests` |
| DEFLATE, BZIP2, wide registers | `crates/bolide-pack` | `crates/bolide-pack/tests`, `fuzz` |
| all other codecs | `crates/bolide-codecs` | `crates/bolide-codecs/tests`, with chunks of the original libraries, and `fuzz` |
| small pieces of a file | `crates/bolide-gather` | next to the code |
| files on servers | `crates/bolide-far`. The part in Python is `src/far.py` | next to the code, and `tests/test_far*.py` with a server that makes mistakes |
| the examples for a new format | `examples/npy_reader`, `examples/netcdf_reader` | `tests/test_documents.py`, `tests/test_netcdf_reader.py` |

Before you change something in `bolide-base`, read [docs/crates.md](docs/crates.md): files, threads, memory, and what a
`fork` does to them.

## Change something

1. Write the smallest test that fails, next to the tests of the same code, and then the code.
2. Correct what describes it: the comment of the function, the front page of the crate, and
   [docs/crates.md](docs/crates.md) if somebody who builds a reader should know.
3. Run what your change concerns, and the checks below.
4. After a change of something that others call, run the tests of the libraries that stand on it, with their
   dependencies on your copy: `cargo --config 'patch."https://github.com/astroai/bolide".bolide-base.path="…"'`.

## Rules

1. **Correct first, then simple, then fast.** An answer that differs in one bit is wrong. Between two correct solutions
   within 5% of each other, the shorter one wins.
2. **Files are untrusted input.** Check every offset and length before use. A damaged file is an error, and never a
   panic, a wrong number, or memory that its size does not explain. `unsafe` is an error in every crate, except in
   modules that say why they need it, and each block says why it is sound.
3. **A child process can come from a `fork` at any moment**, while other threads hold any lock. So whatever outlives a
   call has a lock of `bolide_base::lock`. Clippy refuses the others.
4. **No C or C++ library for a format**, except to compare with it. libdeflate and zstd are the exceptions so far,
   because nothing in Rust is as quick for one stream.
5. **Say why in comments, not what.** No dead code, no options that nothing uses, no log of past attempts.
6. **A failure is a result.** When an idea does not help, say so in the commit with its number, and remove the code.

## Tools

| Language | Format | Check |
| --- | --- | --- |
| Rust | `cargo fmt` | `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test -p CRATE`, `cargo +1.89 check --workspace --all-targets --all-features` |
| Python 3.11+ | `ruff format` | `ruff check`, `pytest` |

Lines are at most 120 characters. Libraries on bolide work on Windows as well. A compiler for it sees most of what can
go wrong, and needs no Windows, only `gcc-mingw-w64-x86-64` for the libraries in C:

    rustup target add x86_64-pc-windows-gnu
    cargo clippy --target x86_64-pc-windows-gnu --workspace --exclude npy_reader --exclude netcdf_reader --exclude bolide-checks \
        --all-targets -- -D warnings

After a change to a decoder, or to anything else that takes bytes of others, let the fuzzer run for a while: [what must
hold whatever the bytes are](fuzz/README.md).

**Timing needs a quiet machine.** Wrap every timed run in `flock /tmp/bolide-timing.lock`, so that two of them never
overlap, and compare release builds only, the old one and the new one in turns.
