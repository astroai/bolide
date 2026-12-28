# Working on bolide

bolide reads and writes FITS files for PyTorch and others. People and agents work on it in the same way, and this page
is for both. [The documents](docs/README.md) show what users see.

## Set up

You need Python 3.11 or later, Rust 1.89 or later and a C compiler. In a copy of the repository:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -e '.[gate]' pytest ruff

Changes in Python count at once. After one in Rust, or in an engine that `build.rs` lists, run `pip install -e .` again.
With these settings, that takes some seconds and not three minutes, for tests and not for measurements:

    export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_INCREMENTAL=true

## Where things are

| | Code | Tests |
| --- | --- | --- |
| `bolide.open`, `bolide.info`, and tensors that come and go | `python/bolide/core.py`, `contents.py`, `tensors.py` | `tests/test_many_images.py`, `test_hdus.py`, `test_tensors.py` |
| the functions for C, on which `bolide.open` stands | `src/c_api.rs`, `include/bolide_core.h` | `tests/test_c_interface.py` |
| which bytes to read, and how to decode them | `src/`, in the order that `src/lib.rs` gives | `tests/test_core.py`, `test_images.py` |
| headers, tables, writing: what torchfits 2.0 calls as `bolide._native` | `crates/bolide-fits/src`, and `crates/bolide-fits/src/python` for its functions | `tests/test_headers.py`, `test_tables.py`, `test_new_*.py`, `test_changed_*.py` |
| what a header means, and how to write one | `compat/` | `compat/tests` |
| arrays, files, threads, memory, also for torchhdf5 | `crates/bolide-base` | `cargo test -p bolide-base`, `tests/test_base.py` |

`head -n 1 tests/test_*.py` says what each of the others is about, and [docs/interfaces.md](docs/interfaces.md) has all
folders. Before you change something in `crates/`, read [docs/crates.md](docs/crates.md): files, threads, memory, and
what a `fork` does to them.

## Change something

1. Write the smallest test that fails, in the file about its subject, and then the code.
2. Correct what describes it:
   - the docstring of something public. `python docs/make_reference.py` then makes the reference again
   - `python/bolide/_native.pyi` for `bolide._native`, and `include/bolide_core.h` for C
   - [the page about errors](docs/when-something-goes-wrong.md) for a new error that users will meet, with a case in
     `tests/test_documents.py`
3. Run what your change concerns, and the checks below. The programs in `docs/` and `examples/` are tests, too:
   `pytest tests/test_documents.py tests/test_examples.py`.

## Rules

1. **Correct first, then simple, then fast.** An answer that differs in one bit is wrong. Between two correct solutions
   within 5% of each other, the shorter one wins.
2. **Files from archives are untrusted input.** Check every offset and length before use. A damaged file is an error,
   and never a panic, a wrong number, or memory that its size does not explain. In Rust, `unsafe` lives only where
   memory from outside comes in, and each block says why it is sound.
3. **What torchfits 2.0 calls keeps its name, its arguments and its results**, and so do the public functions of
   `bolide-base`, `bolide-map`, `bolide-pack` and `bolide-codecs`, on which other libraries stand.
4. **Say why in comments, not what.** Name things so that the code reads like the contract. No dead code, no options
   that nothing uses, no log of past attempts.
5. **Only the gate says that an engine is good.** Do not quote a speed of one that the gate did not measure.
6. **Never touch the gate, the probes or the ledger in the same change as an engine.** After a change to the gate or the
   probes, run `bolide ledger replay`, which judges every engine again and lists the verdicts that differ.
7. **A failure is a result.** When an idea does not help, record it with its number, and remove the code.

## Tools

| Language | Format | Check |
| --- | --- | --- |
| Rust | `cargo fmt` | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p CRATE`, `cargo +1.89 check --workspace --all-targets` |
| Python 3.11+ | `ruff format` | `ruff check`, `pytest` |
| C17 | `clang-format`, such as `uvx clang-format@23.1.8 -i FILE` | `-Wall -Wextra -Werror` |

Without `--workspace` or `-p`, cargo only looks at the crate in `src/`. Lines are at most 120 characters. Version 18 of
clang-format breaks some lines in another way. `compat/include/fitsio.h` has the layout of CFITSIO's own header, so
`.clang-format-ignore` names it. The library needs nothing but Python. The gate also needs NumPy, fitsio and astropy.

torchhdf5 needs `bolide-map`, `bolide-base`, `bolide-pack` and `bolide-codecs` on Windows as well. After a change there,
a compiler for it sees most of what can go wrong, and needs no Windows:

    rustup target add x86_64-pc-windows-gnu
    cargo clippy --target x86_64-pc-windows-gnu -p bolide-map -p bolide-base -p bolide-pack -p bolide-codecs \
        --all-targets -- -D warnings

After a change to how files are read or written, `BOLIDE_FILES=5000 pytest tests/test_random_files.py
tests/test_random_writes.py` goes through many more random files than a normal run, and `BOLIDE_SEED=2` through others.
With `$CFITSIO_TREE`, the source of CFITSIO, its `fitsverify` has a look at them, too.

**Timing needs a quiet machine.** Wrap every timed run in `flock /tmp/bolide-timing.lock`, so that two of them never
overlap, and keep other work light meanwhile.

## Write a faster engine

The inner loops are engines, which compete for their place. [The contract](docs/contract.md) says what must hold, and
[the gate](docs/gate.md) how it judges. It needs Linux, GCC, bubblewrap, real images, and the limits of your machine:

    bolide corpus fetch       # 470 MB of images, into $BOLIDE_DATA or ~/.cache/bolide/data
    bolide machine            # once, in some seconds. Without it, a verdict does not say how far the limit is

The gate judges the core that `pip install -e .` has installed, without the settings above, and not what `cargo build`
leaves in `target/`.

1. **Choose an operation.** `rice_cells` and `hcompress_boxes` decode, and `to_float32` converts what was decoded. They
   are kernels, each of them one C function. `image_cutouts` is a whole reader. `bolide scoreboard` shows where the
   most time is left, once your ledger has verdicts.
2. **Copy the engine that comes closest**, for example `engines/to_float32/avx512`, and give the copy a `name` of its
   own in `engine.toml`.
3. **Make it fast.** A small program of your own that calls your library and the old one in turns answers in seconds.
   Try rows of 64 to 160 pixels as well as long ones, with data that fit into the cache, or you measure the memory.
4. **Race it** against the best engine as often as you like. This takes half a minute, and nothing is kept:

       bolide gate engines/to_float32/mine --against engines/to_float32/avx512

5. **Ask for the verdict** when it wins there. The ledger of a fresh copy is empty, and the first engine in it is always
   promoted. So let the gate judge the best old engine first, and then yours:

       bolide gate engines/to_float32/avx512
       bolide gate engines/to_float32/mine

An engine that is accepted but not promoted stays only if it teaches something, and its `about` says what. One that is
promoted gets into the library through the lists in `build.rs` and `src/kernels.rs`, if the machines that build the
library have its compiler.

**Any language will do** that can export a C function. C, Rust and Zig are there already. A compiler has to be on your
`PATH`. The gate finds it there, also in a home folder, and shows its folder to the build, which sees nothing else of
your files. For the `checked` build, C, C++ and Rust have `-fsanitize=address`. Zig has not, but it can write C, for
which GCC has it. `engines/to_float32/zig` shows how.
