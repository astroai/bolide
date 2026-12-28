# Working on bolide

bolide is the shared core under torchfits and its siblings: it plans which bytes to read and which cells to decode,
and hands them to the fastest kernel that is proven correct. People and agents work on it in the same way. This page is
for both.

- **What must hold** is in [docs/contract.md](docs/contract.md). Read it before you write an engine.
- **How the parts fit** is in [docs/interfaces.md](docs/interfaces.md).
- **How an engine is judged** is in [docs/gate.md](docs/gate.md).
- **What torchfits 2.0, torchhdf5 and torchvisibility stand on** is in [docs/crates.md](docs/crates.md): files, threads,
  memory, tables and headers. Read it before you change something in `crates/`.

## Set up

You need Linux, Python 3.11 or later, Rust 1.89 or later, GCC and bubblewrap. In a copy of the repository:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -e '.[gate]' pytest ruff
    bolide corpus fetch       # 470 MB of real images, which every verdict needs
    bolide machine            # once, in some seconds. Without it, a verdict does not say how far the limit is

After a change in `src/`, or in an engine that `build.rs` lists, run the second line again. The gate judges the core
that it installed, and not what `cargo build` leaves in `target/`.

## Write a faster engine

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

## Rules

1. **Correct first, then simple, then fast.** An answer that differs in one bit is wrong. Between two correct solutions
   within 5% of each other, the shorter one wins.
2. **Only the gate says that an engine is good.** Do not quote a speed that the gate did not measure.
3. **Never touch the gate, the probes or the ledger in the same change as an engine.** After a change to the gate or the
   probes, run `bolide ledger replay`, which judges every engine again and lists the verdicts that differ.
4. **Say why in comments, not what.** Name things so that the code reads like the contract. No dead code, no options
   that nothing uses, no log of past attempts.
5. **Files from archives are untrusted input.** Check every offset and length before use. In Rust, `unsafe` lives only
   where memory from outside comes in, and each block says why it is sound.
6. **A failure is a result.** When an idea does not help, record it with its number, and remove the code.

## Tools

| Language | Format | Check |
| --- | --- | --- |
| Rust | `cargo fmt` | `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo +1.89 check --all-targets` |
| Python 3.11+ | `ruff format` | `ruff check`, `pytest` |
| C17 | `clang-format` | `-Wall -Wextra -Werror` |

torchhdf5 needs `bolide-map`, `bolide-base` and `bolide-pack` on Windows as well. After a change there, a compiler for it
sees most of what can go wrong, and needs no Windows:

    rustup target add x86_64-pc-windows-gnu
    cargo clippy --target x86_64-pc-windows-gnu -p bolide-map -p bolide-base -p bolide-pack --all-targets -- -D warnings

After a change to a docstring of `bolide.open` or what it returns, run `python docs/make_reference.py`. The programs in
`docs/` and `examples/` are tests, too: `pytest tests/test_documents.py tests/test_examples.py`.

Lines are at most 120 characters. The library needs nothing but Python. The gate also needs NumPy, fitsio and astropy.

Test images are looked up in `$BOLIDE_DATA`, by default `~/.cache/bolide/data`.

After a change to how files are read or written, `BOLIDE_FILES=5000 pytest tests/test_random_files.py
tests/test_random_writes.py` goes through many more random files than a normal run, and `BOLIDE_SEED=2` through others.
With `$CFITSIO_TREE`, the source of CFITSIO, its `fitsverify` has a look at them, too.

**Timing needs a quiet machine.** Wrap every timed run in `flock /tmp/bolide-timing.lock`, so that two of them never
overlap, and keep other work light meanwhile.
