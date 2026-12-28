# What must hold whatever the bytes are

A file can be cut, a disk can lose a block, and somebody can write a file by hand. Then bolide says what is wrong, and
does not panic, does not take memory by the gigabyte, does not go in circles, and never gives other numbers without a
word. The checks here take any bytes, make something damaged of them, and see that this holds. They also compare what
does the same in two ways: our DEFLATE and BZIP2 with those of other libraries, many streams in turns with one after the
other, what comes out of a chunk with what went into it, and pieces that were read together, also from a server that
makes mistakes, with the same bytes of the file.

| Folder | Content |
| --- | --- |
| `checks/` | the crate `bolide-checks`, a member of the workspace. Its `TARGETS` are functions that take `&[u8]` |
| `corpus/TARGET/` | small cases for each of them |
| `targets/` | the program for libFuzzer, in a workspace of its own, so that nothing else depends on it |
| `run.sh` | runs it for hours on a large machine |

## As a test

    cargo test -p bolide-checks

replays the corpus on any Rust, and makes 300 more cases of it for each target, always the same ones. That takes some
seconds, with overflow checks. `BOLIDE_FUZZ=100000 cargo test -p bolide-checks chunks` makes more of them, here for the
targets with `chunks` in their name.

## With libFuzzer

It sees which lines a case reaches, and goes on from those that reach new ones, so it finds far more.

    fuzz/run.sh 12 32                 # 12 hours on 32 cores, all targets in turns
    fuzz/run.sh 0.5 2 deflate bzip2   # half an hour on 2 cores for two of them

The script says in its first lines what it needs and what it leaves. For a single target by hand:

    cd fuzz
    cargo +nightly fuzz build --fuzz-dir . --release --debug-assertions all
    BOLIDE_TARGET=chunks target/x86_64-unknown-linux-gnu/release/all /tmp/chunks corpus/chunks

New cases go to the first folder, here `/tmp/chunks`. `CC=clang CFLAGS=-fsanitize=address` lets the AddressSanitizer see
the libraries in C as well. To see which lines the cases reach, replay a corpus with coverage:

    RUSTFLAGS="-C instrument-coverage" LLVM_PROFILE_FILE=/tmp/%p.profraw cargo test -p bolide-checks

and give the file to `llvm-profdata merge` and `llvm-cov show`. A target that stops at the first check of a decoder
finds nothing, so look at that after a change of a target.

## What to do with a find

`run.sh` leaves a file for each in `finds/TARGET/`, and the test leaves one in `/tmp/bolide-finds/TARGET/`.

1. See it fail in a normal test: `BOLIDE_CASE=path/to/TARGET/file cargo test -p bolide-checks`. The name of the folder
   is that of the target.
2. Make it smaller: `BOLIDE_TARGET=chunks .../all -minimize_crash=1 -runs=100000 file`.
3. Find out who is wrong. It can be the check, which then expects too much.
4. Write the smallest test that shows the fault where the other tests of that code are, and repair the cause.
5. Put the small file into `corpus/TARGET/` with a name that says what it is, such as `no-codes`.

## How to add a target

1. Write a function in `checks/src` that takes `&[u8]` and panics when something does not hold. `Choices` turns the
   first bytes into numbers. Begin with something valid and damage it where it matters, because hardly any case gets
   past the first check of a decoder otherwise. Compare with a simple model, or with another way to the same answer,
   wherever there is one: a wrong number is worse than a panic.
2. Whatever can take memory or time belongs in `limits::within`.
3. Add it to `TARGETS` in `checks/src/lib.rs`, and to the list at the end of `checks/tests/replay.rs`.
4. Put some small cases into `corpus/`. All of them together stay below 1 MB.
5. Run it for some minutes, see that it reaches the lines that it is for, and add the cases that reach most of them:
   `BOLIDE_TARGET=name .../all -merge=1 corpus/name /tmp/name`.

A library that stands on bolide has targets of its own for its format, and can copy this folder for them. `Choices` and
`limits` know nothing about what they are used for.
