# Working on bolide

bolide is the shared core under torchfits and its siblings: it plans which bytes to read and which cells to decode, and
hands them to the fastest kernel that is proven correct. People and agents work on it in the same way. This page is for
both.

- **What must hold** is in [docs/contract.md](docs/contract.md). Read it before you write an engine.
- **How the parts fit** is in [docs/interfaces.md](docs/interfaces.md).

## Rules

1. **Correct first, then simple, then fast.** An answer that differs in one bit is wrong. Between two correct solutions
   within 5% of each other, the shorter one wins.
2. **Only the gate says that an engine is good.** Do not quote a speed that the gate did not measure.
3. **Never touch the gate, the probes or the ledger in the same change as an engine.** After a change to the gate or
   the probes, run `bolide ledger replay`, which judges every engine again and lists the verdicts that differ.
4. **Say why in comments, not what.** Name things so that the code reads like the contract. No dead code, no options
   that nothing uses, no log of past attempts.
5. **Files from archives are untrusted input.** Check every offset and length before use. In Rust, `unsafe` lives only
   where memory from outside comes in, and each block says why it is sound.
6. **A failure is a result.** When an idea does not help, record it with its number, and remove the code.

## Tools

| Language | Format | Check |
| --- | --- | --- |
| Rust | `cargo fmt` | `cargo clippy --all-targets -- -D warnings`, `cargo test` |
| Python 3.11+ | `ruff format` | `ruff check`, `pytest` |
| C17 | `clang-format` | `-Wall -Wextra -Werror` |

Lines are at most 120 characters. The runtime needs NumPy and nothing else. The gate also needs fitsio and astropy.

Test images are looked up in `$BOLIDE_DATA`, by default `~/.cache/bolide/data`.

**Timing needs a quiet machine.** Wrap every timed run in `flock /tmp/bolide-timing.lock`, so that two of them never
overlap, and keep other work light meanwhile.
