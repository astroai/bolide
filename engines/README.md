# The engines, and what the gate says about them

These are verdicts of 25 December 2026, for the machine of the examples in [limits.md](../docs/limits.md), a Xeon with
AVX-512. Gains are medians with their 95% range, against the best engine before. The whole ledger is in the branch
`ledger`, and its last line has the hash `63a89fb102387468adc61c8e5749721956b6be11a9306c6df42fab52da125fc3`.

## `rice_cells`: cells of RICE_1 to integers

| Engine | Language | Verdict |
| --- | --- | --- |
| `reference` | C | accepted. It follows the standard bit by bit, and is there to be read |
| `scalar-c` | C | accepted, 6.31 times as fast as `reference` (6.28 to 6.36) |
| `scalar-rust` | Rust | accepted, not promoted: 1.03 times as fast as `scalar-c`, in safe Rust |
| `lockstep-avx2` | C | accepted, 1.96 times as fast as `scalar-c` (1.94 to 1.97) |
| `lockstep-avx512` | C | accepted, 1.20 times as fast as `lockstep-avx2` (1.19 to 1.22) |
| `neon` | C | none yet. It needs a 64-bit ARM processor, and gives the right pixels in an emulator |

## `hcompress_boxes`: rectangles of HCOMPRESS_1 tiles to integers

| Engine | Language | Verdict |
| --- | --- | --- |
| `reference` | C | accepted. It does what CFITSIO does, and is there to be read |
| `planes/portable.toml` | C | accepted, 15.6 times as fast as `reference` (15.6 to 15.9) |
| `planes/avx2.toml` | C | accepted, 1.55 times as fast as the portable version (1.53 to 1.57) |
| `planes/engine.toml` | C | accepted, 1.12 times as fast as the version for AVX2 (1.10 to 1.13) |

## `to_float32`: integers to physical values

| Engine | Language | Verdict |
| --- | --- | --- |
| `reference` | C | accepted. It is the formula of the contract |
| `avx2` | C | accepted, 3.00 times as fast as `reference` (2.79 to 3.27) |
| `avx512` | C | accepted, 1.37 times as fast as `avx2` (1.25 to 1.45) |
| `zig` | Zig | accepted, not promoted: 1.07 times as fast as `avx512` (1.04 to 1.09), and 1.05 is what it takes |
| `neon` | C | none yet, as above |

## `image_cutouts`: whole readers

They are timed for whole visits to a file, `open` included, for 10 and for 1,000 cutouts.

| Engine | Verdict |
| --- | --- |
| `cfitsio` | accepted once and rejected once. Its pixels are the answers, but some damaged files crash it. Then its place is lost |
| `torchfits` 1.4.1 | rejected: minus zero becomes 0 where floats are stored without loss |
| `astropy` 8.0.3 | rejected: it scales 16-bit integers in float32, so last digits differ |
| `rustfits` 0.2.0 | rejected: it refuses rare streams that are not damaged |
| `bolide` | accepted, 17.3 times as fast as `cfitsio` (16.6 to 18.0). The next version was 1.07 times as fast as that one |
| `torchfits-2`, torchfits 2.0 | accepted, 0.85 times as fast as `bolide`, which has a saved index |

Races outside of the ledger, such as `bolide gate engines/image_cutouts/bolide --against engines/image_cutouts/cfitsio`,
compare the newest versions:

| Engine | Against `cfitsio` | Against `torchfits` 1.4.1 |
| --- | --- | --- |
| `bolide` | 19.1 times as fast (18.5 to 20.1) | 5.8 times as fast (5.5 to 6.2) |
| `torchfits-2` | 15.3 times as fast (14.6 to 16.0) | not measured |

The verdict on torchfits 2.0 is from a ledger of its own, too. `torchfits` and `torchfits-2` need different environments,
because each has its own version of torchfits.

## Bugs that were planted

Six of these mistakes happened while the first prototype was written. The gate has to catch them all.

| Engine | Verdict |
| --- | --- |
| `assumes-two-byte-pixels` | rejected: wrong pixels |
| `writes-past-the-end` | rejected: it touched a closed page behind `out` |
| `fused-arithmetic` | rejected: -3.5e-12 instead of 0 |
| `blank-as-number` | rejected: a number instead of NaN |
| `forgets-the-neighbours` | rejected: wrong pixels at the edges of smoothed boxes |
| `decodes-at-open` | rejected: it takes more memory than the file and 64 MB |
| `remembers-positions` | accepted, not promoted. Its pixels are right, and it wins nothing, because no place is asked for twice |
