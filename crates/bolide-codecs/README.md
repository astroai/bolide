# bolide-codecs

Packs and unpacks the chunks in which formats keep arrays. A chunk is in memory as a whole, and the caller knows how
many bytes come out of it. The crate knows nothing about any format: it gets bytes and parameters, and gives bytes.

| Codec | Unpacks | Packs |
| --- | --- | --- |
| zlib, zstd, bzip2, LZ4, LZF | yes | yes |
| gzip, also with several members | yes | yes |
| frames of LZ4, as its program writes them, with all checksums. Not: dictionaries, frames of the first versions | yes | yes |
| Blosc 1 with BloscLZ, LZ4, Snappy, zlib and zstd | yes, and single blocks of a chunk | yes |
| Blosc 2, also as a file with one chunk. Not: dictionaries, blocks of several sizes, bytedelta and later filters | yes | |
| szip (CCSDS 121.0) | yes | |
| zfp, with a loss and without | yes | |
| JPEG-LS (ITU T.87). Not: restart markers, two components that are mixed | yes | |
| VBZ, for the signals of nanopores | yes | |
| bytes or bits of numbers, sorted (shuffle, bitshuffle) | yes | yes |

`crc32`, `crc32c`, `adler32` and `fletcher32` are checksums, and `bits` reads and writes numbers of any number of bits.

What it unpacks may come from anywhere. Damage gives an error or other numbers, and nobody gets more bytes than `out`
has room for. After an error, anything can be in `out`.

## There and back

`Encoder` and `Decoder` keep their memory for the next chunk, so each thread should have one of its own:

```rust
use bolide_codecs::{Buffer, Decoder, Encoder, shuffle, unshuffle};

let numbers: Vec<u8> = (0..10_000u32).flat_map(|number| (number * 3).to_le_bytes()).collect();

// First all lowest bytes, then all second ones, and so on: like this, far less is left of numbers.
let mut sorted = vec![0; numbers.len()];
shuffle(4, &numbers, &mut sorted);

let (mut encoder, mut packed) = (Encoder::default(), Buffer::default());
let len = encoder.zstd(3, &sorted, &mut packed)?;
assert!(len < numbers.len() / 20);

let (mut decoder, mut out) = (Decoder::default(), vec![0; numbers.len()]);
let count = decoder.zstd(&packed.bytes()[..len], &mut sorted)?;
unshuffle(4, &sorted[..count], &mut out)?;
assert_eq!(out, numbers);
# Ok::<(), bolide_codecs::Error>(())
```

Blosc does both, and splits a chunk into blocks that fit into the cache:

```rust
use bolide_codecs::{Blosc, BloscCodec, Buffer, Decoder, Encoder, Sort};

let numbers: Vec<u8> = (0..100_000u32).flat_map(|number| (number / 7).to_le_bytes()).collect();
let how = Blosc { codec: BloscCodec::Lz4, level: 5, sort: Sort::Bytes, size: 4 };
let mut packed = Buffer::default();
let len = Encoder::default().blosc(&how, &numbers, &mut packed)?;

let mut out = vec![0; numbers.len()];
assert_eq!(Decoder::default().blosc(&packed.bytes()[..len], &mut out)?, numbers.len());
assert_eq!(out, numbers);
# Ok::<(), bolide_codecs::Error>(())
```

## Which one

- **LZ4 behind sorted bytes**, or Blosc with LZ4, is for speed. Rows of equal numbers, such as weights and masks, are
  unpacked up to 20 times as fast as `lz4_flex` does it.
- **zstd behind sorted bytes** is for size.
- **`zlib_of_numbers`** is for files that every other program can read. It is several times as fast as level 4 of zlib,
  and about as small for sorted bytes.
- To unpack many streams of zlib or gzip, give them all to `bolide_pack::deflate::Unpacker::unpack_each`. `zlib` and
  `gzip` here are for one at a time.

## Where it comes from

All decoders for szip, zfp, JPEG-LS, Blosc and VBZ are new, in Rust. The one for zfp follows the library zfp 1.0, and
the one for JPEG-LS does what CharLS does where the standard leaves room; their licences are in [`licences`](licences).
zstd is the C library, through `zstd-safe`, and one stream of zlib or gzip goes through libdeflate.
`tests/vectors.txt` has small chunks that the original libraries have packed.
