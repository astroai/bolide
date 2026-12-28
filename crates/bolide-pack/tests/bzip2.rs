//! What comes out is what went in, for another library.
#![cfg(unix)]

mod common;

use std::io::{ErrorKind, Read};

use bolide_pack::bzip2::{self, Packer, Unpacker};
use common::in_c::Bzip2;
use common::pages::Guarded;

/// Numbers that look random.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// The sum of many small ones has the shape of noise.
    fn noise(&mut self, width: u64) -> i64 {
        (0..8).map(|_| (self.next() >> 20) % width).sum::<u64>() as i64 - 4 * width as i64
    }
}

/// Data of many kinds, `n` numbers each.
fn kinds(n: usize) -> Vec<(&'static str, Vec<u8>)> {
    let mut random = Random(0x1234_5678_9abc_def1);
    let counts: Vec<i16> = (0..n).map(|_| 1000 + random.noise(30) as i16).collect();
    let high: Vec<u8> = counts.iter().map(|x| x.to_be_bytes()[0]).collect();
    let low: Vec<u8> = counts.iter().map(|x| x.to_be_bytes()[1]).collect();
    let text = |i: usize| format!("site {:05} at {}\n", i * 7919 % 10_007, i % 24);
    vec![
        ("zeros", vec![0; n]),
        ("the same", vec![7; n]),
        ("noise", (0..n).map(|_| random.next() as u8).collect()),
        (
            "rare",
            (0..n).map(|_| u8::from(random.next().is_multiple_of(100))).collect(),
        ),
        ("counts", counts.iter().flat_map(|x| x.to_be_bytes()).collect()),
        ("shuffled counts", [high, low].concat()),
        ("counter", (0..n as i64).flat_map(i64::to_be_bytes).collect()),
        ("floats", (0..n).flat_map(|i| (i as f64).sqrt().to_be_bytes()).collect()),
        ("text", (0..n / 10).flat_map(|i| text(i).into_bytes()).collect()),
        ("far", (0..n).map(|i| ((i % 40_000 * 40_503) >> 7) as u8).collect()),
        ("short period", (0..n).map(|i| [1, 2, 3, 4, 5][i % 5]).collect()),
        ("squares", (0..n).map(|i| ((i * i) >> 9) as u8).collect()),
        ("skewed", (0..n).map(|_| random.next().trailing_zeros() as u8).collect()),
    ]
}

#[test]
fn everything_comes_back_from_bzip2() {
    let (mut packer, mut unpacker) = (Packer::default(), Unpacker::default());
    let (mut all, mut all_others) = (0, 0);
    for n in (0..12).chain([49, 50, 51, 255, 256, 260, 1000, 2048, 4096, 70_000]) {
        for (what, bytes) in kinds(n) {
            let mut packed = vec![1, 2, 3];
            packer.pack(&bytes, &mut packed);
            let mut out = Vec::new();
            ::bzip2::read::BzDecoder::new(&packed[3..])
                .read_to_end(&mut out)
                .unwrap();
            assert!(out == bytes, "{what}: {} bytes", bytes.len());
            unpacker.unpack(&packed[3..], bytes.len(), &mut out).unwrap();
            assert!(out == bytes, "{what}: {} bytes with our own", bytes.len());
            let (size, mut other) = (packed.len() - 3, Vec::new());
            ::bzip2::read::BzEncoder::new(&bytes[..], ::bzip2::Compression::best())
                .read_to_end(&mut other)
                .unwrap();
            assert!(
                size <= other.len() + other.len() / 50 + 10,
                "{what}: {size} and {} of {n}",
                other.len()
            );
            (all, all_others) = (all + size, all_others + other.len());
        }
    }
    assert!(all < all_others + all_others / 200, "{all} and {all_others} bytes");
}

/// Bytes with few or many different ones, in runs of all lengths, and some that come again.
fn some_bytes(random: &mut common::Random, most: usize) -> Vec<u8> {
    let (count, mut bytes) = (random.below(most + 1), Vec::new());
    let (values, longest) = (random.pick(&[1, 2, 3, 20, 256]), random.pick(&[1, 1, 6, 300, 5000]));
    while bytes.len() < count {
        if random.below(20) == 0 && !bytes.is_empty() {
            let from = random.below(bytes.len());
            bytes.extend_from_within(from..bytes.len().min(from + 300));
        }
        let run = 1 + random.below(longest);
        bytes.resize(bytes.len() + run, random.below(values) as u8);
    }
    bytes.truncate(count);
    bytes
}

/// Unpack streams by themselves and all streams of a file together, and compare with the library in C. Returns whether
/// the first stream is right, and how many bytes the streams have that are unpacked together.
fn compare(library: &Bzip2, stream: &[u8], most: usize, about: &str) -> (bool, usize) {
    let mut packed = Guarded::new(stream.len());
    let packed = packed.with(stream, true);
    let mut out = vec![1; 3];
    let ours = Unpacker::default().unpack(packed, most, &mut out);
    let theirs = library.unpack(stream, most);
    assert!(ours.map(|()| &out) == theirs.as_ref(), "{about}");
    let run = |count: usize, work: &(dyn Fn(usize) + Sync)| (0..count).rev().for_each(work);
    let mut together = 0;
    for at_once in [1, 3, 8] {
        let mut all = b"before".to_vec();
        let read = bzip2::unpack_together(packed, at_once, &run, &mut all);
        let (mut expected, mut rest) = (b"before".to_vec(), &stream[..read]);
        while !rest.is_empty() {
            let mut one = ::bzip2::bufread::BzDecoder::new(rest);
            one.read_to_end(&mut expected).unwrap();
            rest = one.into_inner();
        }
        assert!(all == expected, "{about}, {at_once} at once");
        together = read;
    }
    (theirs.is_some(), together)
}

#[test]
fn everything_is_what_the_library_in_c_makes_of_it() {
    let Some(library) = Bzip2::new() else { return };
    let (mut random, mut packer) = (common::Random(1), Packer::default());
    for case in 0..common::cases(12) {
        let most = random.pick(&[5, 300, 5000, 100_010, 1_000_000]);
        let bytes = some_bytes(&mut random, most);
        let mut ours = Vec::new();
        packer.pack(&bytes, &mut ours);
        let theirs = library.pack(&bytes, 1 + random.below(9));
        let several = [&theirs[..], &ours, &library.pack(b"", 9), &theirs, b"something else"].concat();
        for (what, stream, behind) in [("ours", &ours, 0), ("theirs", &theirs, 0), ("several", &several, 14)] {
            let about = format!("case {case}, {what}");
            assert_eq!(
                compare(&library, stream, bytes.len(), &about),
                (true, stream.len() - behind),
                "{about}"
            );
            assert!(
                bytes.is_empty() || !compare(&library, stream, bytes.len() - 1, &about).0,
                "{about}"
            );
        }
    }
}

#[test]
fn every_bit_and_every_cut_counts() {
    let Some(library) = Bzip2::new() else { return };
    let mut random = common::Random(2);
    for case in 0..common::cases(4) {
        let (one, other) = (some_bytes(&mut random, 300), some_bytes(&mut random, 100));
        let mut stream = [library.pack(&one, 1), library.pack(&other, 1)].concat();
        for bit in 0..8 * stream.len() {
            stream[bit / 8] ^= 1 << (bit % 8);
            compare(&library, &stream, 3000, &format!("case {case}, bit {bit}"));
            stream[bit / 8] ^= 1 << (bit % 8);
        }
        for size in 0..stream.len() {
            compare(&library, &stream[..size], 3000, &format!("case {case}, cut at {size}"));
        }
    }
}

#[test]
fn nothing_wrong_is_right_for_somebody_without_a_limit() {
    let (mut packed, mut out) = (Vec::new(), Vec::new());
    Packer::default().pack(&[7; 1000], &mut packed);
    let mut damaged = packed.clone();
    damaged[packed.len() / 2] ^= 1;
    // This says that it comes from an encoder before 1997, and only the library knows what that means. It has too few
    // bytes for a difference.
    let mut mixed = packed.clone();
    mixed[14] |= 1 << 7;
    for most in [1000, usize::MAX - 1, usize::MAX] {
        let mut unpack = |stream: &[u8]| Unpacker::default().unpack(stream, most, &mut out).map(|()| out.len());
        assert_eq!(unpack(&packed), Some(1000), "{most}");
        assert_eq!(unpack(&mixed), Some(1000), "{most}");
        assert_eq!(unpack(&damaged), None, "{most}");
        assert_eq!(unpack(b"nonsense"), None, "{most}");
    }
}

/// Encoders before 1997 changed the lowest bit of some bytes at fixed places, to sort them faster.
#[test]
fn streams_from_before_1997_are_for_the_library() {
    let stream =
        b"BZh91AY&SYd\xb3n\xb2\x80\x01\x8f\x81\x000\x00 \x000\x80)\x18\x11`E\xc5\xdc\x91N\x14$\x19,\xdb\xac\x80";
    let mut expected = b"ab".repeat(800);
    for place in [617, 1337, 1464] {
        expected[place] ^= 1;
    }
    let mut out = Vec::new();
    Unpacker::default().unpack(stream, 1600, &mut out).unwrap();
    assert_eq!(out, expected);
    let run = |count: usize, work: &(dyn Fn(usize) + Sync)| (0..count).for_each(work);
    assert_eq!(bzip2::unpack_together(stream, 4, &run, &mut out), 0);
    assert_eq!(out, expected);
}

#[test]
fn a_stream_that_was_left_says_what_is_wrong_with_it() {
    let (mut stream, mut random) = (Vec::new(), common::Random(3));
    let bytes = some_bytes(&mut random, 5000);
    Packer::default().pack(&bytes, &mut stream);
    let unpack = |stream: &[u8]| {
        let mut out = b"before".to_vec();
        let read = bzip2::unpack_more(stream, &mut out).map_err(|error| error.kind());
        (read, out.split_off(6))
    };
    assert_eq!(
        unpack(&[&stream, &b"something else"[..]].concat()),
        (Ok(stream.len()), bytes.clone())
    );
    for size in 1..stream.len() {
        let (read, out) = unpack(&stream[..size]);
        assert!(
            read == Err(ErrorKind::UnexpectedEof) && bytes.starts_with(&out),
            "cut at {size}"
        );
    }
    // A bit of the checksum. Any other one can also look as if the end was missing.
    stream[12] ^= 1;
    assert_eq!(unpack(&stream).0, Err(ErrorKind::InvalidInput));
}
