//! What comes out is what went in, for another library.

use std::io::Read;

use bolide_pack::{Bzip2, Deflate};
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};

/// Unpack it with somebody else's code, and return how long it was.
fn check(packer: &mut Deflate, bytes: &[u8], what: &str) -> usize {
    let mut packed = vec![0xaa; Deflate::most(bytes.len())];
    let size = packer.pack(bytes, &mut packed);
    // One byte more, so that too much shows as well.
    let mut out = vec![0; bytes.len() + 1];
    let mut inflate = Decompress::new(false);
    let status = inflate.decompress(&packed[..size], &mut out, FlushDecompress::Finish);
    assert_eq!(status.ok(), Some(Status::StreamEnd), "{what}: {} bytes", bytes.len());
    assert_eq!(
        (inflate.total_in(), inflate.total_out()),
        (size as u64, bytes.len() as u64),
        "{what}"
    );
    assert!(out[..bytes.len()] == *bytes, "{what}: {} bytes", bytes.len());
    size
}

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
    let sky: Vec<i16> = (0..n).map(|_| 1000 + random.noise(30) as i16).collect();
    let high: Vec<u8> = sky.iter().map(|x| x.to_be_bytes()[0]).collect();
    let low: Vec<u8> = sky.iter().map(|x| x.to_be_bytes()[1]).collect();
    let text = |i: usize| format!("star {:05} at {}\n", i * 7919 % 10_007, i % 24);
    vec![
        ("zeros", vec![0; n]),
        ("the same", vec![7; n]),
        ("noise", (0..n).map(|_| random.next() as u8).collect()),
        (
            "rare",
            (0..n).map(|_| u8::from(random.next().is_multiple_of(100))).collect(),
        ),
        ("sky", sky.iter().flat_map(|x| x.to_be_bytes()).collect()),
        ("shuffled sky", [high, low].concat()),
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
fn everything_comes_back() {
    let mut packer = Deflate::default();
    for n in (0..40).chain([
        100, 257, 258, 259, 1000, 2047, 2048, 2049, 3071, 3072, 4096, 10_000, 70_000, 300_000,
    ]) {
        for (what, bytes) in kinds(n) {
            check(&mut packer, &bytes, what);
        }
    }
}

#[test]
fn everything_comes_back_from_bzip2() {
    let mut packer = Bzip2::default();
    let (mut all, mut all_others) = (0, 0);
    for n in (0..12).chain([49, 50, 51, 255, 256, 260, 1000, 2048, 4096, 70_000]) {
        for (what, bytes) in kinds(n) {
            let mut packed = vec![1, 2, 3];
            packer.pack(&bytes, &mut packed);
            let mut out = Vec::new();
            bzip2::read::BzDecoder::new(&packed[3..]).read_to_end(&mut out).unwrap();
            assert!(out == bytes, "{what}: {} bytes", bytes.len());
            let (size, mut other) = (packed.len() - 3, Vec::new());
            bzip2::read::BzEncoder::new(&bytes[..], bzip2::Compression::best())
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

#[test]
fn it_is_about_as_short_as_that_of_a_fast_level() {
    let (mut packer, mut all, mut all_others) = (Deflate::default(), 0, 0);
    for (what, bytes) in kinds(30_000) {
        let mut out = vec![0; bytes.len() * 2 + 100];
        let mut other = Compress::new(Compression::new(2), false);
        other.compress(&bytes, &mut out, FlushCompress::Finish).unwrap();
        let (size, other) = (check(&mut packer, &bytes, what), other.total_out() as usize);
        assert!(
            size < other + other / 8 + 64,
            "{what}: {size} and {other} of {} bytes",
            bytes.len()
        );
        (all, all_others) = (all + size, all_others + other);
    }
    assert!(all < all_others, "{all} and {all_others} bytes");
}
