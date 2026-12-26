//! What comes out is what went in, for another library.

use std::io::Read;

use bolide_pack::bzip2::{Packer, Unpacker};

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
fn everything_comes_back_from_bzip2() {
    let (mut packer, mut unpacker) = (Packer::default(), Unpacker::default());
    let (mut all, mut all_others) = (0, 0);
    for n in (0..12).chain([49, 50, 51, 255, 256, 260, 1000, 2048, 4096, 70_000]) {
        for (what, bytes) in kinds(n) {
            let mut packed = vec![1, 2, 3];
            packer.pack(&bytes, &mut packed);
            let mut out = Vec::new();
            bzip2::read::BzDecoder::new(&packed[3..]).read_to_end(&mut out).unwrap();
            assert!(out == bytes, "{what}: {} bytes", bytes.len());
            unpacker.unpack(&packed[3..], bytes.len(), &mut out).unwrap();
            assert!(out == bytes, "{what}: {} bytes with our own", bytes.len());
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
