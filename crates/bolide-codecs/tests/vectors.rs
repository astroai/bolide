//! Chunks that the original libraries have packed, as they are and damaged.

use bolide_codecs::zfp::Zfp;
use bolide_codecs::{Buffer, Decoder, Encoder, Result, Szip, Vbz, jpegls, lzf};

/// The numbers of `numbers` in `vectors.py`: a walk, then a level, then noise.
fn numbers(kind: &str, bits: u32, count: usize) -> Vec<u8> {
    let (mut state, mut here) = (1_i64, 1000_i64);
    let (is_big, size) = (kind.starts_with('>'), kind[2..].parse::<usize>().unwrap());
    let mut out = Vec::new();
    for i in 0..count {
        state = (state * 1_103_515_245 + 12_345) % (1 << 31);
        here += match i % 200 {
            0..60 => (state >> 16) % 7 - 3,
            170.. => (state >> 8) % 4001 - 2000,
            _ => 0,
        };
        let number = match &kind[1..] {
            "f4" => (here as f32 / 8.0).to_bits().into(),
            "f8" => (here as f64 / 8.0).to_bits(),
            _ => here as u64 & (u64::MAX >> (64 - bits)),
        };
        if is_big {
            out.extend(&number.to_be_bytes()[8 - size..]);
        } else {
            out.extend(&number.to_le_bytes()[..size]);
        }
    }
    out
}

/// A line of `vectors.txt`.
struct Vector {
    about: String,
    codec: &'static str,
    how: Vec<usize>,
    packed: Vec<u8>,
    expected: Vec<u8>,
}

fn bytes_of(hex: &str) -> Vec<u8> {
    let pairs = hex.as_bytes().chunks(2);
    pairs
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn vectors() -> Vec<Vector> {
    let lines = include_str!("vectors.txt")
        .lines()
        .filter(|line| !line.starts_with('#'));
    let vectors = lines.map(|line| {
        let parts: Vec<&str> = line.split('|').collect();
        let [codec, how, kind, bits, count, packed, expected] = parts[..] else {
            panic!("{line}")
        };
        Vector {
            about: parts[..5].join("|"),
            codec,
            how: how.split(' ').filter_map(|number| number.parse().ok()).collect(),
            packed: bytes_of(packed),
            expected: match expected {
                "" => numbers(kind, bits.parse().unwrap(), count.parse().unwrap()),
                _ => bytes_of(expected),
            },
        }
    });
    vectors.collect()
}

impl Vector {
    fn unpack(&self, packed: &[u8], decoder: &mut Decoder, out: &mut [u8]) -> Result<usize> {
        match self.codec {
            "szip" => {
                let [options, block, bits, line] = self.how[..] else {
                    panic!("{}", self.about)
                };
                let szip = Szip {
                    bits,
                    block,
                    line,
                    has_differences: options & 32 != 0,
                    is_big: options & 16 != 0,
                };
                szip.unpack(packed, out)
            }
            "blosc" => decoder.blosc(packed, out),
            "blosc_file" => decoder.blosc_file(packed, out, 1),
            "zfp" => {
                let (head, packed) = packed.split_at(packed.len().min(24));
                Zfp::parse(head)?.unpack(packed, out)
            }
            "jpegls" => jpegls(packed, out),
            "lzf" => lzf(packed, out),
            other => panic!("nobody knows {other}"),
        }
    }
}

#[test]
fn what_the_original_libraries_pack_is_unpacked() {
    let mut decoder = Decoder::default();
    for vector in vectors() {
        let mut out = vec![0xa5; vector.expected.len()];
        let done = vector.unpack(&vector.packed, &mut decoder, &mut out);
        assert_eq!(done, Ok(out.len()), "{}", vector.about);
        assert!(out == vector.expected, "{}", vector.about);
    }
}

#[test]
fn damage_is_an_error_or_other_numbers() {
    let mut decoder = Decoder::default();
    for vector in vectors() {
        let Vector { about, packed, .. } = &vector;
        let mut out = vec![0; vector.expected.len()];
        let mut check = |packed: &[u8]| {
            let done = vector.unpack(packed, &mut decoder, &mut out);
            assert!(done.is_err() || done.is_ok_and(|len| len <= out.len()), "{about}");
        };
        (0..packed.len()).for_each(|len| check(&packed[..len]));
        for at in 0..packed.len() {
            for change in [0x01, 0x80, 0xff] {
                let mut packed = packed.clone();
                packed[at] ^= change;
                check(&packed);
            }
        }
        // The other codecs say how many numbers they have.
        if vector.codec != "szip" {
            let done = vector.unpack(packed, &mut decoder, &mut out[1..]);
            assert!(done.is_err(), "{about} has more bytes than there is room for");
        }
    }
}

#[test]
fn impossible_wishes_are_errors() {
    let (mut encoder, mut decoder, mut room) = (Encoder::default(), Decoder::default(), Buffer::default());
    assert!(encoder.zlib(13, b"abc", &mut room).is_err());
    assert!(encoder.zstd(23, b"abc", &mut room).is_err());
    assert!(encoder.bzip2(0, b"abc", &mut room).is_err());
    let vbz = Vbz {
        version: 2,
        size: 2,
        is_delta: true,
        is_zstd: false,
    };
    assert!(decoder.vbz(vbz, &[0; 20], &mut [0; 20]).is_err());
    for (bits, block, line) in [
        (0, 8, 8),
        (33, 8, 8),
        (8, 0, 8),
        (8, 7, 8),
        (8, 258, 8),
        (8, 8, 0),
        (8, 2, 8194),
    ] {
        let szip = Szip {
            bits,
            block,
            line,
            has_differences: false,
            is_big: false,
        };
        assert!(szip.unpack(&[0; 100], &mut [0; 100]).is_err(), "{szip:?}");
    }
    // What is behind the last whole number must not stay as it was.
    let szip = Szip {
        bits: 12,
        block: 8,
        line: 8,
        has_differences: false,
        is_big: false,
    };
    assert_eq!(szip.unpack(&[0xff; 100], &mut [0; 32]), Ok(32));
    assert!(szip.unpack(&[0xff; 100], &mut [0; 33]).is_err());
}
