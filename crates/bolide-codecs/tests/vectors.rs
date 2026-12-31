//! Chunks that the original libraries have packed, as they are and damaged.

use bolide_codecs::zfp::Zfp;
use bolide_codecs::{Buffer, Decoder, Encoder, Result, Szip, Vbz, jpegls, lz4_frames, lzf};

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
            "lz4_frames" => lz4_frames(packed, out),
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

/// With all checksums, no change goes unnoticed.
#[test]
fn a_frame_of_lz4_with_checksums_notices_everything() {
    let mut decoder = Decoder::default();
    let all: Vec<_> = vectors()
        .into_iter()
        .filter(|vector| vector.codec == "lz4_frames" && vector.how[1] == 1)
        .collect();
    assert_eq!(all.len(), 2);
    for Vector { packed, expected, .. } in &all {
        for bit in 0..8 * packed.len() {
            let (mut packed, mut out) = (packed.clone(), vec![0; expected.len()]);
            packed[bit / 8] ^= 1 << (bit % 8);
            let vector = &all[0];
            assert!(vector.unpack(&packed, &mut decoder, &mut out).is_err(), "bit {bit}");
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
    let szip = |bits, block, line| Szip {
        bits,
        block,
        line,
        has_differences: false,
        is_big: false,
    };
    for (bits, block, line) in [
        (0, 8, 8),
        (33, 8, 8),
        (63, 8, 8),
        (65, 8, 8),
        (8, 0, 8),
        (8, 7, 8),
        (8, 258, 8),
        (8, 8, 0),
        (8, 2, 8193),
        (8, 256, 4096 * 256 + 1),
    ] {
        let szip = szip(bits, block, line);
        let error = szip.unpack(&[0xff; 4000], &mut [0; 320]).unwrap_err();
        assert!(error.to_string().contains("impossible parameters"), "{szip:?}: {error}");
    }
    // The last ones that are possible. All bits are set, so all numbers are there as they are.
    for (bits, block, line) in [
        (1, 8, 8),
        (32, 8, 8),
        (64, 8, 8),
        (8, 256, 256),
        (8, 2, 8192),
        (8, 256, 4096 * 256),
    ] {
        let szip = szip(bits, block, line);
        assert_eq!(szip.unpack(&[0xff; 4000], &mut [0; 320]), Ok(320), "{szip:?}");
    }
    // What is behind the last whole number must not stay as it was.
    let szip = szip(12, 8, 8);
    assert_eq!(szip.unpack(&[0xff; 100], &mut [0; 32]), Ok(32));
    assert!(szip.unpack(&[0xff; 100], &mut [0; 33]).is_err());
}

/// A chunk of Blosc 2 without blocks, which only says what all of its numbers are.
fn special_chunk(kind: u8, size: u8, all: u32) -> Vec<u8> {
    let mut chunk = vec![0; 32];
    chunk[..4].copy_from_slice(&[5, 1, 5, size]);
    chunk[4..8].copy_from_slice(&all.to_le_bytes());
    chunk[8..12].copy_from_slice(&all.to_le_bytes());
    chunk[12..16].copy_from_slice(&32u32.to_le_bytes());
    chunk[31] = kind << 4;
    chunk
}

#[test]
fn a_chunk_of_nan_leaves_no_byte_as_it_was() {
    let mut decoder = Decoder::default();
    for (size, all) in [(4, 10), (4, 17), (8, 10), (8, 17)] {
        let (mut one, mut other) = (vec![0; 64], vec![0xff; 64]);
        let chunk = special_chunk(2, size, all);
        let done = [decoder.blosc(&chunk, &mut one), decoder.blosc(&chunk, &mut other)];
        if let [Ok(len), Ok(_)] = done {
            assert_eq!(one[..len], other[..len], "{all} bytes in numbers of {size}");
        }
        assert_eq!(done[0].is_ok(), all % u32::from(size) == 0);
    }
}

#[test]
fn a_file_of_blosc2_can_have_nothing_but_nan() {
    // blosc2.nans((40,), dtype="f4").to_cframe()
    let packed = bytes_of(
        "9ea862326672616d6500d200000092cf00000000000000dda412001502d300000000000000a0d30000000000000000d20000\
         0004d2000000a0d2000000a0d10000d10001c2d8060000000000010500000000000000000093cd0011de0001a462326e64d2\
         0000006bdc0001c60000002297000191d3000000000000002891d20000002891d20000002800db000000033c663405010708\
         080000000800000028000000000000000001000000000000000000000000000000000082940193cd0006de0000dc0000ce00\
         000023d80000000000000000000000000000000000",
    );
    let mut out = vec![0; 160];
    assert_eq!(Decoder::default().blosc_file(&packed, &mut out, 1), Ok(160));
    assert!(
        out.as_chunks::<4>()
            .0
            .iter()
            .all(|four| f32::from_le_bytes(*four).is_nan())
    );
}

#[test]
fn a_file_of_blosc2_with_two_chunks_is_not_damaged() {
    // blosc2.SChunk(chunksize=80, data=np.arange(40, dtype="i4").tobytes(), contiguous=True).to_cframe()
    let packed = bytes_of(
        "9ea862326672616d6500d200000061cf000000000000015fa412001502d300000000000000a0d300000000000000abd20000\
         0001d200000000d200000050d10004d10004c2d8060000000000010500000000000000000093cd0007de0000dc0000050185\
         0150000000500000005300000000000000000105000000000000000000240000002b00000028b52ffd205015010002850708\
         10483d07008c450a2f4e7cb8f0e0c0dfdddbd9d7d5d3d1cfcdcbc9c707000501850150000000500000005800000000000000\
         000105000000000000000000240000003000000028b52ffd20503d010002c5080c10cf730f76118928010070293f6ebc38f1\
         e1c283037f776f675f574f473f372f2701000501070810000000100000003000000000000000000100000000000000000000\
         00000000000000005300000000000000940193cd0006de0000dc0000ce00000023d800000000000000000000000000000000\
         00",
    );
    let done = Decoder::default().blosc_file(&packed, &mut [0; 160], 1);
    assert!(matches!(done, Err(bolide_codecs::Error::Unsupported(_))), "{done:?}");
}

#[test]
fn a_chunk_of_blosc_is_no_larger_than_others_can_read() {
    let how = bolide_codecs::Blosc {
        codec: bolide_codecs::BloscCodec::Lz4,
        level: 1,
        sort: bolide_codecs::Sort::Nothing,
        size: 1,
    };
    // BLOSC_MAX_BUFFERSIZE is i32::MAX - 16.
    let bytes = vec![0; i32::MAX as usize - 15];
    assert!(Encoder::default().blosc(&how, &bytes, &mut Buffer::default()).is_err());
}

/// They get a bit longer then, and there has to be room for that.
#[test]
fn bzip2_packs_bytes_that_look_like_chance() {
    let mut state = 1u64;
    let mut next = || {
        state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29) ^ 0x55;
        (state >> 16) as u8
    };
    let bytes: Vec<u8> = (0..1_000_000).map(|_| next()).collect();
    let (mut room, mut out) = (Buffer::default(), vec![0; bytes.len()]);
    let len = Encoder::default().bzip2(9, &bytes, &mut room).unwrap();
    assert!(len > bytes.len());
    let done = Decoder::default().bzip2(&room.bytes()[..len], &mut out);
    assert_eq!(done, Ok(bytes.len()));
    assert!(out == bytes);
}

#[test]
fn gzip_does_not_lose_the_second_member() {
    // printf abc | gzip -n; printf defg | gzip -n
    let packed =
        bytes_of("1f8b08000000000002ff4b4c4a0600c2412435030000001f8b08000000000002ff4b494d4b0700598e6d3b04000000");
    let mut out = [0; 20];
    let done = Decoder::default().gzip(&packed, &mut out);
    assert_eq!((done, &out[..7]), (Ok(7), &b"abcdefg"[..]));
    // A tape or a disk leaves zeros at the end, and anything else is no file of gzip.
    let more = |bytes: &[u8]| [&packed[..], bytes].concat();
    assert_eq!(Decoder::default().gzip(&more(&[0; 9]), &mut out), Ok(7));
    assert!(Decoder::default().gzip(&more(b"\0\0more"), &mut out).is_err());
    let error = Decoder::default().gzip(&packed, &mut [0; 6]).unwrap_err();
    assert!(error.to_string().contains("longer than it should be"), "{error}");
}

#[test]
fn a_file_of_blosc2_with_one_number() {
    // blosc2.asarray(np.array(7.0)).to_cframe()
    let packed = bytes_of(
        "9ea862326672616d6500d20000007fcf00000000000000f2a412001502d30000000000000008d30000000000000028d20000\
         0008d200000008d200000008d10000d10001c2d8060000000000010500000000000000000093cd0011de0001a462326e64d2\
         0000006bdc0001c60000000f97000090909000db000000033c66380501070808000000080000002800000000000000000105\
         0000000000000000000000000000001c40050107080800000008000000280000000000000000010000000000000000000000\
         00000000000000940193cd0006de0000dc0000ce00000023d80000000000000000000000000000000000",
    );
    let mut out = [0; 8];
    assert_eq!(Decoder::default().blosc_file(&packed, &mut out, 1), Ok(8));
    assert_eq!(f64::from_le_bytes(out), 7.0);
}

#[test]
fn a_file_of_blosc2_that_ends_within_its_chunk() {
    // blosc2.asarray(np.arange(35, dtype="i4").reshape(5, 7), chunks=(8, 8), blocks=(4, 4)).to_cframe()
    let packed = bytes_of(
        "9ea862326672616d6500d2000000a5cf0000000000000196a412001502d30000000000000100d300000000000000a6d20000\
         0004d200000040d200000100d10000d10001c2d8060000000000010500000000000000000093cd0011de0001a462326e64d2\
         0000006bdc0001c60000003597000292d30000000000000005d3000000000000000792d200000008d20000000892d2000000\
         04d20000000400db000000033c6934050195040001000040000000a600000000000000000105000000000000000000300000\
         0054000000770000008f0000002000000028b52ffd2040bd000088000102030708090a0e0f10111516171800010089c0121f\
         00000028b52ffd2040b5000080040506000b0c0d0012131400191a1b0001008ac0121400000028b52ffd20405d0000281c1d\
         1e1f0001009080161300000028b52ffd20405500002020212200010091001105010708080000000800000028000000000000\
         000001000000000000000000000000000000000000940193cd0006de0000dc0000ce00000023d80000000000000000000000\
         000000000000",
    );
    for len in [140, 256] {
        let done = Decoder::default().blosc_file(&packed, &mut vec![0; len], 1);
        assert!(matches!(done, Err(bolide_codecs::Error::Unsupported(_))), "{done:?}");
    }
}
