//! About 1300 chunks of random kinds that other programs have packed, as they are and damaged. `cases.py` makes them.

use bolide_codecs::zfp::Zfp;
use bolide_codecs::{
    Blosc, BloscCodec, Buffer, Decoder, Encoder, Error, Result, Sort, Szip, Vbz, jpegls, lz4, lzf, shuffle,
    shuffle_bits, unshuffle, unshuffle_bits,
};

const NAMES: [&str; 14] = [
    "zlib",
    "gzip",
    "zstd",
    "bzip2",
    "lz4",
    "lzf",
    "blosc",
    "blosc_file",
    "szip",
    "zfp",
    "jpegls",
    "vbz",
    "shuffle",
    "bits",
];

struct Case {
    number: usize,
    codec: &'static str,
    how: [usize; 5],
    packed: Vec<u8>,
    out: Vec<u8>,
}

fn cases() -> Vec<Case> {
    let mut all = vec![0; 1 << 23];
    let len = Decoder::default().zstd(include_bytes!("cases.zst"), &mut all).unwrap();
    let mut rest = &all[..len];
    let mut take = |n: usize| {
        let (some, others) = rest.split_at(n.min(rest.len()));
        rest = others;
        some
    };
    let mut cases = Vec::new();
    while let [codec] = *take(1) {
        let mut number = || u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
        let how = std::array::from_fn(|_| number());
        let (packed, out) = (number(), number());
        cases.push(Case {
            number: cases.len(),
            codec: NAMES[usize::from(codec)],
            how,
            packed: take(packed).to_vec(),
            out: take(out).to_vec(),
        });
    }
    cases
}

impl std::fmt::Display for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "case {}: {} {:?}", self.number, self.codec, self.how)
    }
}

impl Case {
    fn unpack(&self, packed: &[u8], decoder: &mut Decoder, out: &mut [u8]) -> Result<usize> {
        let [a, b, c, d, e] = self.how;
        match self.codec {
            "zlib" => decoder.zlib(packed, out),
            "gzip" => decoder.gzip(packed, out),
            "zstd" => decoder.zstd(packed, out),
            "bzip2" => decoder.bzip2(packed, out),
            "lz4" => lz4(packed, out),
            "lzf" => lzf(packed, out),
            "blosc" => decoder.blosc(packed, out),
            "blosc_file" => decoder.blosc_file(packed, out, a),
            "szip" => {
                let szip = Szip {
                    bits: a,
                    block: b,
                    line: c,
                    has_differences: d != 0,
                    is_big: e != 0,
                };
                szip.unpack(packed, out)
            }
            "zfp" => {
                let (head, packed) = packed.split_at(packed.len().min(24));
                Zfp::parse(head)?.unpack(packed, out)
            }
            "jpegls" => jpegls(packed, out),
            "vbz" => {
                let vbz = Vbz {
                    version: a as u32,
                    size: b,
                    is_delta: c != 0,
                    is_zstd: d != 0,
                };
                decoder.vbz(vbz, packed, out)
            }
            "shuffle" => unshuffle(a, packed, out),
            _ => unshuffle_bits(a, packed, out),
        }
    }
}

#[test]
fn what_others_pack_is_unpacked() {
    let mut decoder = Decoder::default();
    let mut wrong = Vec::new();
    let cases = cases();
    for case in &cases {
        // What is behind the end stays as it was.
        let mut out = vec![0xa5; case.out.len() + 5];
        let done = case.unpack(&case.packed, &mut decoder, &mut out[..case.out.len()]);
        if done != Ok(case.out.len()) || out[..case.out.len()] != case.out || out[case.out.len()..] != [0xa5; 5] {
            wrong.push(format!("{case}: {done:?} for {} bytes", case.out.len()));
        }
    }
    assert!(wrong.is_empty(), "{} of {}: {wrong:#?}", wrong.len(), cases.len());
}

/// Whatever a damaged chunk gives, it is a number of bytes that have all been written.
#[test]
fn damage_leaves_no_byte_as_it_was() {
    let mut decoder = Decoder::default();
    let mut state = 1_u64;
    let mut random = |most: usize| {
        state = state
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        (state >> 33) as usize % most
    };
    let (mut errors, mut others) = (0, 0);
    for case in cases()
        .iter()
        .filter(|case| case.out.len() < 3000 && !case.packed.is_empty())
    {
        for _ in 0..20 {
            let mut packed = case.packed.clone();
            // The head says most about a chunk.
            let most = [packed.len(), packed.len().min(40)][random(2)];
            let at = random(most);
            match random(8) {
                0 => packed.truncate(at),
                1 => packed.insert(at, random(256) as u8),
                2 => packed[at] = 0xff,
                _ => packed[at] ^= 1 << random(8),
            }
            let [mut one, mut other] = [0, 0xff].map(|byte| vec![byte; case.out.len()]);
            let done = case.unpack(&packed, &mut decoder, &mut one);
            assert_eq!(done, case.unpack(&packed, &mut decoder, &mut other), "{case}");
            match &done {
                Ok(len) => assert!(one[..*len] == other[..*len], "{case}"),
                Err(error) => assert!(
                    matches!(error, Error::File(_) | Error::Unsupported(_)),
                    "{case}: {error:?}"
                ),
            }
            *(if done.is_ok() { &mut others } else { &mut errors }) += 1;
        }
    }
    assert!(
        errors > 1000 && others > 1000,
        "{errors} errors, and {others} with other bytes"
    );
}

#[test]
fn a_chunk_has_no_more_bytes_than_there_is_room_for() {
    let mut decoder = Decoder::default();
    // The others say how many bytes come out, or have no end of their own.
    let codecs = [
        "zlib",
        "gzip",
        "zstd",
        "bzip2",
        "lz4",
        "lzf",
        "blosc",
        "blosc_file",
        "zfp",
        "jpegls",
        "vbz",
    ];
    for case in cases()
        .iter()
        .filter(|case| codecs.contains(&case.codec) && !case.out.is_empty())
    {
        let mut out = vec![0; case.out.len() - 1];
        assert!(case.unpack(&case.packed, &mut decoder, &mut out).is_err(), "{case}");
    }
}

/// The bytes of all cases, sorted in all ways and packed by us with each codec.
#[test]
fn what_we_pack_is_unpacked() {
    let (mut encoder, mut decoder) = (Encoder::default(), Decoder::default());
    let (mut packed, mut out) = (Buffer::default(), Vec::new());
    for (i, case) in cases().iter().enumerate().filter(|(_, case)| !case.out.is_empty()) {
        let bytes = &case.out[..];
        let size = [1, 2, 3, 4, 8, 12, 16, 33][i % 8];
        out.clear();
        out.resize(bytes.len(), 0xa5);
        shuffle(size, bytes, &mut out);
        let sorted = out.clone();
        assert_eq!(unshuffle(size, &sorted, &mut out), Ok(bytes.len()), "{case}");
        assert!(out == bytes, "{case}, bytes sorted by {size}");
        if shuffle_bits(size, bytes, &mut out).is_ok() {
            let sorted = out.clone();
            assert_eq!(
                decoder.unshuffle_bits(size, &sorted, &mut out),
                Ok(bytes.len()),
                "{case}"
            );
            assert!(out == bytes, "{case}, bits sorted by {size}");
        }

        let mut check = |name: &str, len: Option<usize>, packed: &Buffer, decoder: &mut Decoder| {
            let Some(len) = len else { return };
            let packed = &packed.bytes()[..len];
            let done = match name {
                "zlib" => decoder.zlib(packed, &mut out),
                "zstd" => decoder.zstd(packed, &mut out),
                "bzip2" => decoder.bzip2(packed, &mut out),
                "lz4" => lz4(packed, &mut out),
                "lzf" => lzf(packed, &mut out),
                _ => decoder.blosc(packed, &mut out),
            };
            assert_eq!(done, Ok(bytes.len()), "{case}, packed with {name}");
            assert!(out == bytes, "{case}, packed with {name}");
        };
        let level = i % 10;
        let len = encoder.zlib(level as u8, bytes, &mut packed).unwrap();
        check("zlib", Some(len), &packed, &mut decoder);
        let len = encoder.zlib_of_numbers(bytes, &mut packed).unwrap();
        check("zlib", Some(len), &packed, &mut decoder);
        let len = encoder.zstd(level as i32, bytes, &mut packed).unwrap();
        check("zstd", Some(len), &packed, &mut decoder);
        let len = encoder.bzip2(1 + level as u32 % 9, bytes, &mut packed).unwrap();
        check("bzip2", Some(len), &packed, &mut decoder);
        let len = encoder.lz4(bytes, &mut packed).unwrap();
        check("lz4", len, &packed, &mut decoder);
        let len = encoder.lz4_block(bytes, &mut packed).unwrap();
        check("lz4", Some(len), &packed, &mut decoder);
        let len = encoder.lzf(bytes, &mut packed).unwrap();
        check("lzf", len, &packed, &mut decoder);
        let codecs = [
            BloscCodec::BloscLz,
            BloscCodec::Lz4,
            BloscCodec::Snappy,
            BloscCodec::Zlib,
            BloscCodec::Zstd,
        ];
        let how = Blosc {
            codec: codecs[i % 5],
            level: level as u8,
            sort: [Sort::Nothing, Sort::Bytes, Sort::Bits][i / 5 % 3],
            size,
        };
        let len = encoder.blosc(&how, bytes, &mut packed).unwrap();
        assert!(
            len <= bytes.len() + 16,
            "{case}: {how:?} makes {len} bytes of {}",
            bytes.len()
        );
        check(&format!("{how:?}"), Some(len), &packed, &mut decoder);
    }
}

/// Whoever reads a part of a file unpacks single blocks.
#[test]
fn single_blocks_of_a_chunk() {
    let (mut decoder, mut count) = (Decoder::default(), 0);
    for case in cases().iter().filter(|case| case.codec == "blosc") {
        let Some(head) = case.packed.first_chunk::<16>() else {
            continue;
        };
        let size = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        for (i, right) in case.out.chunks(size.max(1)).enumerate() {
            let start = case.packed[16..].chunks(4).nth(i).and_then(<[u8]>::first_chunk);
            let start = start.map_or(0, |start| u32::from_le_bytes(*start) as usize);
            let packed = case.packed.get(start..).unwrap_or(&[]);
            let mut out = vec![0xa5; right.len()];
            // Those of version 2, and bytes that are there as they are, have no such blocks.
            if head[2] & 5 == 5 || head[2] & 2 != 0 {
                assert!(decoder.blosc_block(head, packed, &mut out).is_err(), "{case}");
            } else {
                decoder.blosc_block(head, packed, &mut out).unwrap();
                assert!(out == right, "{case}, block {i}");
                let mut long = vec![0; size + 1];
                assert!(decoder.blosc_block(head, packed, &mut long).is_err(), "{case}");
                count += 1;
            }
        }
        assert!(decoder.blosc_block(head, &case.packed, &mut []).is_err(), "{case}");
    }
    assert!(count > 80, "{count} blocks");
}

/// Changes of the encoders must not make files larger. The libraries for zlib, zstd and bzip2 may change a little.
#[test]
fn what_we_pack_is_as_small_as_before() {
    let steps: Vec<u8> = (0..50_000u32).flat_map(|i| (i / 3 * 7 + i % 3).to_le_bytes()).collect();
    let waves: Vec<u8> = (0..50_000)
        .flat_map(|i| (((f64::from(i) / 300.0).sin() * 1000.0) as i16).to_le_bytes())
        .collect();
    let text: Vec<u8> = (0..4000)
        .flat_map(|i| format!("row {} of the table; ", i % 700).into_bytes())
        .collect();
    let (mut encoder, mut room, mut sizes) = (Encoder::default(), Buffer::default(), Vec::new());
    for (bytes, size) in [(&steps, 4), (&waves, 2), (&text, 1)] {
        let mut those = vec![
            encoder.lz4(bytes, &mut room).unwrap().unwrap_or(0),
            encoder.lzf(bytes, &mut room).unwrap().unwrap_or(0),
            encoder.blosclz(bytes, &mut room).unwrap().unwrap_or(0),
            encoder.bzip2(9, bytes, &mut room).unwrap(),
        ];
        for codec in [
            BloscCodec::BloscLz,
            BloscCodec::Lz4,
            BloscCodec::Snappy,
            BloscCodec::Zlib,
            BloscCodec::Zstd,
        ] {
            for sort in [Sort::Nothing, Sort::Bytes, Sort::Bits] {
                let how = Blosc {
                    codec,
                    level: 5,
                    sort,
                    size,
                };
                those.push(encoder.blosc(&how, bytes, &mut room).unwrap());
            }
        }
        sizes.push(those);
    }
    let before = [
        [
            0, 199578, 199579, 34532, 199645, 4551, 2229, 200016, 4451, 2401, 200016, 12213, 10221, 69564, 2194, 1080,
            131687, 1610, 405,
        ],
        [
            27823, 37474, 40065, 10426, 47101, 24532, 34912, 33532, 20865, 37405, 46984, 26359, 35634, 19951, 13037,
            20144, 10008, 10028, 19828,
        ],
        [
            4226, 19102, 19104, 2029, 19218, 19218, 9806, 11054, 11054, 8571, 12371, 12371, 10531, 3745, 3745, 3745,
            620, 620, 620,
        ],
    ];
    let is_as_small = sizes
        .iter()
        .zip(&before)
        .all(|(now, before)| now.iter().zip(before).all(|(now, before)| *now <= before + before / 50));
    assert!(is_as_small, "{sizes:?}");
}
