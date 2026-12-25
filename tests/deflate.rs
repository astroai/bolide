//! DEFLATE against zlib-rs: the same bytes, and the same streams that are refused.
//!
//! `BOLIDE_FUZZ=1000000 cargo test --release --test deflate` tries more cases than usual.

mod common;

use std::env;

use bolide::deflate::{self, Trouble, Wrapper};
use common::Random;
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};

const WRAPPERS: [Wrapper; 3] = [Wrapper::None, Wrapper::Zlib, Wrapper::Gzip];

fn cases(usual: u64) -> u64 {
    env::var("BOLIDE_FUZZ").map_or(usual, |n| n.parse().unwrap())
}

/// What zlib-rs makes of a stream: all bytes that come out, and how many go in when it is right.
fn expected(stream: &[u8], wrapper: Wrapper, room: usize) -> (Vec<u8>, Result<usize, Trouble>) {
    let mut inflate = match wrapper {
        Wrapper::None => Decompress::new(false),
        Wrapper::Zlib => Decompress::new(true),
        Wrapper::Gzip => Decompress::new_gzip(15),
    };
    let mut out = vec![0; room + 1];
    let result = loop {
        let before = (inflate.total_in() as usize, inflate.total_out() as usize);
        let status = inflate.decompress(&stream[before.0..], &mut out[before.1..], FlushDecompress::None);
        let after = (inflate.total_in() as usize, inflate.total_out() as usize);
        match status {
            _ if after.1 > room => break Err(Trouble::TooLong),
            Ok(Status::StreamEnd) => break Ok(after.0),
            Ok(_) if after == before => break Err(Trouble::Cut),
            Ok(_) => {}
            Err(_) => break Err(Trouble::Invalid),
        }
    };
    out.truncate(inflate.total_out() as usize);
    (out, result)
}

/// Unpack in both ways, compare all of it with zlib-rs, and return whether the stream is right.
fn compare(stream: &[u8], wrapper: Wrapper, room: usize, about: &str) -> bool {
    let (bytes, result) = expected(stream, wrapper, room);
    let mut out = vec![0xaa; room + 64];
    let unpacked = deflate::unpack(stream, wrapper, &mut out[..room]);
    assert!(out[room..] == [0xaa; 64], "{about}: bytes behind the room");
    let mut more = b"before".to_vec();
    let read = deflate::unpack_more(stream, wrapper, room, &mut more);
    assert_eq!(unpacked.is_ok(), read.is_ok(), "{about}");
    match result {
        Ok(size) => {
            assert_eq!((unpacked, read), (Ok((size, bytes.len())), Ok(size)), "{about}");
            assert!(
                out[..bytes.len()] == bytes && more[..6] == *b"before" && more[6..] == bytes,
                "{about}"
            );
        }
        // Where a stream is cut and wrong too, and where it is also too long, nobody has to find the same first.
        Err(Trouble::TooLong) => assert!(unpacked.is_err(), "{about}"),
        Err(trouble) => {
            assert_eq!((unpacked.err(), read.err()), (Some(trouble), Some(trouble)), "{about}");
            // Files that are cut can be read as far as they go.
            assert!(
                trouble == Trouble::Invalid || more[6..] == bytes,
                "{about}: {} {}",
                more.len() - 6,
                bytes.len()
            );
        }
    }
    result.is_ok()
}

fn packed(bytes: &[u8], level: u32, wrapper: Wrapper) -> Vec<u8> {
    let mut deflate = match wrapper {
        Wrapper::Gzip => Compress::new_gzip(Compression::new(level), 15),
        _ => Compress::new(Compression::new(level), wrapper == Wrapper::Zlib),
    };
    let mut out = vec![0; bytes.len() * 2 + 1000];
    let status = deflate.compress(bytes, &mut out, FlushCompress::Finish).unwrap();
    assert_eq!(status, Status::StreamEnd);
    out.truncate(deflate.total_out() as usize);
    out
}

/// Bytes with many or few different ones, with runs and with repetitions from far away.
fn random_bytes(random: &mut Random, most: usize) -> Vec<u8> {
    let n = random.below(most + 1);
    let mut bytes = Vec::with_capacity(n + 300);
    while bytes.len() < n {
        let length = 1 + random.below(300);
        match random.below(4) {
            0 => {
                let bits = random.below(9);
                bytes.extend((0..length).map(|_| (random.next() as u8).checked_shr(8 - bits as u32).unwrap_or(0)));
            }
            1 => bytes.extend(vec![random.next() as u8; length]),
            _ if !bytes.is_empty() => {
                let far = random.pick(&[8, 40, 33_000]);
                let from = bytes.len() - 1 - random.below(bytes.len().min(far));
                (0..length).for_each(|i| bytes.push(bytes[from + i]));
            }
            _ => {}
        }
    }
    bytes.truncate(n);
    bytes
}

/// A stream with the lowest bit of each byte first.
#[derive(Default)]
struct Bits(Vec<bool>);

impl Bits {
    fn push(&mut self, number: usize, bits: usize) {
        self.0.extend((0..bits).map(|i| number >> i & 1 == 1));
    }

    /// Codes begin with their highest bit.
    fn push_code(&mut self, (code, bits): (usize, usize)) {
        self.0.extend((0..bits).rev().map(|i| code >> i & 1 == 1));
    }

    fn bytes(&self) -> Vec<u8> {
        let byte = |bits: &[bool]| bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
        self.0.chunks(8).map(byte).collect()
    }
}

/// The lengths of a code for some of `n` symbols, which can have up to 15 bits, and always `wanted`.
fn random_code(random: &mut Random, n: usize, wanted: Option<usize>) -> Vec<u8> {
    let codes = if random.below(8) == 0 {
        1
    } else {
        2 + random.below(n - 1)
    };
    let mut leaves = vec![1; codes.min(2)];
    while leaves.len() < codes {
        // Often the longest one, so that some codes get very long.
        let i = if random.below(3) == 0 {
            leaves.len() - 1
        } else {
            random.below(leaves.len())
        };
        if leaves[i] < 15 {
            leaves[i] += 1;
            leaves.push(leaves[i]);
        }
    }
    let mut lengths = vec![0; n];
    let mut place = |symbol: usize, length| {
        let at = (symbol..n).chain(0..symbol).find(|&at| lengths[at] == 0).unwrap();
        lengths[at] = length;
    };
    for (i, length) in leaves.into_iter().enumerate() {
        place(wanted.filter(|_| i == 0).unwrap_or_else(|| random.below(n)), length);
    }
    lengths
}

/// The code of each symbol, and how many bits it has.
fn codes(lengths: &[u8]) -> Vec<(usize, usize)> {
    let (mut codes, mut code) = (vec![(0, 0); lengths.len()], 0);
    for bits in 1..=15 {
        code *= 2;
        for (symbol, _) in lengths
            .iter()
            .enumerate()
            .filter(|(_, length)| usize::from(**length) == bits)
        {
            codes[symbol] = (code, bits);
            code += 1;
        }
    }
    codes
}

/// Blocks of all kinds with codes that no real encoder would choose. Most of them are right.
fn random_stream(random: &mut Random) -> Vec<u8> {
    let (mut bits, mut written) = (Bits::default(), 0);
    let blocks = 1 + random.below(4);
    for block in 0..blocks {
        bits.push((block + 1 == blocks).into(), 1);
        let (symbols, distances) = match random.below(5) {
            0 => {
                let size = random.pick(&[0, 1, 100, 1000]);
                bits.push(0, 2);
                bits.0.resize(bits.0.len().next_multiple_of(8), random.below(2) == 0);
                bits.push(size | (!size & 0xffff) << 16, 32);
                (0..size).for_each(|_| bits.push(random.below(256), 8));
                written += size;
                continue;
            }
            1 => {
                bits.push(1, 2);
                let length = |symbol| match symbol {
                    0..144 => 8,
                    144..256 => 9,
                    256..280 => 7,
                    _ => 8,
                };
                ((0..288).map(length).collect(), vec![5; 32])
            }
            _ => {
                bits.push(2, 2);
                let (n, n_distances) = (257 + random.below(30), 1 + random.below(30));
                let (symbols, distances) = (
                    random_code(random, n, Some(256)),
                    random_code(random, n_distances.max(2), None),
                );
                let n_distances = distances.len();
                bits.push(n - 257 | (n_distances - 1) << 5 | 15 << 10, 14);
                // 13 codes with 4 bits and 6 with 5 of them, in the order that DEFLATE has for them.
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let code: Vec<u8> = (0..19).map(|i| if i < 13 { 4 } else { 5 }).collect();
                ORDER.iter().for_each(|&i| bits.push(code[i].into(), 3));
                let code = codes(&code);
                let all = [&symbols[..], &distances].concat();
                let mut i = 0;
                while i < all.len() {
                    let same = all[i..].iter().take_while(|&&length| length == all[i]).count();
                    if all[i] == 0 && same >= 11 {
                        bits.push_code(code[18]);
                        bits.push(same.min(138) - 11, 7);
                        i += same.min(138);
                    } else if all[i] == 0 && same >= 3 {
                        bits.push_code(code[17]);
                        bits.push(same - 3, 3);
                        i += same;
                    } else {
                        bits.push_code(code[usize::from(all[i])]);
                        i += 1;
                        if same >= 4 {
                            bits.push_code(code[16]);
                            bits.push((same - 1).min(6) - 3, 2);
                            i += (same - 1).min(6);
                        }
                    }
                }
                (symbols, distances)
            }
        };
        let used = |lengths: &[u8]| {
            (0..lengths.len())
                .filter(|&symbol| lengths[symbol] > 0)
                .collect::<Vec<_>>()
        };
        let (used_symbols, used_distances) = (used(&symbols), used(&distances));
        let (symbols, distances) = (codes(&symbols), codes(&distances));
        for _ in 0..random.pick(&[0, 10, 1000, 5000]) {
            let symbol = random.pick(&used_symbols);
            if symbol == 256 {
                continue;
            }
            if symbol > 256 && written == 0 {
                continue;
            }
            if symbol > 256 {
                let distance = random.pick(&used_distances);
                let extra = |symbol: usize, group: usize| (symbol / group).saturating_sub(1);
                let nearest = if distance < 4 {
                    1 + distance
                } else {
                    1 + ((2 + distance % 2) << extra(distance, 2))
                };
                // Sometimes a distance goes too far, or the symbol does not exist.
                if (nearest > written || distance > 29 || symbol > 285) && random.below(3000) > 0 {
                    continue;
                }
                bits.push_code(symbols[symbol]);
                let n = if symbol >= 285 { 0 } else { extra(symbol - 257, 4) };
                let more = random.below(1 << n);
                bits.push(more, n);
                bits.push_code(distances[distance]);
                let n = extra(distance, 2);
                bits.push(random.below((1 << n).min(written.saturating_sub(nearest) + 1)), n);
                written += match symbol - 257 {
                    i @ 0..8 => 3 + i,
                    28 => 258,
                    i => 3 + ((4 + i % 4) << n_extra(i)) + more,
                };
            } else {
                bits.push_code(symbols[symbol]);
                written += 1;
            }
        }
        bits.push_code(symbols[256]);
    }
    bits.bytes()
}

fn n_extra(length: usize) -> usize {
    length / 4 - 1
}

#[test]
fn unpacks_what_zlib_packs() {
    let mut random = Random(1);
    for case in 0..cases(2000) {
        let most = random.pick(&[10, 300, 5000, 100_000]);
        let bytes = random_bytes(&mut random, most);
        let (level, wrapper) = (random.below(10) as u32, random.pick(&WRAPPERS));
        let mut stream = packed(&bytes, level, wrapper);
        let behind = random.pick(&[0, 1, 20]);
        stream.extend(random.bytes(behind));
        let about = format!("case {case}, level {level}, {wrapper:?}");
        assert!(compare(&stream, wrapper, bytes.len(), &about));
        assert!(compare(&stream, wrapper, bytes.len() + random.below(500), &about));
        if !bytes.is_empty() {
            assert!(!compare(&stream, wrapper, random.below(bytes.len()), &about));
        }
    }
}

#[test]
fn unpacks_codes_that_nobody_would_choose() {
    let mut random = Random(2);
    let mut right = 0;
    let cases = cases(5000);
    for case in 0..cases {
        let stream = random_stream(&mut random);
        let (bytes, result) = expected(&stream, Wrapper::None, 10_000_000);
        right += u64::from(result.is_ok());
        for room in [bytes.len(), bytes.len() + 1000] {
            compare(&stream, Wrapper::None, room, &format!("case {case}"));
        }
    }
    assert!(right > cases / 2 && right < cases, "{right} of {cases} are right");
}

#[test]
fn refuses_the_same_damage_as_zlib() {
    let mut random = Random(3);
    let mut right = 0;
    let cases = cases(40_000);
    for case in 0..cases {
        let (mut stream, wrapper) = if random.below(2) == 0 {
            (random_stream(&mut random), Wrapper::None)
        } else {
            let (bytes, wrapper) = (random_bytes(&mut random, 3000), random.pick(&WRAPPERS));
            (packed(&bytes, random.below(10) as u32, wrapper), wrapper)
        };
        if random.below(3) == 0 {
            stream.truncate(random.below(stream.len() + 1));
        }
        for _ in 0..random.below(4).min(stream.len()) {
            // The start of the stream decides the most.
            let within = random.pick(&[20, 100, usize::MAX]).min(stream.len());
            stream[random.below(within)] ^= 1 << random.below(8);
        }
        let room = random.pick(&[100, 3000, 200_000]);
        let start = &stream[..stream.len().min(20)];
        let about = format!("case {case}, {wrapper:?}, {} bytes from {start:02x?} on", stream.len());
        right += u64::from(compare(&stream, wrapper, room, &about));
    }
    assert!(
        right > cases / 10 && right < cases * 9 / 10,
        "{right} of {cases} are right"
    );
}

#[test]
fn reads_every_header_of_gzip() {
    let mut random = Random(4);
    let bytes = random_bytes(&mut random, 1000);
    let plain = packed(&bytes, 6, Wrapper::Gzip);
    let mut right = 0;
    for case in 0..cases(20_000) {
        let flags = random.next() as u8 & random.pick(&[0x1f, 0x1f, 0x1f, 0xff]);
        let mut stream = plain[..10].to_vec();
        stream[3] = flags;
        if flags & 4 != 0 {
            let size = random.below(300);
            stream.extend((size as u16).to_le_bytes());
            stream.extend(random.bytes(size));
        }
        for text in [8, 16] {
            if flags & text != 0 {
                stream.extend((0..random.below(50)).map(|_| 1 + random.below(255) as u8));
                stream.push(0);
            }
        }
        if flags & 2 != 0 {
            let mut check = flate2::Crc::new();
            check.update(&stream);
            stream.extend((check.sum() as u16).to_le_bytes());
        }
        let header = stream.len();
        stream.extend(&plain[10..]);
        match random.below(4) {
            0 => stream.truncate(random.below(stream.len() + 1)),
            1 => stream[random.below(header)] ^= 1 << random.below(8),
            _ => {}
        }
        right += u64::from(compare(
            &stream,
            Wrapper::Gzip,
            bytes.len(),
            &format!("case {case}, flags {flags}"),
        ));
    }
    assert!(right > 0);
}
