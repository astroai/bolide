//! DEFLATE against zlib-rs: the same bytes, the same streams that are refused, and streams that are as small.
//!
//! `BOLIDE_FUZZ=1000000 cargo test --release --test deflate` tries more cases than usual.

use std::env;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;

use bolide_pack::deflate::{self, AT_ONCE, Job, Jobs, Packer, Parts, SPARE, Trouble, Unpacker, Wrapper};
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// From 0 up to `n`, without `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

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

/// Unpack in every way, compare all of it with zlib-rs, and return whether the stream is right.
fn compare(stream: &[u8], wrapper: Wrapper, room: usize, about: &str) -> bool {
    let (bytes, result) = expected(stream, wrapper, room);
    let mut out = vec![0xaa; room + 64];
    let unpacked = deflate::unpack(stream, wrapper, &mut out[..room]);
    assert!(out[room..] == [0xaa; 64], "{about}: bytes behind the room");
    check(&unpacked, &out, &bytes, &result, about);
    let (width, mostly_literals) = (4 + stream.len() % 8, bytes.len() % 2 == 0);
    let unpacked = deflate::unpack_with_tables(stream, wrapper, &mut out[..room], width, mostly_literals);
    let about = &format!("{about}, tables of {width} bits, mostly literals: {mostly_literals}");
    assert!(out[room..] == [0xaa; 64], "{about}: bytes behind the room");
    check(&unpacked, &out, &bytes, &result, about);
    let mut more = b"before".to_vec();
    let read = deflate::unpack_more(stream, wrapper, room, &mut more);
    match result {
        Err(Trouble::TooLong) => assert!(read.is_err(), "{about}"),
        _ => assert_eq!(read, result, "{about}"),
    }
    // Files that are cut can be read as far as they go.
    assert!(
        more[..6] == *b"before" && (matches!(read, Err(Trouble::Invalid | Trouble::TooLong)) || more[6..] == bytes),
        "{about}: {} {}",
        more.len() - 6,
        bytes.len()
    );
    result.is_ok()
}

/// Compare what we unpacked into `out` with what zlib-rs made of the same stream.
fn check(
    unpacked: &Result<(usize, usize), Trouble>,
    out: &[u8],
    bytes: &[u8],
    result: &Result<usize, Trouble>,
    about: &str,
) {
    match *result {
        Ok(size) => {
            assert_eq!(*unpacked, Ok((size, bytes.len())), "{about}");
            assert!(out[..bytes.len()] == *bytes, "{about}");
        }
        // Where a stream is also too long, nobody has to find the same first.
        Err(Trouble::TooLong) => assert!(unpacked.is_err(), "{about}"),
        Err(trouble) => assert_eq!(*unpacked, Err(trouble), "{about}"),
    }
}

/// Streams that are unpacked together, and what became of them.
struct Together<'a> {
    left: Vec<Job<'a, usize>>,
    done: Vec<Option<Result<(usize, usize), Trouble>>>,
    under_way: usize,
}

impl<'a> Jobs<'a> for Together<'a> {
    type Label = usize;

    fn next(&mut self) -> Option<Job<'a, usize>> {
        let job = self.left.pop()?;
        self.under_way += 1;
        assert!(self.under_way <= AT_ONCE);
        Some(job)
    }

    fn done(&mut self, job: Job<'a, usize>, result: Result<(usize, usize), Trouble>) {
        assert!(
            self.done[job.label].replace(result).is_none(),
            "job {} is done twice",
            job.label
        );
        self.under_way -= 1;
    }
}

/// Unpack streams together, each with its room, and compare each with zlib-rs. Returns how many are right.
fn compare_together(unpacker: &mut Unpacker, streams: &[(Vec<u8>, usize)], wrapper: Wrapper, about: &str) -> usize {
    const GAP: usize = 64;
    let mut out = vec![0xaa; streams.iter().map(|(_, room)| room + GAP).sum()];
    let (mut left, mut rest) = (Vec::new(), &mut out[..]);
    for (label, (packed, room)) in streams.iter().enumerate() {
        let (out, more) = rest.split_at_mut(room + GAP);
        left.push(Job {
            packed,
            out: &mut out[..*room],
            label,
        });
        rest = more;
    }
    let mut jobs = Together {
        left,
        done: vec![None; streams.len()],
        under_way: 0,
    };
    unpacker.unpack_each(wrapper, &mut jobs);
    let (done, mut right, mut rest) = (jobs.done, 0, &out[..]);
    for (i, ((packed, room), unpacked)) in streams.iter().zip(done).enumerate() {
        let (out, more) = rest.split_at(room + GAP);
        rest = more;
        let about = format!("{about}, stream {i} of {}, room for {room} bytes", streams.len());
        let (bytes, result) = expected(packed, wrapper, *room);
        assert!(out[*room..] == [0xaa; GAP], "{about}: bytes behind the room");
        check(&unpacked.expect(&about), out, &bytes, &result, &about);
        right += usize::from(result.is_ok());
    }
    right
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

/// Bytes as images and tables have them: numbers with noise in the last bits, with runs, zeros, or with rows that are
/// like the one before. The bytes of the numbers can come in planes.
fn random_numbers(random: &mut Random, n: usize) -> Vec<u8> {
    let (size, noise) = (random.pick(&[1, 2, 4, 8]), random.below(30));
    let (row, repeated) = (1 + random.below(5000), random.below(3) == 0);
    let (runs, rare) = (random.pick(&[1, 1, 1, 10, 2000]), random.pick(&[1, 1, 100, 10_000]));
    let base = random.next() >> 1;
    let mut numbers = Vec::new();
    while numbers.len() < n / size {
        let number = match numbers.len().checked_sub(row) {
            Some(before) if repeated && random.below(20) > 0 => numbers[before],
            _ if random.below(rare) > 0 => 0,
            _ => base + (random.next() & ((1 << noise) - 1)),
        };
        let run = 1 + random.below(runs);
        numbers.extend((0..run).map(|_| number));
    }
    numbers.truncate(n / size);
    let shuffled = random.below(2) == 0;
    let byte = |number: u64, i: usize| number.to_be_bytes()[8 - size + i];
    let mut bytes: Vec<u8> = if shuffled {
        (0..size)
            .flat_map(|i| numbers.iter().map(move |&number| byte(number, i)))
            .collect()
    } else {
        numbers
            .iter()
            .flat_map(|&number| (0..size).map(move |i| byte(number, i)))
            .collect()
    };
    bytes.resize(n, 1);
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

/// Say how long the codes of a block are.
fn push_codes(bits: &mut Bits, symbols: &[u8], distances: &[u8]) {
    bits.push(symbols.len() - 257 + ((distances.len() - 1) << 5) + (15 << 10), 14);
    // 13 codes with 4 bits and 6 with 5 of them, in the order that DEFLATE has for them.
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let code: Vec<u8> = (0..19).map(|i| if i < 13 { 4 } else { 5 }).collect();
    ORDER.iter().for_each(|&i| bits.push(code[i].into(), 3));
    let code = codes(&code);
    let all = [symbols, distances].concat();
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
                push_codes(&mut bits, &symbols, &distances);
                (symbols, distances)
            }
        };
        let used = |lengths: &[u8]| {
            (0..lengths.len())
                .filter(|&symbol| lengths[symbol] > 0)
                .collect::<Vec<_>>()
        };
        let (mut used_symbols, used_distances) = (used(&symbols), used(&distances));
        if random.below(2) == 0 {
            // Then each symbol comes as often as its code says.
            let times = |&symbol: &usize| 1 << (15 - symbols[symbol]);
            used_symbols = used_symbols
                .iter()
                .flat_map(|symbol| vec![*symbol; times(symbol)])
                .collect();
        }
        let (symbols, distances) = (codes(&symbols), codes(&distances));
        for _ in 0..random.pick(&[0, 10, 10, 1000, 1000, 5000, 5000, 30_000]) {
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
fn unpacks_the_same_with_all_tables() {
    for seed in 0..cases(200) {
        let mut random = Random(seed);
        let n = random.below(1_000_000);
        let bytes = random_numbers(&mut random, n);
        let level = random.below(10) as u32;
        let stream = packed(&bytes, level, Wrapper::None);
        let mut out = vec![0; bytes.len()];
        for (width, mostly_literals) in (9..12).flat_map(|width| [(width, false), (width, true)]) {
            let unpacked = deflate::unpack_with_tables(&stream, Wrapper::None, &mut out, width, mostly_literals);
            let is_right = unpacked == Ok((stream.len(), bytes.len())) && out == bytes;
            assert!(
                is_right,
                "seed {seed}, level {level}, {width} bits, mostly literals: {mostly_literals}"
            );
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
fn unpacks_matches_that_need_all_bits() {
    let mut random = Random(3);
    // Together, two literals can take 11 bits, which is the most that a look-up stands for. A match from far away takes
    // as many, and then the 13 extra ones of its distance.
    let mut symbols = [0; 258];
    symbols[..20].fill(5);
    symbols[20..39].fill(6);
    (symbols[256], symbols[257]) = (6, 4);
    let mut distances = [0; 30];
    distances[22..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 7]);
    let mut bits = Bits::default();
    bits.push(0b101, 3);
    push_codes(&mut bits, &symbols, &distances);
    let (symbols, distances) = (codes(&symbols), codes(&distances));
    for step in 0..60_000 {
        if step < 20_000 || random.below(10) > 0 {
            bits.push_code(symbols[random.below(20)]);
            bits.push_code(symbols[20 + random.below(19)]);
        } else {
            bits.push_code(symbols[257]);
            bits.push_code(distances[29]);
            bits.push(random.below(1 << 13), 13);
        }
    }
    bits.push_code(symbols[256]);
    let stream = bits.bytes();
    let (bytes, _) = expected(&stream, Wrapper::None, 200_000);
    assert!(compare(&stream, Wrapper::None, bytes.len(), "all bits"));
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
fn unpacks_many_together() {
    let mut random = Random(9);
    let mut unpacker = Unpacker::default();
    let (mut right, mut all) = (0, 0);
    for case in 0..cases(6000) {
        let wrapper = random.pick(&WRAPPERS);
        let is_large = random.below(50) == 0;
        let most = if is_large {
            400_000
        } else {
            random.pick(&[10, 300, 5000, 30_000])
        };
        let is_damaged = random.below(2) == 0;
        // Neighbours are often of one kind, as in an image.
        let mut kind = 0;
        let streams: Vec<_> = (0..random.below(9))
            .map(|i| {
                if i == 0 || random.below(4) == 0 {
                    kind = random.below(if wrapper == Wrapper::None { 4 } else { 3 });
                }
                let n = random.below(most + 1);
                let level = random.below(10) as u32;
                let (mut stream, size) = match kind {
                    0 => (packed(&random_bytes(&mut random, n), level, wrapper), n),
                    1 => (packed(&random_numbers(&mut random, n), level, wrapper), n),
                    // Nothing but literals.
                    2 => {
                        let bytes: Vec<u8> = (0..n).map(|_| (random.next() % 200) as u8).collect();
                        (packed(&bytes, level, wrapper), n)
                    }
                    _ => {
                        let stream = random_stream(&mut random);
                        let size = expected(&stream, wrapper, 1_000_000).0.len();
                        (stream, size)
                    }
                };
                if is_damaged && random.below(3) == 0 {
                    stream.truncate(random.below(stream.len() + 1));
                }
                if is_damaged && random.below(3) == 0 && !stream.is_empty() {
                    let within = random.pick(&[20, 100, usize::MAX]).min(stream.len());
                    stream[random.below(within)] ^= 1 << random.below(8);
                }
                let more = random.pick(&[0, 0, 1, SPARE, SPARE, 500]);
                let room = if random.below(10) == 0 {
                    random.below(size + 1)
                } else {
                    size + more
                };
                (stream, room)
            })
            .collect();
        all += streams.len();
        right += compare_together(&mut unpacker, &streams, wrapper, &format!("case {case}, {wrapper:?}"));
    }
    assert!(right > all / 2 && right < all * 9 / 10, "{right} of {all} are right");
}

/// Unpack one stream of gzip on several threads, if that works.
fn unpack_parts(parts: Option<Parts>, threads: usize) -> Option<(Vec<u8>, usize)> {
    let (parts, next) = (parts?, AtomicUsize::new(0));
    let work = || {
        while let part = next.fetch_add(1, Relaxed)
            && part < parts.count()
        {
            parts.unpack(part);
        }
    };
    thread::scope(|scope| (0..threads).for_each(|_| _ = scope.spawn(work)));
    parts.finish()
}

#[test]
fn unpacks_one_stream_on_several_threads() {
    for seed in 0..cases(30) {
        let mut random = Random(seed);
        let mut bytes = Vec::new();
        let size = 100_000 + random.below(1_500_000);
        while bytes.len() < size {
            let n = 1 + random.below(size);
            bytes.extend(match random.below(4) {
                0 => random_bytes(&mut random, n),
                1 => random.bytes(n / 8),
                _ => random_numbers(&mut random, n),
            });
        }
        let level = random.pick(&[None, Some(0), Some(1), Some(1), Some(4), Some(6), Some(9)]);
        let mut stream = Vec::new();
        match level {
            Some(level) => stream = packed(&bytes, level, Wrapper::Gzip),
            None => Packer::default().pack_into(&bytes, Wrapper::Gzip, &mut stream).unwrap(),
        }
        let (size, threads) = (stream.len() / (1 + random.below(20)), 1 + random.below(4));
        let about = format!("seed {seed}, level {level:?}, parts of {size} bytes, {threads} threads");
        let all = unpack_parts(Parts::of(&stream, size - 20), threads);
        // The second part can only begin when the first one has as many bytes as a match can go back, and bytes that are
        // not packed can look like a block.
        assert!(all.is_some() || size < 34_000 || level == Some(0), "{about}");
        assert!(all.is_none_or(|all| all == (bytes, stream.len())), "{about}");

        // Whatever is wrong with a stream, this gives the right bytes or none.
        for _ in 0..3 {
            let place = random.below(stream.len());
            match random.below(4) {
                0 => stream.truncate(place.max(20)),
                1 => stream[place] = random.next() as u8,
                2 => stream[place] ^= 1 << random.below(8),
                _ => stream.extend_from_within(place..),
            }
            let mut bytes = Vec::new();
            let read = deflate::unpack_more(&stream, Wrapper::Gzip, usize::MAX, &mut bytes);
            let all = unpack_parts(Parts::of(&stream, size), threads);
            let is_right = all.is_none_or(|all| Ok(all.1) == read && all.0 == bytes);
            assert!(is_right, "{about}, damaged");
        }
    }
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

/// Pack some bytes, and check that zlib-rs and we get them back. Returns how many the stream has.
fn check_packed(packer: &mut Packer, bytes: &[u8], wrapper: Wrapper, about: &str) -> usize {
    let mut stream = vec![0; Packer::most(bytes.len())];
    let size = packer.pack(bytes, wrapper, &mut stream).expect(about);
    let (out, result) = expected(&stream[..size], wrapper, bytes.len());
    assert!(result == Ok(size) && out == bytes, "{about}: {result:?}");
    assert!(compare(&stream[..size], wrapper, bytes.len(), about));
    size
}

#[test]
fn packs_what_zlib_unpacks() {
    let mut random = Random(5);
    let mut packer = Packer::default();
    for case in 0..cases(1000) {
        let most = random.pick(&[10, 300, 5000, 70_000, 400_000]);
        let bytes = if random.below(3) == 0 {
            random_bytes(&mut random, most)
        } else {
            let n = random.below(most + 1);
            random_numbers(&mut random, n)
        };
        let wrapper = random.pick(&WRAPPERS);
        let about = format!("case {case}, {wrapper:?}, {} bytes", bytes.len());
        let size = check_packed(&mut packer, &bytes, wrapper, &about);

        // What was packed before makes no difference, and neither does the room, if it is enough.
        let mut again = vec![0; size];
        let mut fresh = Packer::default();
        assert_eq!(fresh.pack(&bytes, wrapper, &mut again), Some(size), "{about}");
        let mut stream = vec![0; Packer::most(bytes.len())];
        assert_eq!(packer.pack(&bytes, wrapper, &mut stream), Some(size), "{about}");
        assert!(stream[..size] == again, "{about}");
        let less = random.below(size);
        assert_eq!(packer.pack(&bytes, wrapper, &mut again[..less]), None, "{about}");
        assert_eq!(packer.pack(&bytes, wrapper, &mut again[..size - 1]), None, "{about}");
    }
}

#[test]
fn packs_every_size() {
    let mut random = Random(6);
    let mut packer = Packer::default();
    let window = 1 << 16;
    let borders = [1 << 11, 1 << 12, window, 2 * window, 3 * window, 4 * window, 8 * window];
    let around = borders.into_iter().flat_map(|border| border - 3..border + 4);
    for n in (0..600).chain(around) {
        for wrapper in WRAPPERS {
            let bytes = random_numbers(&mut random, n);
            check_packed(&mut packer, &bytes, wrapper, &format!("{n} numbers, {wrapper:?}"));
            // One symbol, few of them, and all.
            check_packed(
                &mut packer,
                &vec![200; n],
                wrapper,
                &format!("{n} equal bytes, {wrapper:?}"),
            );
            let bytes: Vec<u8> = (0..n).map(|_| random.pick(&[0, 144, 255])).collect();
            check_packed(&mut packer, &bytes, wrapper, &format!("{n} of three, {wrapper:?}"));
            check_packed(
                &mut packer,
                &random.bytes(n),
                wrapper,
                &format!("{n} bytes, {wrapper:?}"),
            );
        }
    }
}

#[test]
fn packs_files_part_by_part() {
    let mut random = Random(7);
    let mut packer = Packer::default();
    let part = 1 << 20;
    for n in [0, 1, 5000, part - 1, part, part + 1, 3 * part, 5 * part + 77] {
        for wrapper in WRAPPERS {
            let bytes = random_numbers(&mut random, n);
            let mut stream = Vec::new();
            packer.pack_into(&bytes, wrapper, &mut stream).unwrap();
            let (out, result) = expected(&stream, wrapper, n);
            assert!(
                result == Ok(stream.len()) && out == bytes,
                "{n} bytes, {wrapper:?}: {result:?}"
            );
        }
    }
    let error = packer
        .pack_into(&[1; 100], Wrapper::Gzip, &mut [0; 20][..])
        .unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::WriteZero);
}

#[test]
fn packs_as_small_as_zlib() {
    let mut random = Random(8);
    let mut packer = Packer::default();
    let mut check = |bytes: Vec<u8>, about: &str| {
        let size = check_packed(&mut packer, &bytes, Wrapper::Zlib, about);
        let theirs = packed(&bytes, 2, Wrapper::Zlib).len();
        // Some of this noise takes a little more. That of images does not.
        assert!(
            size <= theirs + theirs / 25 + 8,
            "{about}: {size} bytes and not {theirs}"
        );
    };
    let shuffle = |numbers: &[u8], size: usize| -> Vec<u8> {
        (0..size)
            .flat_map(|i| numbers.iter().skip(i).step_by(size).copied())
            .collect()
    };
    for n in [2048, 100_000] {
        for noise in [3, 6, 9] {
            // The sum of two is not as flat as one.
            let mut pixels = || 1000 + random.below(1 << noise) as u32 + random.below(1 << noise) as u32;
            let shorts: Vec<u8> = (0..n).flat_map(|_| (pixels() as u16).to_be_bytes()).collect();
            check(shuffle(&shorts, 2), &format!("{n} shuffled shorts, {noise} bits"));
            check(shorts, &format!("{n} shorts, {noise} bits"));
            let integers: Vec<u8> = (0..n).flat_map(|_| pixels().to_be_bytes()).collect();
            check(shuffle(&integers, 4), &format!("{n} shuffled integers, {noise} bits"));
            check(integers, &format!("{n} integers, {noise} bits"));
        }
        let mask: Vec<u8> = (0..n)
            .map(|i| if i % 1000 < 300 || i % 331 < 5 { 128 } else { 0 })
            .collect();
        check(mask, &format!("a mask of {n} bytes"));
        check(vec![0; n], &format!("{n} zeros"));
    }
    // Few different numbers, so that far matches pay.
    let some: Vec<u32> = (0..500).map(|_| random.next() as u32).collect();
    let floats: Vec<u8> = (0..50_000).flat_map(|_| random.pick(&some).to_be_bytes()).collect();
    check(floats, "few different floats");
    // The farthest distance, and one more.
    for distance in [1 << 15, (1 << 15) + 1] {
        let noise = random.bytes(distance);
        check([&noise[..], &noise].concat(), &format!("noise again after {distance}"));
    }
}
