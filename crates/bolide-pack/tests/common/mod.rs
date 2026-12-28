//! Streams for tests, and memory that shows when somebody reads or writes too far.
//!
//! `BOLIDE_FUZZ=1000000 cargo test --release` tries more cases than usual.
#![allow(dead_code, reason = "each test uses a part of it")]

#[cfg(unix)]
#[allow(unsafe_code)]
pub mod in_c;
#[cfg(unix)]
#[allow(unsafe_code)]
pub mod pages;

use std::env;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;

use bolide_pack::deflate::{AT_ONCE, Job, Jobs, Parts, Trouble, Wrapper};
use flate2::{Compress, Compression, FlushCompress, Status};

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// From 0 up to `n`, without `n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

pub const WRAPPERS: [Wrapper; 3] = [Wrapper::None, Wrapper::Zlib, Wrapper::Gzip];

pub fn cases(usual: u64) -> u64 {
    env::var("BOLIDE_FUZZ").map_or(usual, |n| n.parse().unwrap())
}

/// Streams that are unpacked together, and what became of them.
pub struct Together<'a> {
    pub left: Vec<Job<'a, usize>>,
    pub done: Vec<Option<Result<(usize, usize), Trouble>>>,
    pub under_way: usize,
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

pub fn packed(bytes: &[u8], level: u32, wrapper: Wrapper) -> Vec<u8> {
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
pub fn random_bytes(random: &mut Random, most: usize) -> Vec<u8> {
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
pub fn random_numbers(random: &mut Random, n: usize) -> Vec<u8> {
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
pub struct Bits(pub Vec<bool>);

impl Bits {
    pub fn push(&mut self, number: usize, bits: usize) {
        self.0.extend((0..bits).map(|i| number >> i & 1 == 1));
    }

    /// Codes begin with their highest bit.
    pub fn push_code(&mut self, (code, bits): (usize, usize)) {
        self.0.extend((0..bits).rev().map(|i| code >> i & 1 == 1));
    }

    pub fn bytes(&self) -> Vec<u8> {
        let byte = |bits: &[bool]| bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
        self.0.chunks(8).map(byte).collect()
    }
}

/// The lengths of a code for some of `n` symbols, which can have up to 15 bits, and always `wanted`.
pub fn random_code(random: &mut Random, n: usize, wanted: Option<usize>) -> Vec<u8> {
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
pub fn codes(lengths: &[u8]) -> Vec<(usize, usize)> {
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
pub fn push_codes(bits: &mut Bits, symbols: &[u8], distances: &[u8]) {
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
pub fn random_stream(random: &mut Random) -> Vec<u8> {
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

pub fn n_extra(length: usize) -> usize {
    length / 4 - 1
}

/// Unpack one stream of gzip on several threads, if that works.
pub fn unpack_parts(parts: Option<Parts>, threads: usize) -> Option<(Vec<u8>, usize)> {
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
