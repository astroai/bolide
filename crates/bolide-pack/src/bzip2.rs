//! BZIP2: sort all rotations of a block, so that bytes come together that have the same bytes behind them, and then
//! write how long ago each one was there last, with up to six codes in turn.

mod rotations;

use crate::huffman::{MOST, find_lengths};
use rotations::Rotations;

/// The bytes of a block, after runs were shortened. The last run may be up to 5 bytes, and one more is for the decoder.
const BLOCK: usize = 900_000 - 19;
/// So many symbols in a row have the same code.
const GROUP: usize = 50;
/// The most codes of a block, and the most bits of a symbol in them that others write.
const CODES: usize = 6;
const LONGEST: usize = 17;
/// How often the codes are adapted to the groups that chose them.
const ROUNDS: usize = 3;
/// Runs of the byte that was there last are numbers of these two digits, 1 and 2.
const RUNS: [u16; 2] = [0, 1];

/// Packs one piece of data after the other, in the same memory.
#[derive(Default)]
pub struct Bzip2 {
    block: Vec<u8>,
    rotations: Rotations,
    symbols: Vec<u16>,
    chosen: Vec<u8>,
}

impl Bzip2 {
    /// Write a whole stream to the end of `out`.
    pub fn pack(&mut self, mut bytes: &[u8], out: &mut Vec<u8>) {
        out.extend(b"BZh9");
        let mut out = Writer { out, word: 0, count: 0 };
        let mut sum = 0u32;
        while !bytes.is_empty() {
            let taken = shorten_runs(bytes, &mut self.block);
            let block_sum = checksum(&bytes[..taken]);
            sum = sum.rotate_left(1) ^ block_sum;
            out.put(0x3141_5926, 32);
            out.put(0x5359, 16);
            out.put(block_sum, 32);
            self.write_block(&mut out);
            bytes = &bytes[taken..];
        }
        out.put(0x1772_4538, 32);
        out.put(0x5090, 16);
        out.put(sum, 32);
        out.finish();
    }

    fn write_block(&mut self, out: &mut Writer<'_>) {
        let order = self.rotations.sort(&self.block);
        let first = order
            .iter()
            .position(|&start| start == 0)
            .expect("one of them is the block itself");
        // This bit is 1 for a way to write a block that nobody uses any more.
        out.put(0, 1);
        out.put(first as u32, 24);

        let mut is_used = [false; 256];
        self.block.iter().for_each(|&byte| is_used[usize::from(byte)] = true);
        let has_any = |bytes: &[bool]| u32::from(bytes.contains(&true));
        out.put(is_used.chunks(16).fold(0, |bits, bytes| bits << 1 | has_any(bytes)), 16);
        for bytes in is_used.chunks(16).filter(|bytes| bytes.contains(&true)) {
            out.put(
                bytes.iter().fold(0, |bits, &is_used| bits << 1 | u32::from(is_used)),
                16,
            );
        }

        let alphabet = to_symbols(&self.block, order, &is_used, &mut self.symbols);
        let codes = choose_codes(&self.symbols, alphabet, &mut self.chosen);
        write_codes(&codes, &self.chosen, alphabet, out);
        let codes: Vec<_> = codes.iter().map(|lengths| code(&lengths[..alphabet])).collect();
        for (group, &chosen) in self.symbols.chunks(GROUP).zip(&self.chosen) {
            let code = &codes[usize::from(chosen)];
            for &symbol in group {
                let (bits, count) = code[usize::from(symbol)];
                out.put(bits, count);
            }
        }
    }
}

/// Replace a run of 4 to 255 bytes by the first four and the number of the others, for as many bytes as go into a block.
/// Return how many these are.
fn shorten_runs(bytes: &[u8], block: &mut Vec<u8>) -> usize {
    block.clear();
    let mut taken = 0;
    while let Some(&byte) = bytes.get(taken)
        && block.len() < BLOCK
    {
        if bytes.get(taken + 1).is_none_or(|&next| next != byte) {
            block.push(byte);
            taken += 1;
            continue;
        }
        let run = run(&bytes[taken..bytes.len().min(taken + 255)]);
        block.extend(std::iter::repeat_n(byte, run.min(4)));
        block.extend((run >= 4).then(|| run as u8 - 4));
        taken += run;
    }
    taken
}

/// How many bytes from the first one on are the same.
fn run(bytes: &[u8]) -> usize {
    let sixteens = bytes.as_chunks::<16>().0.iter();
    let run = 16 * sixteens.take_while(|sixteen| **sixteen == [bytes[0]; 16]).count();
    run + bytes[run..].iter().take_while(|&&other| other == bytes[0]).count()
}

/// The CRC of a block, whose highest bit is the first one, unlike that of gzip.
fn checksum(bytes: &[u8]) -> u32 {
    /// What each byte does when so many bytes follow it.
    static TABLES: [[u32; 256]; 8] = {
        let mut tables = [[0; 256]; 8];
        let mut byte = 0;
        while byte < 256 {
            let (mut sum, mut bit) = ((byte as u32) << 24, 0);
            while bit < 8 {
                sum = sum << 1 ^ if sum >> 31 == 1 { 0x04c1_1db7 } else { 0 };
                bit += 1;
            }
            tables[0][byte] = sum;
            byte += 1;
        }
        let mut place = 256;
        while place < 8 * 256 {
            let before = tables[place / 256 - 1][place % 256];
            tables[place / 256][place % 256] = before << 8 ^ tables[0][(before >> 24) as usize];
            place += 1;
        }
        tables
    };
    let (eights, rest) = bytes.as_chunks::<8>();
    let mut sum = !0u32;
    for &eight in eights {
        let eight = (u64::from_be_bytes(eight) ^ u64::from(sum) << 32).to_be_bytes();
        sum = (0..8).fold(0, |sum, i| sum ^ TABLES[7 - i][usize::from(eight[i])]);
    }
    !rest.iter().fold(sum, |sum, &byte| {
        sum << 8 ^ TABLES[0][usize::from((sum >> 24) as u8 ^ byte)]
    })
}

/// Write the last byte of each rotation as the number of other bytes that were there since it was last, and return how
/// many symbols there can be. The number is one more, because 0 and 1 are the digits of runs.
fn to_symbols(block: &[u8], order: &[u32], is_used: &[bool; 256], symbols: &mut Vec<u16>) -> usize {
    // The bytes of the block, those that were there last first.
    let (mut latest, mut n) = ([0u8; 256], 0);
    for (byte, _) in is_used.iter().enumerate().filter(|(_, is_used)| **is_used) {
        latest[n] = byte as u8;
        n += 1;
    }
    symbols.clear();
    let mut run = 0usize;
    let end = |run: &mut usize, symbols: &mut Vec<u16>| {
        // The digits stand for 1 and 2 instead of 0 and 1, so there is one way to write each number.
        while *run > 0 {
            *run -= 1;
            symbols.push(RUNS[*run % 2]);
            *run /= 2;
        }
    };
    for &start in order {
        let byte = block[(start as usize).checked_sub(1).unwrap_or(block.len() - 1)];
        if byte == latest[0] {
            run += 1;
            continue;
        }
        end(&mut run, symbols);
        let sixteens = latest.as_chunks::<16>().0.iter();
        let before = 16
            * sixteens
                .take_while(|bytes| !bytes.iter().fold(false, |any, &other| any | (other == byte)))
                .count();
        let place = before
            + latest[before..]
                .iter()
                .position(|&other| other == byte)
                .expect("this byte is used");
        latest.copy_within(..place, 1);
        latest[0] = byte;
        symbols.push(place as u16 + 1);
    }
    end(&mut run, symbols);
    symbols.push(n as u16 + 1);
    n + 2
}

type Lengths = [u8; MOST];

/// Find up to six codes, and the best one of them for each group of symbols.
fn choose_codes(symbols: &[u16], alphabet: usize, chosen: &mut Vec<u8>) -> Vec<Lengths> {
    let n = match symbols.len() {
        0..200 => 2,
        200..600 => 3,
        600..1200 => 4,
        1200..2400 => 5,
        _ => 6,
    };
    let mut counts = [0u32; MOST];
    symbols.iter().for_each(|&symbol| counts[usize::from(symbol)] += 1);

    // At first each code is for neighbouring symbols, which make up the same part of the block.
    let mut prices = [[15u16; 8]; MOST];
    let mut next = prices[..alphabet].iter_mut().zip(counts);
    let mut rest = symbols.len() as u32;
    for code in 0..n {
        let (part, mut sum) = (rest / (n - code) as u32, 0);
        while (sum < part || code == n - 1)
            && let Some((prices, count)) = next.next()
        {
            prices[code] = 0;
            sum += count;
        }
        rest -= sum;
    }

    let mut codes = vec![[0; MOST]; n];
    for _ in 0..ROUNDS {
        chosen.clear();
        let mut counts = vec![[0u32; MOST]; n];
        for group in symbols.chunks(GROUP) {
            let mut sums = [0; 8];
            for &symbol in group {
                sums.iter_mut()
                    .zip(prices[usize::from(symbol)])
                    .for_each(|(sum, price)| *sum += price);
            }
            let best = (0..n).min_by_key(|&code| sums[code]).expect("there is more than one");
            chosen.push(best as u8);
            group.iter().for_each(|&symbol| counts[best][usize::from(symbol)] += 1);
        }
        for (code, counts) in counts.iter_mut().enumerate() {
            let counts = &mut counts[..alphabet];
            // Every symbol of the block needs a length in every code. Those that are much longer than their neighbours
            // take more bits to write.
            counts.iter_mut().for_each(|count| *count = (*count).max(1));
            find_lengths(counts, LONGEST, &mut codes[code]);
            prices
                .iter_mut()
                .zip(&codes[code])
                .for_each(|(prices, &length)| prices[code] = u16::from(length));
        }
    }
    codes
}

fn write_codes(codes: &[Lengths], chosen: &[u8], alphabet: usize, out: &mut Writer<'_>) {
    out.put(codes.len() as u32, 3);
    out.put(chosen.len() as u32, 15);
    // Again how many others were there since, as so many ones and a zero.
    let mut latest: [u8; CODES] = std::array::from_fn(|code| code as u8);
    for &code in chosen {
        let place = latest
            .iter()
            .position(|&other| other == code)
            .expect("there are no other codes");
        latest.copy_within(..place, 1);
        latest[0] = code;
        out.put((1 << (place + 1)) - 2, place as u32 + 1);
    }
    for lengths in codes {
        let mut length = lengths[0];
        out.put(length.into(), 5);
        for &next in &lengths[..alphabet] {
            while length != next {
                let is_longer = next > length;
                out.put(if is_longer { 0b10 } else { 0b11 }, 2);
                length = if is_longer { length + 1 } else { length - 1 };
            }
            out.put(0, 1);
        }
    }
}

/// The bits of each symbol, and how many these are. Those of the same length come one after the other, the shortest
/// first.
fn code(lengths: &[u8]) -> [(u32, u32); MOST] {
    let mut next = [0u32; LONGEST + 2];
    lengths.iter().for_each(|&length| next[usize::from(length) + 1] += 1);
    for length in 1..next.len() {
        next[length] = (next[length] + next[length - 1]) << 1;
    }
    let mut code = [(0, 0); MOST];
    for (code, &length) in code.iter_mut().zip(lengths) {
        let next = &mut next[usize::from(length)];
        *code = (*next, length.into());
        *next += 1;
    }
    code
}

/// Writes bits, the highest one of a byte first.
struct Writer<'a> {
    out: &'a mut Vec<u8>,
    /// The bits that wait are the lowest ones.
    word: u64,
    count: u32,
}

impl Writer<'_> {
    /// Add up to 32 bits.
    #[inline(always)]
    fn put(&mut self, bits: u32, count: u32) {
        self.word = self.word << count | u64::from(bits);
        self.count += count;
        if self.count >= 32 {
            self.count -= 32;
            self.out.extend(((self.word >> self.count) as u32).to_be_bytes());
        }
    }

    fn finish(self) {
        let rest = (self.word << (32 - self.count)) as u32;
        self.out.extend(&rest.to_be_bytes()[..self.count.div_ceil(8) as usize]);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_checksum_is_that_of_others() {
        assert_eq!(super::checksum(b"123456789"), 0xfc89_1918);
        assert_eq!(super::checksum(b""), 0);
    }
}
