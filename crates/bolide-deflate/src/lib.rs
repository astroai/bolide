//! Packs bytes with DEFLATE (RFC 1951), which gzip, zlib and with them FITS and HDF5 hold.
//!
//! It is made for numbers from measurements, in blocks of some KB up to many MB. These are mostly noise in their lower
//! bytes, and zlib spends most of its time on repeats that save nothing there. This looks at how often each byte value
//! is there first. That tells how many bits a byte takes without any repeat, and where the bytes change so much that a
//! new code pays. Then a repeat is only used if it takes fewer bits than its bytes do. The result is smaller than that
//! of level 1 of zlib for most data, and there is no level to choose.
mod huffman;
mod parse;

use huffman::{Code, DISTANCES, Header, LITERALS};
use parse::{Parser, Repeat};

/// Bytes of which a block of the stream has at least so many, unless it is the last one.
const PART: usize = 2048;
/// The most bytes of a block. Repeats that are used in it have to fit into memory that the processor reads fast.
const BLOCK: usize = 1 << 16;
/// A stored block, whose bytes are there as they are, has no more than this.
const MOST_STORED: usize = 65_535;

/// Packs one piece of data after the other, in the same memory.
#[derive(Default)]
pub struct Deflate {
    parser: Parser,
    repeats: Vec<Repeat>,
}

impl Deflate {
    /// The room that is always enough for so many bytes.
    pub fn most(bytes: usize) -> usize {
        // Stored blocks take 5 bytes more for each PART at the worst. The last bits are written as a whole word.
        bytes + 5 * (bytes / PART + 1) + 16
    }

    /// Write a whole stream to `out`, which has room for [`Deflate::most`] bytes, and return its size.
    pub fn pack(&mut self, bytes: &[u8], out: &mut [u8]) -> usize {
        assert!(
            out.len() >= Deflate::most(bytes.len()),
            "too little room for a DEFLATE stream"
        );
        self.parser.begin(bytes.len());
        let mut out = Writer {
            out,
            at: 0,
            word: 0,
            count: 0,
        };
        let mut from = 0;
        loop {
            let (counts, to) = block(bytes, from);
            self.block(bytes, from, to, &counts, &mut out);
            from = to;
            if from == bytes.len() {
                return out.finish();
            }
        }
    }

    /// Write the bytes of one block in the way that takes the fewest bits.
    fn block(&mut self, bytes: &[u8], from: usize, to: usize, counts: &Counts, out: &mut Writer<'_>) {
        let is_last = to == bytes.len();
        self.repeats.clear();
        let end = self.parser.repeats(bytes, from, to, counts, &mut self.repeats);
        let (literals, distances) = symbols(&bytes[from..to], counts, &self.repeats, end - from);
        let extra: u64 = self.repeats.iter().map(|repeat| u64::from(repeat.extra_bits())).sum();

        let codes = (
            Code::new::<LITERALS>(&literals, 15),
            Code::new::<DISTANCES>(&distances, 15),
        );
        let header = Header::new(&codes.0, &codes.1);
        let own = header.bits() + codes.0.bits(&literals) + codes.1.bits(&distances) + extra;
        let fixed = (Code::fixed_literals(), Code::fixed_distances());
        let common = fixed.0.bits(&literals) + fixed.1.bits(&distances) + extra;
        let stored = 8 * (to - from) as u64 + 32 + 7;
        if stored <= own.min(common) {
            return out.stored(&bytes[from..to], is_last);
        }
        let is_own = own < common;
        out.put(u64::from(is_last) | if is_own { 2 << 1 } else { 1 << 1 }, 3);
        out.flush();
        let (literals, distances) = if is_own {
            (&codes.0, &codes.1)
        } else {
            (fixed.0, fixed.1)
        };
        if is_own {
            header.write(out);
        }
        out.repeats(&bytes[from..to], &self.repeats, literals, distances);
    }
}

/// How often each byte value is there.
type Counts = [u32; 256];

/// How often each value is in some bytes.
fn count(bytes: &[u8]) -> Counts {
    // The same value often comes several times in a row. Then a processor waits for the last count to be written, unless
    // the next one is somewhere else.
    let mut counts = [[0u32; 256]; 4];
    let (words, rest) = bytes.as_chunks::<4>();
    for word in words {
        for (counts, &byte) in counts.iter_mut().zip(word) {
            counts[usize::from(byte)] += 1;
        }
    }
    for &byte in rest {
        counts[0][usize::from(byte)] += 1;
    }
    let [mut all, others @ ..] = counts;
    for others in others {
        all.iter_mut().zip(others).for_each(|(count, more)| *count += more);
    }
    all
}

/// Where the block that begins at `from` ends, and how often each value is in it. It goes on for as long as the bytes
/// that follow take fewer bits with the same code than with one of their own.
fn block(bytes: &[u8], from: usize) -> (Counts, usize) {
    // A part that is less than half full belongs to the one before.
    let end = |from: usize| {
        if bytes.len() - from < PART + PART / 2 {
            bytes.len()
        } else {
            from + PART
        }
    };
    let mut to = end(from);
    let mut counts = count(&bytes[from..to]);
    let mut alone = parse::bits(&counts);
    while to < bytes.len() && to - from < BLOCK {
        let next = end(to);
        let more = count(&bytes[to..next]);
        let mut both = counts;
        both.iter_mut().zip(more).for_each(|(count, more)| *count += more);
        let together = parse::bits(&both);
        let values = more.iter().filter(|&&count| count > 0).count();
        if together > alone + parse::bits(&more) + 100.0 + 3.0 * values as f32 {
            break;
        }
        (counts, alone, to) = (both, together, next);
    }
    (counts, to)
}

/// How often each symbol of the two codes is needed. `covered` says how many bytes come before the end of the last
/// repeat.
fn symbols(bytes: &[u8], counts: &Counts, repeats: &[Repeat], covered: usize) -> ([u32; LITERALS], [u32; DISTANCES]) {
    let (mut literals, mut distances) = ([0; LITERALS], [0; DISTANCES]);
    let repeated: usize = repeats.iter().map(|repeat| usize::from(repeat.length)).sum();
    // Count the bytes that are in repeats or those that are not, whichever are fewer.
    let adds = repeated > covered / 2;
    if adds {
        bytes[covered..]
            .iter()
            .for_each(|&byte| literals[usize::from(byte)] += 1);
    } else {
        literals[..256].copy_from_slice(counts);
    }
    let mut at = 0;
    for repeat in repeats {
        let (before, rest) = bytes[at..].split_at(repeat.literals as usize);
        if adds {
            before.iter().for_each(|&byte| literals[usize::from(byte)] += 1);
        } else {
            let same = &rest[..usize::from(repeat.length)];
            same.iter().for_each(|&byte| literals[usize::from(byte)] -= 1);
        }
        literals[repeat.length_symbol()] += 1;
        distances[repeat.distance_symbol()] += 1;
        at += repeat.literals as usize + usize::from(repeat.length);
    }
    literals[256] = 1;
    (literals, distances)
}

/// Writes bits, the lowest one of a byte first.
struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
    word: u64,
    /// So many bits of `word` are waiting.
    count: u32,
}

impl Writer<'_> {
    /// Add up to 57 bits after a [`Writer::flush`].
    #[inline(always)]
    fn put(&mut self, bits: u64, count: u32) {
        self.word |= bits << self.count;
        self.count += count;
    }

    /// Write all whole bytes, so that at most 7 bits wait.
    #[inline(always)]
    fn flush(&mut self) {
        self.out[self.at..self.at + 8].copy_from_slice(&self.word.to_le_bytes());
        self.at += self.count as usize / 8;
        self.word >>= self.count & 56;
        self.count &= 7;
    }

    fn finish(mut self) -> usize {
        self.flush();
        self.at + usize::from(self.count > 0)
    }

    /// Write bytes as they are.
    fn stored(&mut self, bytes: &[u8], is_last: bool) {
        let pieces = bytes.len().div_ceil(MOST_STORED).max(1);
        for piece in 0..pieces {
            let bytes = &bytes[piece * MOST_STORED..bytes.len().min((piece + 1) * MOST_STORED)];
            self.put(u64::from(is_last && piece + 1 == pieces), 3);
            self.count = self.count.next_multiple_of(8);
            self.flush();
            let size = bytes.len() as u64;
            self.put(size | (size ^ 0xffff) << 16, 32);
            self.flush();
            self.out[self.at..self.at + bytes.len()].copy_from_slice(bytes);
            self.at += bytes.len();
        }
    }

    /// Write the bytes of a block: those before each repeat, the repeat, and what comes behind the last one.
    fn repeats(&mut self, bytes: &[u8], repeats: &[Repeat], literals: &Code, distances: &Code) {
        let mut at = 0;
        for repeat in repeats {
            let end = at + repeat.literals as usize;
            self.literals(&bytes[at..end], literals);
            let (bits, count) = literals.symbol(repeat.length_symbol());
            self.put(bits, count);
            self.put(repeat.length_extra(), repeat.length_bits());
            let (bits, count) = distances.symbol(repeat.distance_symbol());
            self.put(bits, count);
            self.put(repeat.distance_extra(), repeat.distance_bits());
            self.flush();
            at = end + usize::from(repeat.length);
        }
        self.literals(&bytes[at..], literals);
        let (bits, count) = literals.symbol(256);
        self.put(bits, count);
        self.flush();
    }

    #[inline(always)]
    fn literals(&mut self, bytes: &[u8], code: &Code) {
        // No symbol has more than 15 bits, so there is room for three.
        let (threes, rest) = bytes.as_chunks::<3>();
        for three in threes {
            for &byte in three {
                let (bits, count) = code.byte(byte);
                self.put(bits, count);
            }
            self.flush();
        }
        for &byte in rest {
            let (bits, count) = code.byte(byte);
            self.put(bits, count);
        }
        self.flush();
    }
}
