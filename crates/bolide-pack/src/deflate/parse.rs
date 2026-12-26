//! Finds bytes that were there before.

use super::Counts;

const LONGEST: usize = 258;
const FARTHEST: usize = 1 << 15;
/// What a repeat takes at least, in 1/16 bit: the symbols of its length and of its distance.
const REPEAT: u32 = 9 * 16;
/// What a repeat from far away takes, in bits.
const WORTH: f32 = 19.0;
/// After this many bytes without a repeat, the next place to look at is one byte further away.
const PATIENCE: u32 = 6;

/// So many bytes as they are, and then so many that were there before at this distance.
#[derive(Clone, Copy)]
pub struct Repeat {
    pub literals: u32,
    pub length: u16,
    pub distance: u16,
}

impl Repeat {
    /// The symbol for a length: eight for the first eight lengths, and then four for each power of 2.
    #[inline(always)]
    pub fn length_symbol(self) -> usize {
        let bits = self.length_bits();
        let step = usize::from(self.length - 3) >> bits;
        match self.length {
            258 => 285,
            _ => 257 + 4 * bits as usize + step,
        }
    }

    #[inline(always)]
    pub fn length_bits(self) -> u32 {
        match self.length {
            258 => 0,
            length => (length - 3).checked_ilog2().unwrap_or(0).saturating_sub(2),
        }
    }

    #[inline(always)]
    pub fn length_extra(self) -> u64 {
        u64::from(self.length - 3) & ((1 << self.length_bits()) - 1)
    }

    /// The symbol for a distance: four for the first four distances, and then two for each power of 2.
    #[inline(always)]
    pub fn distance_symbol(self) -> usize {
        let bits = self.distance_bits();
        2 * bits as usize + (usize::from(self.distance - 1) >> bits)
    }

    #[inline(always)]
    pub fn distance_bits(self) -> u32 {
        (self.distance - 1).checked_ilog2().unwrap_or(0).saturating_sub(1)
    }

    #[inline(always)]
    pub fn distance_extra(self) -> u64 {
        u64::from(self.distance - 1) & ((1 << self.distance_bits()) - 1)
    }

    pub fn extra_bits(self) -> u32 {
        self.length_bits() + self.distance_bits()
    }
}

/// The binary logarithm of a number, and something finite for 0. It is off by less than 1/100.
#[inline(always)]
fn logarithm(number: u32) -> f32 {
    // The bits of a float are its exponent and then how far it is on the way to the next power of 2, which is almost
    // the logarithm. A square has most of the rest.
    let bits = (number as f32).to_bits();
    let part = f32::from_bits(bits & 0x7f_ffff | 1f32.to_bits()) - 1.0;
    bits as f32 / (1 << 23) as f32 - 127.0 + 0.344 * part * (1.0 - part)
}

/// About how many bits bytes take with the best code, when each value is there so often.
pub fn bits(counts: &Counts) -> f32 {
    let (mut sums, mut all) = ([0.0; 8], 0);
    for counts in counts.as_chunks::<8>().0 {
        for (sum, &count) in sums.iter_mut().zip(counts) {
            *sum += count as f32 * logarithm(count);
        }
        all += counts.iter().sum::<u32>();
    }
    all as f32 * logarithm(all) - sums.iter().sum::<f32>()
}

/// The bits that a byte of each value takes, in 1/16.
fn prices(counts: &Counts) -> [u8; 256] {
    let all = logarithm(counts.iter().sum());
    counts.map(|count| (16.0 * (all - logarithm(count))).clamp(16.0, 240.0) as u8)
}

/// Remembers where four bytes were last.
#[derive(Default)]
pub struct Parser {
    /// Places in the data, plus `base`. Those in the data before are farther away than its first byte, and so nobody has
    /// to remove them. Even a place that means nothing does no harm, because the bytes are compared.
    last: Vec<u32>,
    base: u32,
    next_base: u32,
    /// The highest bits of a product are the place in the table. So many others are not.
    shift: u32,
}

/// The next eight bytes as a number.
#[inline(always)]
fn eight(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

/// How many bytes are the same from two places on, up to the end.
#[inline(always)]
fn same(bytes: &[u8], old: usize, new: usize, end: usize) -> usize {
    let (now, before) = (&bytes[new..end], &bytes[old..]);
    let (eights, rest) = now.as_chunks::<8>();
    let mut length = 0;
    for (now, before) in eights.iter().zip(before.as_chunks::<8>().0) {
        let other = u64::from_le_bytes(*now) ^ u64::from_le_bytes(*before);
        if other != 0 {
            return length + other.trailing_zeros() as usize / 8;
        }
        length += 8;
    }
    length
        + rest
            .iter()
            .zip(&before[length..])
            .take_while(|(now, before)| now == before)
            .count()
}

impl Parser {
    /// Get ready for so many bytes.
    pub fn begin(&mut self, bytes: usize) {
        const MOST: u32 = 15;
        self.last.resize(1 << MOST, 0);
        self.base = self.next_base;
        self.next_base = self.base.wrapping_add(bytes as u32);
        // A small table for a few bytes stays where the processor reads fastest.
        self.shift = 64 - (bytes.max(1).ilog2() + 1).clamp(9, MOST);
    }

    /// Remember a place, and return how far away the last one is where `word` was, or another one with the same slot.
    #[inline(always)]
    fn visit(&mut self, word: u64, at: usize) -> usize {
        let slot = word.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift;
        let place = self.base.wrapping_add(at as u32);
        place.wrapping_sub(std::mem::replace(&mut self.last[slot as usize], place)) as usize
    }

    /// Find the repeats that make the bytes from `from` to `to` shorter, and return where the last one ends.
    pub fn repeats(&mut self, bytes: &[u8], from: usize, to: usize, counts: &Counts, out: &mut Vec<Repeat>) -> usize {
        let prices = prices(counts);
        // Look for as many bytes as a repeat from far away has to have to be worth it.
        let mean = (bits(counts) / (to - from) as f32).max(1.0);
        let least = (WORTH / mean).ceil().clamp(4.0, 6.0) as u32;
        let others = 64 - 8 * least;
        let (mut at, mut done) = (from, from);
        while at + 8 <= to {
            let word = eight(bytes, at);
            let distance = self.visit(word << others, at);
            let old = at.checked_sub(distance).filter(|_| (1..=FARTHEST).contains(&distance));
            if let Some(old) = old
                && let other = word ^ eight(bytes, old)
                && other << others == 0
            {
                let mut length = match other {
                    0 => 8 + same(bytes, old + 8, at + 8, to.min(at + LONGEST)),
                    _ => other.trailing_zeros() as usize / 8,
                };
                // It may begin before this place, when some places were not looked at.
                let mut start = at;
                while start > done
                    && old > at - start
                    && length < LONGEST
                    && bytes[start - 1] == bytes[old - (at - start) - 1]
                {
                    (start, length) = (start - 1, length + 1);
                }
                let (literals, end) = ((start - done) as u32, start + length);
                let repeat = Repeat {
                    literals,
                    length: length as u16,
                    distance: distance as u16,
                };
                let price = |&byte: &u8| u32::from(prices[usize::from(byte)]);
                let price: u32 = bytes[start..start + length.min(32)].iter().map(price).sum();
                if price > REPEAT + 16 * repeat.distance_bits() {
                    out.push(repeat);
                    // Remember some places inside of it too.
                    for at in [at + 1, end - 2] {
                        if at + 8 <= bytes.len() {
                            self.visit(eight(bytes, at) << others, at);
                        }
                    }
                    (at, done) = (end, end);
                    continue;
                }
            }
            at += 1 + ((at - done) >> PATIENCE);
        }
        done
    }
}
