//! Codes in which a symbol takes fewer bits the more often it is there.

use crate::Writer;

/// Symbols for bytes, for the end of a block, and for the lengths of repeats.
pub const LITERALS: usize = 286;
/// Symbols for the distances of repeats.
pub const DISTANCES: usize = 30;
/// Symbols for the lengths of the codes of others.
const LENGTHS: usize = 19;
/// The order in which a block has the lengths of the codes of those.
const ORDER: [usize; LENGTHS] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
/// The fixed code of DEFLATE has two more symbols, which nobody may use.
const MOST: usize = 288;

/// The bits of each symbol, the first one lowest, and above bit 16 how many these are.
pub struct Code([u32; MOST]);

impl Code {
    /// The best code for symbols that are there so often, with no more than `most` bits for any of them.
    pub fn new<const N: usize>(counts: &[u32; N], most: usize) -> Code {
        let mut lengths = [0; MOST];
        find_lengths(counts, most, &mut lengths);
        Code::from_lengths(&lengths)
    }

    pub fn fixed_literals() -> &'static Code {
        static CODE: std::sync::LazyLock<Code> = std::sync::LazyLock::new(|| {
            let length = |symbol| match symbol {
                0..144 => 8,
                144..256 => 9,
                256..280 => 7,
                _ => 8,
            };
            Code::from_lengths(&std::array::from_fn(length))
        });
        &CODE
    }

    pub fn fixed_distances() -> &'static Code {
        static CODE: std::sync::LazyLock<Code> = std::sync::LazyLock::new(|| {
            Code::from_lengths(&std::array::from_fn(|symbol| if symbol < 32 { 5 } else { 0 }))
        });
        &CODE
    }

    /// Symbols of the same length have consecutive codes, and shorter ones come first.
    fn from_lengths(lengths: &[u8; MOST]) -> Code {
        let mut next = [0u32; 17];
        lengths.iter().for_each(|&length| next[usize::from(length) + 1] += 1);
        next[1] = 0;
        for length in 1..17 {
            next[length] = (next[length] + next[length - 1]) << 1;
        }
        let mut code = [0; MOST];
        for (code, &length) in code.iter_mut().zip(lengths) {
            if length > 0 {
                let next = &mut next[usize::from(length)];
                *code = (*next << (32 - u32::from(length))).reverse_bits() | u32::from(length) << 16;
                *next += 1;
            }
        }
        Code(code)
    }

    #[inline(always)]
    pub fn symbol(&self, symbol: usize) -> (u64, u32) {
        let code = self.0[symbol];
        (u64::from(code & 0xffff), code >> 16)
    }

    #[inline(always)]
    pub fn byte(&self, byte: u8) -> (u64, u32) {
        self.symbol(usize::from(byte))
    }

    fn length(&self, symbol: usize) -> u8 {
        (self.0[symbol] >> 16) as u8
    }

    /// How many bits symbols take that are there so often.
    pub fn bits(&self, counts: &[u32]) -> u64 {
        let bits = |(code, count): (&u32, &u32)| u64::from(code >> 16) * u64::from(*count);
        self.0.iter().zip(counts).map(bits).sum()
    }
}

/// Find the lengths of the codes for symbols that are there so often.
fn find_lengths(counts: &[u32], most: usize, lengths: &mut [u8; MOST]) {
    let (mut used, mut n) = ([(0, 0); MOST], 0);
    for (symbol, &count) in counts.iter().enumerate() {
        used[n] = (count, symbol as u16);
        n += usize::from(count > 0);
    }
    if n < 2 {
        // Some programs do not accept a code of less than two symbols.
        let one = if n == 1 { usize::from(used[0].1) } else { 1 };
        (lengths[one], lengths[usize::from(one == 0)]) = (1, 1);
        return;
    }
    let used = &mut used[..n];
    used.sort_unstable();

    // Join the two rarest ones again and again. What was joined comes in the order of its counts as well, so the
    // rarest ones are always the next symbol or the next node. A node only has to know the one above it.
    let (mut weights, mut above) = ([u32::MAX; MOST], [0u16; MOST]);
    let (mut symbol, mut node) = (0, 0);
    for new in 0..n - 1 {
        let mut weight = 0;
        for _ in 0..2 {
            let count = used.get(symbol).map_or(u32::MAX, |one| one.0);
            if count <= weights[node] {
                weight += count;
                symbol += 1;
            } else {
                weight += weights[node];
                above[node] = new as u16;
                node += 1;
            }
        }
        weights[new] = weight;
    }

    // Take each node, from the root down, off the leaves of its depth, and put two leaves one step deeper. When that
    // is too deep, a leaf from further up goes down instead.
    let (mut depths, mut leaves) = ([0u8; MOST], [0usize; 17]);
    leaves[1] = 2;
    for node in (0..n - 2).rev() {
        let mut depth = depths[usize::from(above[node])] + 1;
        depths[node] = depth;
        if usize::from(depth) >= most {
            depth = most as u8 - 1;
            while leaves[usize::from(depth)] == 0 {
                depth -= 1;
            }
        }
        leaves[usize::from(depth)] -= 1;
        leaves[usize::from(depth) + 1] += 2;
    }
    let mut used = used.iter();
    for depth in (1..=most).rev() {
        for &(_, symbol) in used.by_ref().take(leaves[depth]) {
            lengths[usize::from(symbol)] = depth as u8;
        }
    }
}

/// The lengths of the codes of a block as it has them: packed with a code of their own.
pub struct Header {
    /// Symbols, and what 16, 17 and 18 have behind them.
    symbols: [(u8, u8); LITERALS + DISTANCES],
    count: usize,
    literals: usize,
    distances: usize,
    /// So many of the [`ORDER`] are there.
    lengths: usize,
    code: Code,
    bits: u64,
}

/// How many bits follow a symbol.
fn extra(symbol: u8) -> u32 {
    match symbol {
        16 => 2,
        17 => 3,
        18 => 7,
        _ => 0,
    }
}

impl Header {
    pub fn new(literals: &Code, distances: &Code) -> Header {
        let used = |code: &Code, least: usize, most: usize| {
            (least..most)
                .rev()
                .find(|&symbol| code.length(symbol) > 0)
                .map_or(least, |last| last + 1)
        };
        let (literal_count, distance_count) = (used(literals, 257, LITERALS), used(distances, 1, DISTANCES));
        let mut lengths = [0; LITERALS + DISTANCES];
        (0..literal_count).for_each(|symbol| lengths[symbol] = literals.length(symbol));
        (0..distance_count).for_each(|symbol| lengths[literal_count + symbol] = distances.length(symbol));

        let (mut symbols, mut count, mut counts) = ([(0, 0); LITERALS + DISTANCES], 0, [0; LENGTHS]);
        let mut rest = &lengths[..literal_count + distance_count];
        while let Some(&length) = rest.first() {
            let run = rest.iter().take(138).take_while(|&&other| other == length).count();
            let (symbol, more, taken) = match (length, run) {
                (0, 11..) => (18, run - 11, run),
                (0, 3..) => (17, run - 3, run),
                // This repeats the length before, so that one has to be there first.
                (1.., 4..) => {
                    symbols[count] = (length, 0);
                    counts[usize::from(length)] += 1;
                    count += 1;
                    let taken = (run - 1).min(6);
                    (16, taken - 3, taken + 1)
                }
                _ => (length, 0, 1),
            };
            symbols[count] = (symbol, more as u8);
            counts[usize::from(symbol)] += 1;
            count += 1;
            rest = &rest[taken..];
        }
        let code = Code::new::<LENGTHS>(&counts, 7);
        let lengths = ORDER
            .iter()
            .rposition(|&symbol| code.length(symbol) > 0)
            .map_or(4, |last| (last + 1).max(4));
        let extra: u64 = (16..19)
            .map(|symbol| u64::from(extra(symbol)) * u64::from(counts[usize::from(symbol)]))
            .sum();
        let bits = 3 + 14 + 3 * lengths as u64 + code.bits(&counts) + extra;
        Header {
            symbols,
            count,
            literals: literal_count,
            distances: distance_count,
            lengths,
            code,
            bits,
        }
    }

    pub fn bits(&self) -> u64 {
        self.bits
    }

    pub fn write(&self, out: &mut Writer<'_>) {
        out.put((self.literals - 257) as u64, 5);
        out.put((self.distances - 1) as u64, 5);
        out.put((self.lengths - 4) as u64, 4);
        out.flush();
        for &symbol in &ORDER[..self.lengths] {
            out.put(u64::from(self.code.length(symbol)), 3);
            out.flush();
        }
        for &(symbol, more) in &self.symbols[..self.count] {
            let (bits, count) = self.code.byte(symbol);
            out.put(bits, count);
            out.put(u64::from(more), extra(symbol));
            out.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All codes of a complete code together use up all sequences of bits.
    fn is_complete(lengths: &[u8]) -> bool {
        lengths
            .iter()
            .filter(|&&length| length > 0)
            .map(|&length| 1u32 << (15 - length))
            .sum::<u32>()
            == 1 << 15
    }

    #[test]
    fn codes_are_complete_and_no_longer_than_allowed() {
        let mut fibonacci = [0u32; 30];
        (fibonacci[0], fibonacci[1]) = (1, 1);
        (2..30).for_each(|i| fibonacci[i] = fibonacci[i - 1] + fibonacci[i - 2]);
        for most in [5, 7, 15] {
            let mut lengths = [0; MOST];
            find_lengths(&fibonacci, most, &mut lengths);
            assert!(is_complete(&lengths) && lengths.iter().all(|&length| usize::from(length) <= most));
            assert!(
                lengths[..30].is_sorted_by(|a, b| a >= b),
                "what is there more often is shorter"
            );
        }
        for counts in [&[0u32, 0, 0][..], &[5, 0, 0], &[0, 5, 0], &[1, 1, 0]] {
            let mut lengths = [0; MOST];
            find_lengths(counts, 15, &mut lengths);
            assert!(is_complete(&lengths), "{counts:?}");
        }
    }

    #[test]
    fn a_code_takes_as_few_bits_as_any() {
        // From the definition: join the two rarest, and count how often each count is taken into a sum.
        let best = |counts: &[u32]| {
            let mut all: Vec<u32> = counts.iter().copied().filter(|&count| count > 0).collect();
            let mut bits = 0;
            while all.len() > 1 {
                all.sort_unstable_by(|a, b| b.cmp(a));
                let sum = all.pop().unwrap() + all.pop().unwrap();
                bits += u64::from(sum);
                all.push(sum);
            }
            bits
        };
        let mut state = 1u32;
        for n in 2..60 {
            let counts: [u32; 60] = std::array::from_fn(|i| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                if i < n { state >> 16 & 63 } else { 0 }
            });
            if counts.iter().filter(|&&count| count > 0).count() > 1 {
                assert_eq!(Code::new(&counts, 15).bits(&counts), best(&counts));
            }
        }
    }
}
