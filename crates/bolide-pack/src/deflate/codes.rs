//! The codes of a DEFLATE stream. A block gives the length of the code of each symbol, and all else follows from that:
//! shorter codes come before longer ones, and codes of the same length are in the order of their symbols.

use super::Trouble::{self, Cut, Invalid};
use super::unpack::{Found, What};
use super::{CODE_ORDER, FIXED_CODES, LENGTHS, MOST_BITS};

/// Literals and lengths, with two that no block uses.
pub const SYMBOLS: usize = 288;
/// The same for distances.
pub const DISTANCES: usize = 32;

/// The stream as a row of bits, from the lowest one of each byte on.
#[derive(Clone, Copy)]
pub struct Bits<'a> {
    pub stream: &'a [u8],
    /// The next byte that is not `ahead` yet.
    pub next: usize,
    /// The next `n` bits. Those above them are zeros, or the ones that follow.
    pub ahead: u64,
    pub n: u32,
}

impl<'a> Bits<'a> {
    pub fn new(stream: &'a [u8]) -> Self {
        Bits {
            stream,
            next: 0,
            ahead: 0,
            n: 0,
        }
    }

    /// Have at least 56 bits ahead, or all that there are.
    #[inline(always)]
    pub fn refill(&mut self) {
        if let Some(bytes) = self.stream.get(self.next..).and_then(<[u8]>::first_chunk) {
            self.ahead |= u64::from_le_bytes(*bytes) << self.n;
            self.next += (63 - self.n as usize) / 8;
            self.n |= 56;
        } else {
            while self.n < 56 && self.next < self.stream.len() {
                self.ahead |= u64::from(self.stream[self.next]) << self.n;
                self.next += 1;
                self.n += 8;
            }
        }
    }

    #[inline(always)]
    pub fn drop(&mut self, n: u32) -> Result<(), Trouble> {
        self.n = self.n.checked_sub(n).ok_or(Cut)?;
        self.ahead >>= n;
        Ok(())
    }

    /// The next bits as a number.
    #[inline(always)]
    pub fn take(&mut self, n: u32) -> Result<usize, Trouble> {
        let bits = self.ahead as usize & ((1 << n) - 1);
        self.drop(n)?;
        Ok(bits)
    }

    /// Go to the start of a byte, and return its place.
    pub fn finish_byte(&mut self) -> usize {
        self.next -= self.n as usize / 8;
        (self.ahead, self.n) = (0, 0);
        self.next
    }

    /// The number of the next bit.
    pub fn at(&self) -> usize {
        8 * self.next - self.n as usize
    }

    /// Go on at this bit, which the stream has.
    pub fn go_to(&mut self, at: usize) {
        (self.next, self.ahead, self.n) = (at / 8, 0, 0);
        self.refill();
        self.ahead >>= at % 8;
        self.n -= (at % 8) as u32;
    }
}

/// The codes of a block.
pub struct BlockCodes {
    pub symbols: Codes<SYMBOLS>,
    pub distances: Codes<DISTANCES>,
    /// The code for the lengths of the others.
    lengths: Codes<19>,
    /// How long the code of each symbol is, but only for those that have one.
    pub length_of: [u8; SYMBOLS],
    is_fixed: bool,
}

impl BlockCodes {
    pub const NONE: Self = BlockCodes {
        symbols: Codes::NONE,
        distances: Codes::NONE,
        lengths: Codes::NONE,
        length_of: [0; SYMBOLS],
        is_fixed: false,
    };

    /// Take the codes of a block that does not give any. Returns whether there were others before.
    pub fn fix(&mut self) -> bool {
        if self.is_fixed {
            return false;
        }
        self.symbols.clear();
        self.distances.clear();
        self.length_of = FIXED_CODES;
        for (symbol, &length) in FIXED_CODES.iter().enumerate() {
            self.symbols.add(symbol, length);
        }
        for distance in 0..DISTANCES {
            self.distances.add(distance, 5);
        }
        self.is_fixed = true;
        true
    }

    /// Read how long the codes of a block are. These numbers have a code of their own.
    #[inline(always)]
    pub fn read(&mut self, stream: &mut Bits) -> Result<(), Trouble> {
        const ROOT: usize = 7;
        self.is_fixed = false;
        // The compiler can keep a copy in registers.
        let mut bits = *stream;
        let (symbols, distances) = (257 + bits.take(5)?, 1 + bits.take(5)?);
        let lengths = 4 + bits.take(4)?;
        if symbols > 286 || distances > 30 {
            return Err(Invalid);
        }
        let mut length_of = [0; 19];
        for order in CODE_ORDER[..lengths].chunks(16) {
            bits.refill();
            for &i in order {
                length_of[i] = bits.take(3)? as u8;
            }
        }
        let code = &mut self.lengths;
        code.clear();
        for (symbol, &length) in length_of.iter().enumerate() {
            code.add(symbol, length);
        }
        // As in zlib, all lengths are 0 without a code, which is an error only once they are read.
        if !(code.is_complete()? || code.is_empty()) {
            return Err(Invalid);
        }
        let mut table = [0_u16; 1 << ROOT];
        let entry = |symbol: usize, bits: usize| (symbol << 8 | bits) as u16;
        code.fill(&mut table, ROOT, 0, 1, entry, |_, _, _| 0);

        self.symbols.clear();
        self.distances.clear();
        self.length_of[256] = 0;
        let (mut i, mut last) = (0, 0);
        while i < symbols + distances {
            bits.refill();
            let entry = table[bits.ahead as usize % (1 << ROOT)];
            bits.drop(u32::from(entry & 63))?;
            let mut times = 1;
            match entry >> 8 {
                16 => times = 3 + bits.take(2)?,
                17 => (last, times) = (0, 3 + bits.take(3)?),
                18 => (last, times) = (0, 11 + bits.take(7)?),
                length => last = length as u8,
            }
            let next = i + times;
            // At the start there is nothing that could come again.
            if next > symbols + distances || (i == 0 && entry >> 8 == 16) {
                return Err(Invalid);
            }
            if last > 0 {
                for i in i..next {
                    if i < symbols {
                        self.length_of[i] = last;
                        self.symbols.add(i, last);
                    } else {
                        self.distances.add(i - symbols, last);
                    }
                }
            }
            i = next;
        }
        *stream = bits;
        // The end of a block needs a code. zlib takes a code that leaves bits without a meaning only when it is the only
        // one and has one bit, and a block without matches needs no code for distances.
        let (symbols, distances) = (&self.symbols, &self.distances);
        let (symbols_are_complete, distances_are_complete) = (symbols.is_complete()?, distances.is_complete()?);
        let are_right = self.length_of[256] > 0
            && (symbols_are_complete || symbols.has_one_bit())
            && (distances_are_complete || distances.has_one_bit() || distances.is_empty());
        if are_right { Ok(()) } else { Err(Invalid) }
    }

    /// How many of 2^15 symbols are matches, going by the lengths of their codes.
    #[inline(always)]
    pub fn matches(&self) -> u32 {
        let count = |bits| {
            // They come last among the codes of one length.
            let lengths = self.symbols.of(bits).iter().rev().take_while(|&&symbol| symbol > 256);
            (lengths.count() as u32) << (MOST_BITS - bits)
        };
        (1..=MOST_BITS).map(count).sum()
    }

    /// What comes next when a symbol does. This looks at one bit after the other, but needs no table.
    #[inline(always)]
    pub fn symbol(&self, ahead: u64) -> Found {
        let Some((symbol, code)) = self.symbols.next(ahead) else {
            return Found::NOTHING;
        };
        let (what, (base, extra)) = match symbol {
            0..256 => (What::Literal, (symbol as u16, 0)),
            256 => (What::End, (0, 0)),
            _ => match LENGTHS.get(symbol - 257) {
                Some(&length) => (What::Number, length),
                None => (What::Nothing, (0, 0)),
            },
        };
        Found::new(what, ahead, code, base, extra)
    }

    /// The same behind a length.
    #[inline(always)]
    pub fn distance(&self, ahead: u64) -> Found {
        match self.distances.next(ahead) {
            Some((distance, code)) if let Some(&(base, extra)) = super::DISTANCES.get(distance) => {
                Found::new(What::Number, ahead, code, base, extra)
            }
            Some((_, code)) => Found::new(What::Nothing, ahead, code, 0, 0),
            None => Found::NOTHING,
        }
    }
}

/// A code: for each length the symbols whose codes have it, in rising order.
pub struct Codes<const N: usize> {
    count: [u16; MOST_BITS + 1],
    symbols: [[u16; N]; MOST_BITS + 1],
}

impl<const N: usize> Codes<N> {
    const NONE: Self = Codes {
        count: [0; MOST_BITS + 1],
        symbols: [[0; N]; MOST_BITS + 1],
    };

    fn clear(&mut self) {
        self.count = [0; MOST_BITS + 1];
    }

    /// Add a symbol, which comes after those that are there. With a length of 0 it has no code, and nobody looks.
    #[inline(always)]
    fn add(&mut self, symbol: usize, length: u8) {
        let length = usize::from(length) % (MOST_BITS + 1);
        let count = &mut self.count[length];
        self.symbols[length][usize::from(*count)] = symbol as u16;
        *count += 1;
    }

    /// The symbols whose codes have so many bits.
    #[inline(always)]
    pub fn of(&self, bits: usize) -> &[u16] {
        &self.symbols[bits][..self.count[bits].into()]
    }

    /// How many bits the longest code has.
    pub fn longest(&self) -> usize {
        self.count.iter().rposition(|&count| count > 0).unwrap_or(0)
    }

    /// The symbol that comes next, and how many bits its code has.
    #[inline(always)]
    fn next(&self, ahead: u64) -> Option<(usize, usize)> {
        let (mut code, mut first) = (0, 0);
        for bits in 1..=MOST_BITS {
            code |= (ahead >> (bits - 1)) as usize & 1;
            let count = usize::from(self.count[bits]);
            if code - first < count {
                return Some((self.symbols[bits][code - first].into(), bits));
            }
            (first, code) = (2 * (first + count), 2 * code);
        }
        None
    }

    /// Whether every row of bits means something. It is an error when some mean two things.
    fn is_complete(&self) -> Result<bool, Trouble> {
        let used = (1..=MOST_BITS).fold(0, |used, bits| {
            used + (u32::from(self.count[bits]) << (MOST_BITS - bits))
        });
        if used > 1 << MOST_BITS {
            return Err(Invalid);
        }
        Ok(used == 1 << MOST_BITS)
    }

    fn is_empty(&self) -> bool {
        self.count[1..] == [0; MOST_BITS]
    }

    /// Whether there is only one code, with one bit.
    pub fn has_one_bit(&self) -> bool {
        self.count[1] == 1 && self.count[2..] == [0; MOST_BITS - 1]
    }

    /// Make a table that says for each `root` bits which symbol comes next, and behind it and `gap` more entries those
    /// for longer codes. `entry` is what it holds for a symbol and the number of its bits, `second` for the place of
    /// another table and the number of bits that select an entry there, and `none` where no code begins like this.
    #[inline(always)]
    pub fn fill<E: Copy>(
        &self,
        table: &mut [E],
        root: usize,
        gap: usize,
        none: E,
        entry: impl Fn(usize, usize) -> E,
        second: impl FnMut(usize, usize, usize) -> E,
    ) {
        if self.fill_incomplete(table, root, none, &entry) {
            return;
        }
        let mut code = 0;
        for bits in 1..=root {
            double(table, bits);
            code *= 2;
            for &symbol in self.of(bits) {
                table[turned(code, bits)] = entry(symbol.into(), bits);
                code += 1;
            }
        }
        self.fill_second(table, root, gap, code, entry, second);
    }

    /// Fill the first table when there is no code or only one with one bit. Returns whether that is so.
    #[inline(always)]
    pub fn fill_incomplete<E: Copy>(
        &self,
        table: &mut [E],
        root: usize,
        none: E,
        entry: impl Fn(usize, usize) -> E,
    ) -> bool {
        let one = match self.of(1) {
            &[symbol] if self.has_one_bit() => entry(symbol.into(), 1),
            _ if self.is_empty() => none,
            _ => return false,
        };
        table[..1 << root].as_chunks_mut().0.fill([one, none]);
        true
    }

    /// The part of [`Codes::fill`] for the codes that are longer than `root`. `code` is the one behind the last one
    /// before.
    #[inline(always)]
    pub fn fill_second<E: Copy>(
        &self,
        table: &mut [E],
        root: usize,
        gap: usize,
        mut code: usize,
        entry: impl Fn(usize, usize) -> E,
        mut second: impl FnMut(usize, usize, usize) -> E,
    ) {
        let (mut first, mut start, mut end) = (usize::MAX, 0, (1 << root) + gap);
        for bits in root + 1..=MOST_BITS {
            let now = self.of(bits);
            code *= 2;
            for (i, &symbol) in now.iter().enumerate() {
                let turned = turned(code, bits);
                code += 1;
                if turned % (1 << root) != first {
                    // A new table, as wide as its longest code needs it.
                    first = turned % (1 << root);
                    let (mut width, mut codes) = (bits - root, now.len() - i);
                    while codes < 1 << width {
                        width += 1;
                        codes = 2 * codes + usize::from(self.count[root + width]);
                    }
                    (start, end) = (end, end + (1 << width));
                    table[first] = second(first, start, width);
                }
                let entry = entry(symbol.into(), bits - root);
                for i in (start + (turned >> root)..end).step_by(1 << (bits - root)) {
                    table[i] = entry;
                }
            }
        }
    }
}

/// How many entries the tables take that [`Codes::fill`] makes for so many symbols.
///
/// A second table with 2^w entries is there for at least w + 1 codes, and w is `MOST_BITS - root` at most.
pub const fn table_size(symbols: usize, root: usize, gap: usize) -> usize {
    let width = MOST_BITS - root;
    (1 << root) + gap + (symbols << width) / (width + 1)
}

/// Go on to a table for one more bit. Shorter codes come again with it, and the new ones go into the gaps between them.
#[inline(always)]
pub fn double<E: Copy>(table: &mut [E], bits: usize) {
    let half = 1 << (bits - 1);
    let (old, new) = table[..2 * half].split_at_mut(half);
    if let (old, []) = old.as_chunks::<16>() {
        old.iter().zip(new.as_chunks_mut().0).for_each(|(old, new)| *new = *old);
    } else {
        old.iter().zip(new).for_each(|(old, new)| *new = *old);
    }
}

/// In the stream a code begins with its highest bit. So this turns the bits of a code around.
#[inline(always)]
pub fn turned(code: usize, bits: usize) -> usize {
    const TURNED: [u8; 256] = {
        let mut turned = [0; 256];
        let mut i = 0;
        while i < 256 {
            turned[i] = (i as u8).reverse_bits();
            i += 1;
        }
        turned
    };
    let [low, high] = (code as u16).to_le_bytes().map(|byte| TURNED[usize::from(byte)]);
    usize::from(u16::from_le_bytes([high, low])) >> (16 - bits)
}
