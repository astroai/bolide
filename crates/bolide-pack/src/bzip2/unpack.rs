//! A decoder that knows what today's encoders write, and gives up on the rest, which can also be right. What it returns
//! has passed the checksums of the stream.

use super::checksum;

/// The bytes in a block, for each step from "BZh1" to "BZh9".
pub const STEP: usize = 100_000;
/// So many symbols in a row have the same code.
const IN_A_ROW: usize = 50;
/// The bits of the longest codes, and those of the codes that one look into a table finds.
const LONGEST: usize = 20;
const SHORT: usize = 10;
/// The bytes, one more digit for the lengths of runs, and the end of the block.
const MOST_SYMBOLS: usize = 256 + 2;

/// Put the content of a stream behind `out`. None means that there is something unusual, or more than `most` bytes.
/// `block` is memory that the next call can use again.
pub fn usual(stream: &[u8], most: usize, block: &mut Vec<u32>, out: &mut Vec<u8>) -> Option<()> {
    let read = walk(&mut Bits::at(stream, 0), |bits, size, expected| {
        read_and_write(bits, size, expected, most, block, out)
    });
    read.map(drop)
}

/// Go through a stream, from its first bit to the byte behind its end. `block` gets the bits behind the start of each
/// block, how many bytes it can have before runs become longer, and its checksum, and goes on to its end.
pub fn walk<'a>(bits: &mut Bits<'a>, mut block: impl FnMut(&mut Bits<'a>, usize, u32) -> Option<()>) -> Option<()> {
    let (magic, level) = (bits.take(24)?, bits.take(8)?);
    if magic != 0x42_5a68 || !(b'1'.into()..=b'9'.into()).contains(&level) {
        return None;
    }
    let size = (level - u32::from(b'0')) as usize * STEP;
    let mut sum = 0_u32;
    loop {
        match (bits.take(24)?, bits.take(24)?, bits.take(32)?) {
            (0x31_4159, 0x26_5359, expected) => {
                block(bits, size, expected)?;
                sum = sum.rotate_left(1) ^ expected;
            }
            (0x17_7245, 0x38_5090, expected) => {
                bits.skip(bits.n % 8)?;
                return (sum == expected).then_some(());
            }
            _ => return None,
        }
    }
}

/// Unpack a block, of which these are the bits behind its checksum, and put its bytes behind `out`.
pub fn read_and_write(
    bits: &mut Bits,
    size: usize,
    expected: u32,
    most: usize,
    block: &mut Vec<u32>,
    out: &mut Vec<u8>,
) -> Option<()> {
    let start = out.len();
    let first = read_block(bits, size, block)?;
    write_block(block, first, most, out)?;
    (checksum(&out[start..]) == expected).then_some(())
}

/// The bits of a stream. `n` of them are in `word`, from its highest bit on.
pub struct Bits<'a> {
    rest: &'a [u8],
    word: u64,
    n: usize,
}

impl<'a> Bits<'a> {
    /// Those of a stream from this one on.
    pub fn at(stream: &'a [u8], bit: usize) -> Bits<'a> {
        let rest = stream.get(bit / 8..).unwrap_or_default();
        let mut bits = Bits { rest, word: 0, n: 0 };
        bits.fill();
        // There are none behind the end.
        bits.skip(bit % 8).unwrap_or_default();
        bits
    }

    /// How many are left.
    pub fn left(&self) -> usize {
        8 * self.rest.len() + self.n
    }

    /// Have at least 56 bits in `word`, or all that are left. Behind them there are zeros, or bits that come next, and
    /// then the same ones are added again later.
    #[inline(always)]
    fn fill(&mut self) {
        let (mut last, mut size) = ([0; 8], (63 - self.n) / 8);
        let next = self.rest.first_chunk().unwrap_or_else(|| {
            last[..self.rest.len()].copy_from_slice(self.rest);
            size = size.min(self.rest.len());
            &last
        });
        self.word |= u64::from_be_bytes(*next) >> self.n;
        self.rest = &self.rest[size..];
        self.n += 8 * size;
    }

    #[inline(always)]
    fn skip(&mut self, n: usize) -> Option<()> {
        self.n = self.n.checked_sub(n)?;
        self.word <<= n;
        Some(())
    }

    /// The next `n` bits, from 1 to 32.
    pub fn take(&mut self, n: usize) -> Option<u32> {
        self.fill();
        let bits = (self.word >> (64 - n)) as u32;
        self.skip(n)?;
        Some(bits)
    }
}

/// A canonical Huffman code.
struct Code {
    /// For the first bits of the stream, a symbol and in the lowest 5 bits the length of its code, or 0.
    short: [u16; 1 << SHORT],
    /// All symbols in the order of their codes. For each length, `ends` has the first code behind those of this length,
    /// as if it had `LONGEST` bits, and a code plus its number in `places` is its place in `symbols`.
    symbols: [u16; MOST_SYMBOLS],
    ends: [u32; LONGEST + 1],
    places: [u32; LONGEST + 1],
}

impl Code {
    fn new(lengths: &[u8]) -> Option<Code> {
        let mut code = Code {
            short: [0; 1 << SHORT],
            symbols: [0; MOST_SYMBOLS],
            ends: [0; LONGEST + 1],
            places: [0; LONGEST + 1],
        };
        let mut starts = [0; LONGEST + 2];
        for &length in lengths {
            starts[usize::from(length) + 1] += 1;
        }
        for length in 1..starts.len() {
            starts[length] += starts[length - 1];
        }
        let mut next = starts;
        for (symbol, &length) in lengths.iter().enumerate() {
            let place = &mut next[usize::from(length)];
            code.symbols[*place] = symbol as u16;
            *place += 1;
        }
        let mut end = 0;
        for length in 1..=LONGEST {
            code.places[length] = (starts[length] as u32).wrapping_sub(end >> (LONGEST - length));
            for &symbol in &code.symbols[starts[length]..starts[length + 1]] {
                if length <= SHORT {
                    let first = end as usize >> (LONGEST - SHORT);
                    let same = code.short.get_mut(first..first + (1 << (SHORT - length)))?;
                    same.fill(symbol << 5 | length as u16);
                }
                end += 1 << (LONGEST - length);
            }
            code.ends[length] = end;
        }
        (end <= 1 << LONGEST).then_some(code)
    }

    #[inline(always)]
    fn symbol(&self, bits: &mut Bits) -> Option<usize> {
        bits.fill();
        let entry = self.short[(bits.word >> (64 - SHORT)) as usize];
        let (symbol, length) = if entry != 0 {
            (entry >> 5, usize::from(entry & 31))
        } else {
            let code = (bits.word >> (64 - LONGEST)) as u32;
            let length = (SHORT + 1..=LONGEST).find(|&length| code < self.ends[length])?;
            let place = self.places[length].wrapping_add(code >> (LONGEST - length));
            (*self.symbols.get(place as usize)?, length)
        };
        bits.skip(length)?;
        Some(symbol.into())
    }
}

/// Read a block of at most `size` bytes behind its magic number and its checksum. Each number in `block` has a byte in
/// its lowest 8 bits, and above them the place of the byte that follows it. The result is the place of the first one.
fn read_block(bits: &mut Bits, size: usize, block: &mut Vec<u32>) -> Option<usize> {
    // Encoders before 1997 could mix the bytes up.
    let (is_mixed, first) = (bits.take(1)? == 1, bits.take(24)? as usize);
    let (mut bytes, mut n) = ([0; 256], 0);
    let sixteens = bits.take(16)?;
    for sixteen in (0..16).filter(|i| sixteens << i & 1 << 15 != 0) {
        let ones = bits.take(16)?;
        for one in (0..16).filter(|i| ones << i & 1 << 15 != 0) {
            bytes[n] = (16 * sixteen + one) as u8;
            n += 1;
        }
    }
    let (n_codes, n_choices) = (bits.take(3)? as usize, bits.take(15)?);
    if is_mixed || n == 0 || !(2..=6).contains(&n_codes) {
        return None;
    }
    let (mut recent, mut choices, mut codes) = ([0, 1, 2, 3, 4, 5], Vec::new(), Vec::new());
    // Somebody who has no memory gets no answer, here and below, and goes on.
    choices.try_reserve_exact(n_choices as usize).ok()?;
    codes.try_reserve_exact(n_codes).ok()?;
    for _ in 0..n_choices {
        bits.fill();
        let i = bits.word.leading_ones() as usize;
        recent.get_mut(..=i).filter(|_| i < n_codes)?.rotate_right(1);
        choices.push(recent[0]);
        bits.skip(i + 1)?;
    }
    for _ in 0..n_codes {
        let (mut lengths, mut length) = ([0; MOST_SYMBOLS], bits.take(5)?);
        for of_symbol in &mut lengths[..n + 2] {
            loop {
                if !(1..=LONGEST as u32).contains(&length) {
                    return None;
                }
                if bits.take(1)? == 0 {
                    break;
                }
                length = if bits.take(1)? == 0 { length + 1 } else { length - 1 };
            }
            *of_symbol = length as u8;
        }
        codes.push(Code::new(&lengths[..n + 2])?);
    }

    // The bytes stand for places in a list, where each one goes to the front when it is used. The byte at the front is
    // not coded alone, but as the length of a run, with the digits 1 and 2 and the lowest digit first.
    let (mut counts, mut run, mut digit) = ([0; 256], 0, 1);
    block.clear();
    'block: {
        for choice in choices {
            block.try_reserve(IN_A_ROW).ok()?;
            for _ in 0..IN_A_ROW {
                let symbol = codes[choice].symbol(bits)?;
                if symbol < 2 {
                    run += digit << symbol;
                    digit *= 2;
                    if run > size {
                        return None;
                    }
                    continue;
                }
                if run > 0 {
                    counts[usize::from(bytes[0])] += run as u32;
                    block.try_reserve(run + IN_A_ROW).ok()?;
                    block.resize(block.len() + run, bytes[0].into());
                    (run, digit) = (0, 1);
                }
                if symbol == n + 1 {
                    break 'block;
                }
                let byte = bytes[symbol - 1];
                bytes.copy_within(..symbol - 1, 1);
                bytes[0] = byte;
                counts[usize::from(byte)] += 1;
                block.push(byte.into());
                if block.len() > size {
                    return None;
                }
            }
        }
        return None;
    }
    if block.len() > size {
        return None;
    }
    // In the sorted block, equal bytes are in the order of what they follow.
    let mut end = 0;
    let mut places = counts.map(|count| {
        end += count;
        end - count
    });
    for i in 0..block.len() {
        let place = &mut places[(block[i] & 0xff) as usize];
        block[*place as usize] |= (i as u32) << 8;
        *place += 1;
    }
    block.get(first).map(|entry| (entry >> 8) as usize)
}

/// Write the bytes of a block in their own order. After four equal ones comes the number of others that are equal too.
fn write_block(block: &[u32], first: usize, most: usize, out: &mut Vec<u8>) -> Option<()> {
    out.try_reserve(block.len()).ok()?;
    let (mut place, mut last, mut n) = (first, 0, 0);
    for left in (0..block.len()).rev() {
        let entry = block[place];
        let byte = entry as u8;
        place = (entry >> 8) as usize;
        if n == 4 {
            out.try_reserve(usize::from(byte) + left).ok()?;
            out.resize(out.len() + usize::from(byte), last);
            n = 0;
            if out.len() > most {
                return None;
            }
            continue;
        }
        n = if n > 0 && byte == last { n + 1 } else { 1 };
        last = byte;
        out.push(byte);
    }
    (n < 4 && out.len() <= most).then_some(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use bzip2::Compression;
    use bzip2::bufread::{BzDecoder, BzEncoder};

    use super::usual;

    /// Bytes from a simple generator, where `kind` says how many different ones there are and how long they repeat.
    fn bytes(n: usize, kind: usize) -> Vec<u8> {
        let (mut state, mut bytes) = (n as u64 * 31 + kind as u64, Vec::new());
        let mut random = |n: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 33) as usize % n
        };
        while bytes.len() < n {
            let byte = random([1, 2, 7, 60, 256][kind % 5]) as u8;
            let repeats = 1 + random([1, 6, 700][kind % 3]);
            bytes.extend(std::iter::repeat_n(byte, repeats.min(n - bytes.len())));
        }
        bytes
    }

    fn check(stream: &[u8], most: usize) -> Option<Vec<u8>> {
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        usual(stream, most, &mut Vec::new(), &mut ours)?;
        BzDecoder::new(stream).read_to_end(&mut theirs).unwrap();
        assert!(ours == theirs);
        Some(ours)
    }

    #[test]
    fn streams_become_what_they_were() {
        for n in [0, 1, 4, 5, 260, 300, 5000, 99_999, 100_001, 450_000] {
            for kind in 0..15 {
                let (bytes, mut stream) = (bytes(n, kind), Vec::new());
                let level = Compression::new(1 + 8 * (kind as u32 % 2));
                BzEncoder::new(bytes.as_slice(), level)
                    .read_to_end(&mut stream)
                    .unwrap();
                assert!(check(&stream, n).unwrap() == bytes, "{n} bytes of kind {kind}");
                assert!(n == 0 || check(&stream, n - 1).is_none());
            }
        }
    }

    #[test]
    fn few_bytes_cannot_ask_for_much_memory() {
        let (bytes, mut stream, mut out) = ([1, 2].repeat(10_000_000), Vec::new(), Vec::new());
        BzEncoder::new(bytes.as_slice(), Compression::best())
            .read_to_end(&mut stream)
            .unwrap();
        assert!(stream.len() < 2000);
        assert!(usual(&stream, 1000, &mut Vec::new(), &mut out).is_none());
        assert!(out.capacity() < 2_000_000, "{} bytes", out.capacity());
    }

    #[test]
    fn damaged_streams_do_no_harm() {
        for kind in 0..15 {
            let mut stream = Vec::new();
            BzEncoder::new(bytes(3000, kind).as_slice(), Compression::best())
                .read_to_end(&mut stream)
                .unwrap();
            for bit in (0..8 * stream.len()).step_by(3) {
                stream[bit / 8] ^= 1 << (bit % 8);
                check(&stream, 4000);
                stream[bit / 8] ^= 1 << (bit % 8);
                check(&stream[..bit / 8], 4000);
            }
        }
    }
}
