//! From bytes to DEFLATE, fast, and small enough for what files of images hold: noise, zeros, and numbers of 2, 4 or 8
//! bytes whose first bytes seldom change.
//!
//! In noise, short matches cost more bits than good codes for their bytes. What pays nearly always are bytes that are
//! the same as in the number before, or in the one before that. They are found without a table, 64 bytes at a time.
//! Matches that are farther away take several times as long to find, so a sample has to say first that they pay. Parts
//! of the input whose symbols differ much, such as the first and the last bytes of all numbers in GZIP_2, get codes of
//! their own.

use std::array;
use std::ops::Range;

use super::{CODE_ORDER, DISTANCES, FIXED_CODES, LENGTHS};
use crate::wide::Work;

/// The longest code, so that four of them fit into 64 bits beside the rest of a byte.
const MOST_BITS: usize = 14;
/// The longest code for the lengths of codes.
const MOST_BITS_OF_LENGTHS: usize = 7;
/// Literals, the end of a block, lengths, and two that never come.
const SYMBOLS: usize = FIXED_CODES.len();
/// Two of these never come either.
const DISTANCE_SYMBOLS: usize = 32;
const END: usize = 256;
const FARTHEST: usize = 1 << 15;
const LEAST_LENGTH: usize = 3;
const MOST_LENGTH: usize = 258;
/// So many bytes are searched and coded together. Only windows with few symbols are joined, up to so many.
const WINDOW: usize = 1 << 16;
const MOST_JOINED: usize = 4;
/// A window has so many parts, which can become blocks of their own. The first bytes of all numbers of 2, 4 or 8 bytes
/// end with one of these parts.
const PARTS: usize = 8;
/// Parts with fewer bytes cannot save what the codes of a block take.
const SHORTEST_PART: usize = 1 << 11;
/// The most bytes in a block without codes.
const MOST_STORED: usize = u16::MAX as usize;
/// The table with the last places has so many. Few symbols need less.
const HASH_BITS: u32 = 14;
/// A window that takes fewer bits is mostly runs.
const FEW_BITS: u32 = 1 << 12;
/// In such a window, fewer matches cannot save what the codes for more distances take.
const FEW_MATCHES: usize = 96;
/// Counts of bits have so many parts of a bit, and what single bytes and matches cost so many.
const PARTS_OF_BIT: u32 = 1 << 10;
const COST_OF_BIT: i32 = 1 << 4;

/// Bytes that are the same as some bytes before. `from` counts from the start of the window.
#[derive(Clone, Copy)]
struct Match {
    from: u32,
    length: u16,
    distance: u16,
}

/// Bytes that are packed together. Matches can refer to all bytes before them.
#[derive(Clone, Copy)]
struct Window<'a> {
    /// All bytes up to the end of the window.
    bytes: &'a [u8],
    start: usize,
    /// Where each part ends.
    ends: &'a [usize],
    /// How far it is from a byte to the same one of the next number.
    stride: usize,
}

/// How often each symbol and each distance comes.
#[derive(Clone, Copy)]
struct Counts {
    symbols: [u32; SYMBOLS],
    distances: [u32; DISTANCE_SYMBOLS],
}

/// The matches of a window, and what that makes of each part.
#[derive(Default)]
struct Found {
    matches: Vec<Match>,
    /// How many bytes they have together.
    covered: usize,
    parts: Vec<Part>,
}

struct Part {
    counts: Counts,
    /// About how many bits it takes as a block.
    bits: u32,
    /// How many matches begin before its end.
    matches: usize,
}

/// Memory for one input after the other. What was packed before makes no difference.
#[derive(Default)]
pub struct Packer {
    /// The last two places where the bytes with each hash were, in 16 bits each.
    seen: Vec<u32>,
    /// For each 64 bytes of a window, which of them are equal to those one and two numbers before.
    equal: Vec<[u64; 2]>,
    near: Found,
    far: Found,
}

/// The symbol for each length from 3 on, without the first 257.
const LENGTH_SYMBOLS: [u8; MOST_LENGTH - LEAST_LENGTH + 1] = {
    let mut symbols = [0; MOST_LENGTH - LEAST_LENGTH + 1];
    let mut symbol = 0;
    while symbol < LENGTHS.len() {
        let mut i = LENGTHS[symbol].0 as usize - LEAST_LENGTH;
        while i < symbols.len() {
            symbols[i] = symbol as u8;
            i += 1;
        }
        symbol += 1;
    }
    symbols
};

impl Match {
    const NONE: Match = Match {
        from: 0,
        length: 0,
        distance: 0,
    };

    /// The symbol for the length, without the first 257.
    #[inline(always)]
    fn length_symbol(self) -> usize {
        LENGTH_SYMBOLS[usize::from(self.length) - LEAST_LENGTH].into()
    }

    #[inline(always)]
    fn distance_symbol(self) -> usize {
        match u32::from(self.distance) - 1 {
            rest @ 0..2 => rest as usize,
            rest => {
                let bits = rest.ilog2();
                (2 * bits + (rest >> (bits - 1) & 1)) as usize
            }
        }
    }

    #[inline(always)]
    fn bytes(self, start: usize) -> Range<usize> {
        let from = start + self.from as usize;
        from..from + usize::from(self.length)
    }
}

/// Pack the bytes from `start` on into a raw stream. If it is not the last part of all, it ends with a whole byte, so
/// that the next one can follow.
pub struct Pack<'a, 'b> {
    pub packer: &'a mut Packer,
    pub bytes: &'a [u8],
    pub start: usize,
    pub is_last: bool,
    pub out: Writer<'b>,
}

impl Work for Pack<'_, '_> {
    /// Where the stream ends, or None when there is not enough room.
    type Result = Option<usize>;

    #[inline(always)]
    fn run(mut self) -> Option<usize> {
        let (bytes, start) = (self.bytes, self.start);
        if start == 0 {
            self.packer.seen.clear();
        }
        let size = bytes.len() - start;
        // Powers of two, so that the parts end where a kind of bytes does.
        let windows = size.div_ceil(WINDOW).next_power_of_two();
        let parts = (size / windows / SHORTEST_PART).clamp(1, PARTS).next_power_of_two();
        let place = |part: usize| start + (size as u128 * part as u128 / (windows * parts) as u128) as usize;
        let mut window = 0;
        let mut next = find_stride(&bytes[..place(parts)], start);
        while window < windows {
            let (first, (stride, mut others)) = (window, next);
            window += 1;
            // Long runs leave few symbols, for which the codes of a block are dear.
            while window < windows {
                next = find_stride(&bytes[..place((window + 1) * parts)], place(window * parts));
                others += next.1;
                if next.0 != stride || others > WINDOW / 32 || window == first + MOST_JOINED {
                    break;
                }
                window += 1;
            }
            let end = place(window * parts);
            let ends: [usize; PARTS] = array::from_fn(|i| place(first * parts + i + 1).min(end));
            let now = Window {
                bytes: &bytes[..end],
                start: place(first * parts),
                ends: if window == first + 1 { &ends[..parts] } else { &[end] },
                stride,
            };
            self.packer
                .window(now, self.is_last && window == windows, &mut self.out)?;
        }
        if !self.is_last {
            // An empty block without codes ends with a whole byte.
            self.out.push(0, 3);
            self.out.finish_byte()?;
            self.out.push(0xffff_0000, 32);
        }
        self.out.finish_byte()?;
        Some(self.out.at)
    }
}

impl Packer {
    // Loops instead of closures: a closure does not get the wide vectors of the function that it is in.
    #[inline(always)]
    fn window(&mut self, mut window: Window, is_last: bool, out: &mut Writer) -> Option<()> {
        self.find_near(&window);
        // Parts with few symbols cannot save the codes of a block either.
        let symbols = window.bytes.len() - window.start - self.near.covered + self.near.matches.len();
        if symbols < SHORTEST_PART / 2 {
            window.ends = &window.ends[window.ends.len() - 1..];
        }
        self.near.count(&window);
        let far_pays = self.far_pays(&window) && {
            self.find_far(&window);
            self.far.count(&window);
            self.far.bits() < self.near.bits()
        };
        let found = if far_pays { &self.far } else { &self.near };

        // Parts that are alike share a block.
        let n = window.ends.len();
        let (mut part, mut from, mut first) = (0, window.start, 0);
        while part < n {
            let Part {
                mut counts, mut bits, ..
            } = found.parts[part];
            part += 1;
            while part < n {
                let mut both = counts;
                both.add(&found.parts[part].counts);
                let bits_of_both = both.bits();
                if bits_of_both > bits + found.parts[part].bits {
                    break;
                }
                (counts, bits) = (both, bits_of_both);
                part += 1;
            }
            let matches = &found.matches[first..found.parts[part - 1].matches];
            first = found.parts[part - 1].matches;
            // The last match can go on after its part.
            let to = matches
                .last()
                .map_or(from, |last| last.bytes(window.start).end)
                .max(window.ends[part - 1]);
            write_block(&window, from..to, matches, &mut counts, is_last && part == n, out)?;
            from = to;
        }
        Some(())
    }

    /// Take all matches with the number before or the one before that.
    #[inline(always)]
    fn find_near(&mut self, window: &Window) {
        mark_equal(window, &mut self.equal);
        let equal = &self.equal[..];
        let size = window.bytes.len() - window.start;
        self.near.matches.resize(size / LEAST_LENGTH + 1, Match::NONE);
        let matches = &mut self.near.matches[..];
        let (mut n, mut at, mut covered) = (0, 0, 0);
        while at < size {
            let (mut one, mut two) = (next_64(equal, 0, at), next_64(equal, 1, at));
            let mut runs = three_in_a_row(one) | three_in_a_row(two);
            let end = at + 64;
            while runs != 0 {
                let skip = runs.trailing_zeros() as usize;
                let (a, b) = (
                    (one >> skip).trailing_ones() as usize,
                    (two >> skip).trailing_ones() as usize,
                );
                let (mut length, way) = if b > a { (b, 1) } else { (a, 0) };
                at += skip;
                if at + length == end {
                    let mut more = 64;
                    while more == 64 && length < MOST_LENGTH {
                        more = next_64(equal, way, at + length).trailing_ones() as usize;
                        length += more;
                    }
                    length = length.min(MOST_LENGTH);
                    runs = 0;
                } else {
                    let taken = skip + length;
                    (one, two, runs) = (one >> taken, two >> taken, runs >> taken);
                }
                matches[n] = Match {
                    from: at as u32,
                    length: length as u16,
                    distance: (window.stride << way) as u16,
                };
                n += 1;
                covered += length;
                at += length;
            }
            // A run can begin with the last two.
            at = at.max(end - 2);
        }
        self.near.matches.truncate(n);
        self.near.covered = covered;
    }

    /// Whether what follows a match has often been there before, with the same match after it. In small tiles of masks
    /// each row does what the one before did.
    #[inline(always)]
    fn runs_repeat(&self, window: &Window) -> bool {
        const BITS: u32 = 8;
        let matches = &self.near.matches[..];
        let mut seen = [0_u16; 1 << BITS];
        let mut repeated = 0;
        for (i, pair) in matches.windows(2).enumerate() {
            let end = pair[0].bytes(window.start).end;
            if end + 8 > window.bytes.len() {
                break;
            }
            let place = &mut seen[hash(eight(window.bytes, end), BITS)];
            let next = matches[usize::from(*place) + 1];
            repeated += usize::from(i > 0 && (next.length, next.distance) == (pair[1].length, pair[1].distance));
            *place = i as u16;
        }
        4 * repeated > matches.len()
    }

    /// Whether matches that are farther away are worth a search: look for some numbers among some of those before them.
    #[inline(always)]
    fn far_pays(&self, window: &Window) -> bool {
        const BITS: u32 = 11;
        /// So many equal bytes are no accident.
        const LONG: usize = 32;
        let Window {
            bytes,
            start,
            ends,
            stride,
        } = *window;
        let bits = self.near.bits();
        if bits < FEW_BITS {
            return bits > FEW_BITS / 8 && self.near.matches.len() >= FEW_MATCHES && self.runs_repeat(window);
        }
        let mut costs = [[0; 256]; PARTS];
        for (costs, part) in costs.iter_mut().zip(&self.near.parts) {
            *costs = part.counts.costs();
        }
        let mut seen = [0_u16; 1 << BITS];
        // The same with all 8 bytes, because the first half of a round number is 0.
        let mut rows = [0_u16; 1 << BITS];
        let of_all = |now: u64| hash(now ^ now >> 32, BITS);
        let numbers = (bytes.len() - start) / stride;
        let every = (numbers / 1024).max(4);
        let (mut part, mut looks, mut hits, mut gained, mut repeats) = (0, 0, 0, 0, 0);
        let mut i = start.next_multiple_of(stride) + every * stride;
        while i + 8 <= bytes.len() {
            let now = eight(bytes, i);
            looks += 1;
            // Whatever comes again after a distance that is no multiple of the steps, as rows of images do, is only
            // seen from a place between them.
            if looks % 4 == 0 {
                let i = i - looks / 4 % every * stride;
                let now = eight(bytes, i);
                let distance = usize::from((i as u16).wrapping_sub(rows[of_all(now)]));
                if (2 * stride + 1..=i.min(FARTHEST)).contains(&distance)
                    && now != eight(bytes, i - stride)
                    && same(&bytes[i - distance..], &bytes[i..], LONG) == LONG
                {
                    repeats += 1;
                }
            }
            rows[of_all(now)] = i as u16;
            let place = &mut seen[hash(now, BITS)];
            let distance = usize::from((i as u16).wrapping_sub(*place));
            *place = i as u16;
            if looks % 4 == 0 && (1..=i.min(FARTHEST)).contains(&distance) {
                let before = eight(bytes, i - distance);
                if now as u32 == before as u32 {
                    hits += 4;
                    while i >= ends[part] {
                        part += 1;
                    }
                    // What is in near matches gains nothing.
                    let at = i - start - 2;
                    let runs =
                        three_in_a_row(next_64(&self.equal, 0, at)) | three_in_a_row(next_64(&self.equal, 1, at));
                    let near = (runs | runs << 1 | runs << 2) >> 2;
                    let mut gain = -(10 + distance.ilog2() as i32) * COST_OF_BIT;
                    for k in 0..(now ^ before).trailing_zeros() / 8 {
                        if near >> k & 1 == 0 {
                            gain += i32::from(costs[part][usize::from((now >> (8 * k)) as u8)]);
                        }
                    }
                    gained += gain.max(0) as u64;
                }
            }
            i += every * stride;
        }
        // One of `every` looks finds a row that comes once more, and more of them one that comes again and again.
        if 16 * repeats * every > looks {
            return true;
        }
        // With little noise, two numbers of 16 bits have often been together before. No match gains much then, but when
        // all numbers have one, they need no codes for literals.
        if stride == 2 && numbers >= WINDOW / 4 && hits * 10 > looks {
            return true;
        }
        // With all numbers in the table, there would be more matches.
        let gained = gained * every as u64 * numbers as u64 / looks.max(1) as u64 / COST_OF_BIT as u64;
        gained > (numbers as u64 * 5 / 16).min(u64::from(bits / 128).max(1024))
    }

    /// Look for matches at all distances that take fewer bits than their bytes.
    #[inline(always)]
    fn find_far(&mut self, window: &Window) {
        let Window {
            bytes, start, stride, ..
        } = *window;
        let end = bytes.len();
        let (mut all, mut near) = (0, 0);
        for part in &self.near.parts {
            all += part.counts.symbols.iter().sum::<u32>();
            near += part.counts.distances.iter().sum::<u32>();
        }
        let bits = self.near.bits();
        let cost_near = (log2(all) - log2(near)) as i32 / (PARTS_OF_BIT as i32 / COST_OF_BIT) + COST_OF_BIT;
        let cost_far = |distance: usize| (4 + distance.ilog2() as i32) * COST_OF_BIT;
        // What a byte costs now, and more, as the matches will leave few others to share codes with.
        let cost_of_byte = bits as i32 * COST_OF_BIT / (end - start) as i32 + 3 * COST_OF_BIT;

        // Numbers of 8 bytes can be pairs of shorter ones.
        let step = stride.min(4);
        self.far.matches.clear();
        // Places of the window before are still there.
        let hash_bits = if bits < FEW_BITS { 10 } else { HASH_BITS };
        self.seen.resize(self.seen.len().max(1 << hash_bits), 0);
        let seen = &mut self.seen[..];
        let (mut i, mut done, mut covered, mut misses) = (start.max(stride), start, 0, 0);
        // Images repeat what is one row before.
        let mut repeated = (stride, cost_near);
        while i + 8 <= end {
            let now = eight(bytes, i);
            let place = &mut seen[hash(now, hash_bits)];
            let last = *place;
            *place = last << 16 | u32::from(i as u16);
            // The end of the last match can be worth less than a better one from the start of this number on.
            let again = done.saturating_sub(i);
            let given_up = if again > 0 {
                again as i32 * cost_of_byte + 4 * COST_OF_BIT
            } else {
                0
            };
            let most = i.min(FARTHEST);
            let far = |last: u32| {
                let distance = usize::from((i as u16).wrapping_sub(last as u16));
                if (1..=most).contains(&distance) {
                    (distance, cost_far(distance))
                } else {
                    (stride, cost_near)
                }
            };
            let all = [(stride, cost_near), far(last), far(last >> 16), repeated];
            // Whole pairs of bytes have fewer lengths, which take fewer bits.
            let whole = |equal: usize, distance: usize| if stride == 2 && distance > 4 { equal & !1 } else { equal };
            let (mut best, mut distance, mut length) = (0, 0, 0);
            for (other, cost) in all {
                let equal = whole((now ^ eight(bytes, i - other)).trailing_zeros() as usize / 8, other);
                let gain = equal as i32 * cost_of_byte - cost - given_up;
                if gain > best {
                    (best, distance, length) = (gain, other, equal);
                }
            }
            if length == 8 {
                // Compare all of what is equal.
                best = 0;
                for (other, cost) in all {
                    if eight(bytes, i - other) == now {
                        let equal = whole(same(&bytes[i - other..], &bytes[i..], MOST_LENGTH), other);
                        let gain = equal as i32 * cost_of_byte - cost - given_up;
                        if gain > best {
                            (best, distance, length) = (gain, other, equal);
                        }
                        // The first one costs the least.
                        if equal == MOST_LENGTH && other == stride {
                            break;
                        }
                    }
                }
            }
            if length < LEAST_LENGTH {
                misses += 1;
                i += step * (1 + (misses >> 7));
                continue;
            }
            misses = 0;
            let (mut from, to) = (i, i + length);
            if let Some(last) = self.far.matches.last_mut() {
                last.length -= again as u16;
            }
            if stride > 2 || distance <= 2 * stride {
                let least = done.max(distance).max(to.saturating_sub(MOST_LENGTH));
                while from > least && bytes[from - 1] == bytes[from - 1 - distance] {
                    from -= 1;
                }
            }
            self.far.matches.push(Match {
                from: (from - start) as u32,
                length: (to - from) as u16,
                distance: distance as u16,
            });
            covered += to - from - again;
            done = to;
            // The number in which it ends can have a match of its own.
            let number = to & !(step - 1);
            let next = if number < from + 4 || to - from == MOST_LENGTH {
                to.next_multiple_of(step)
            } else {
                number
            };
            if distance > 2 * stride {
                repeated = (distance, cost_far(distance));
                // Later matches can begin with the next numbers too.
                let mut inside = i + step;
                while inside < next.min(i + 8) && inside + 8 <= end {
                    let place = &mut seen[hash(eight(bytes, inside), hash_bits)];
                    *place = *place << 16 | u32::from(inside as u16);
                    inside += step;
                }
            }
            i = next;
        }
        self.far.covered = covered;
    }
}

/// The place of the next four bytes in a table.
#[inline(always)]
fn hash(now: u64, bits: u32) -> usize {
    ((now as u32).wrapping_mul(0x9e37_79b1) >> (32 - bits)) as usize
}

/// The next eight bytes, the first one lowest.
#[inline(always)]
fn eight(bytes: &[u8], from: usize) -> u64 {
    u64::from_le_bytes(*bytes[from..].first_chunk().unwrap())
}

/// How many bytes are the same at the start, up to `most`.
#[inline(always)]
fn same(a: &[u8], b: &[u8], most: usize) -> usize {
    let mut length = 0;
    for (a, b) in a.as_chunks().0.iter().zip(b.as_chunks().0) {
        let other = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
        if other != 0 {
            return (length + other.trailing_zeros() as usize / 8).min(most);
        }
        length += 8;
        if length >= most {
            return most;
        }
    }
    let rest = a[length..].iter().zip(&b[length..]).take_while(|(a, b)| a == b);
    (length + rest.count()).min(most)
}

/// How far from each other equal bytes are most often, up to 8 bytes, and about how many differ from those so far
/// before.
#[inline(always)]
fn find_stride(bytes: &[u8], start: usize) -> (usize, usize) {
    /// 8 bits can count so many.
    const PIECE: usize = 128;
    let from = start.max(8).min(bytes.len());
    // Half of many is enough.
    let every = if bytes.len() - from > 1 << 13 { 2 } else { 1 };
    let (mut best, mut best_others) = (1, 0);
    for stride in [1, 2, 4, 8] {
        let (mut all, mut others) = (0, 0);
        for piece in (from..bytes.len()).step_by(PIECE * every) {
            let now = &bytes[piece..bytes.len().min(piece + PIECE)];
            let mut few = 0_u8;
            for (a, b) in now.iter().zip(&bytes[piece - stride..]) {
                few += u8::from(a != b);
            }
            all += now.len();
            others += usize::from(few);
        }
        // Larger ones have to be clearly better, whether equal bytes are rare or others.
        if stride == 1 || 8 * (all - others) * (best_others + 1) > 9 * (all - best_others) * (others + 1) {
            (best, best_others) = (stride, others);
        }
    }
    (best, best_others * every)
}

/// Mark the bytes that are equal to those one and two numbers before.
#[inline(always)]
fn mark_equal(window: &Window, equal: &mut Vec<[u64; 2]>) {
    let Window {
        bytes, start, stride, ..
    } = *window;
    let n = bytes.len() - start;
    // One more, so that 64 bits can be taken from every place.
    equal.clear();
    equal.resize(n / 64 + 2, [0; 2]);
    // There are no bytes before the first ones of all.
    let first = if start < 2 * stride { 1.min(n / 64) } else { 0 };
    for word in first..n / 64 {
        let now = bytes[start + 64 * word..].first_chunk().unwrap();
        for (way, distance) in [stride, 2 * stride].into_iter().enumerate() {
            equal[word][way] = equal_bytes(now, bytes[start + 64 * word - distance..].first_chunk().unwrap());
        }
    }
    for i in (0..64 * first).chain(n / 64 * 64..n) {
        for (way, distance) in [stride, 2 * stride].into_iter().enumerate() {
            if start + i >= distance && bytes[start + i] == bytes[start + i - distance] {
                equal[i / 64][way] |= 1 << (i % 64);
            }
        }
    }
}

/// A bit for each byte that is the same. It does what the function for other processors does.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn equal_bytes(a: &[u8; 64], b: &[u8; 64]) -> u64 {
    use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    let mut bits = 0;
    for (i, (a, b)) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0).enumerate() {
        // SAFETY: all processors of this kind have SSE2, and 16 bytes are read from arrays of 16.
        let same = unsafe {
            _mm_movemask_epi8(_mm_cmpeq_epi8(
                _mm_loadu_si128(a.as_ptr().cast()),
                _mm_loadu_si128(b.as_ptr().cast()),
            ))
        };
        bits |= (same as u64) << (16 * i);
    }
    bits
}

#[cfg(not(target_arch = "x86_64"))]
use portable_equal_bytes as equal_bytes;

/// A bit for each byte that is the same.
#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline(always)]
fn portable_equal_bytes(a: &[u8; 64], b: &[u8; 64]) -> u64 {
    let mut bits = 0;
    for (i, (a, b)) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).enumerate() {
        const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        let other = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
        // The highest bit of each byte that is 0.
        let same = !(((other & LOW) + LOW) | other | LOW);
        // Bring them side by side.
        bits |= ((same >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * i);
    }
    bits
}

/// The bits for 64 bytes from one place on.
#[inline(always)]
fn next_64(equal: &[[u64; 2]], way: usize, at: usize) -> u64 {
    equal[at / 64][way] >> (at % 64) | equal[at / 64 + 1][way] << 1 << (63 - at % 64)
}

/// The bits after which there are two more.
#[inline(always)]
fn three_in_a_row(bits: u64) -> u64 {
    bits & bits >> 1 & bits >> 2
}

impl Found {
    /// About how many bits the window takes.
    #[inline(always)]
    fn bits(&self) -> u32 {
        self.parts.iter().map(|part| part.bits).sum()
    }

    /// Count the symbols of each part. Matches begin in it, but can end in a later one.
    #[inline(always)]
    fn count(&mut self, window: &Window) {
        let Window { bytes, start, ends, .. } = *window;
        // Take the bytes of matches away from all bytes, or count those between them, whichever are fewer.
        let few = 2 * self.covered < bytes.len() - start;
        let (mut from, mut done, mut n) = (start, start, 0);
        self.parts.clear();
        for &to in ends {
            let mut counts = Counts::NONE;
            // Two tables, as equal bytes would wait for each other in one.
            let mut some = [[0_u32; 256]; 2];
            if few {
                count_bytes(&bytes[from..to], &mut counts.symbols);
                for &byte in &bytes[from..done.max(from).min(to)] {
                    some[0][usize::from(byte)] += 1;
                }
            }
            while let Some(item) = self.matches.get(n) {
                let place = item.bytes(start);
                if place.start >= to {
                    break;
                }
                counts.symbols[END + 1 + item.length_symbol()] += 1;
                counts.distances[item.distance_symbol()] += 1;
                let count = if few {
                    place.start..place.end.min(to)
                } else {
                    done..place.start
                };
                for (i, &byte) in bytes[count].iter().enumerate() {
                    some[i % 2][usize::from(byte)] += 1;
                }
                done = place.end;
                n += 1;
            }
            if !few {
                for &byte in &bytes[done.min(to)..to] {
                    some[0][usize::from(byte)] += 1;
                }
                done = done.max(to);
            }
            for some in &some {
                for (count, &n) in counts.symbols.iter_mut().zip(some) {
                    *count = if few { *count - n } else { *count + n };
                }
            }
            self.parts.push(Part {
                bits: counts.bits(),
                counts,
                matches: n,
            });
            from = to;
        }
    }
}

impl Counts {
    const NONE: Counts = Counts {
        symbols: [0; SYMBOLS],
        distances: [0; DISTANCE_SYMBOLS],
    };

    #[inline(always)]
    fn add(&mut self, other: &Counts) {
        self.symbols.iter_mut().zip(&other.symbols).for_each(|(a, b)| *a += b);
        self.distances
            .iter_mut()
            .zip(&other.distances)
            .for_each(|(a, b)| *a += b);
    }

    /// About how many bits a block with these symbols takes, without the extra bits of matches.
    #[inline(always)]
    fn bits(&self) -> u32 {
        100 + bits(&self.symbols) + bits(&self.distances) + self.extra_bits()
    }

    /// The bits of matches beside their symbols.
    #[inline(always)]
    fn extra_bits(&self) -> u32 {
        let mut bits = 0;
        for (&n, (_, extra)) in self.symbols[END + 1..].iter().zip(&LENGTHS) {
            bits += n * u32::from(*extra);
        }
        for (&n, (_, extra)) in self.distances.iter().zip(&DISTANCES) {
            bits += n * u32::from(*extra);
        }
        bits
    }

    /// What each literal costs.
    #[inline(always)]
    fn costs(&self) -> [u16; 256] {
        let all = log2(self.symbols.iter().sum());
        let mut costs = [0; 256];
        for (cost, &n) in costs.iter_mut().zip(&self.symbols) {
            *cost = (all.saturating_sub(log2(n)).max(PARTS_OF_BIT) / (PARTS_OF_BIT / COST_OF_BIT as u32)) as u16;
        }
        costs
    }
}

#[inline(always)]
fn bits<const N: usize>(counts: &[u32; N]) -> u32 {
    let all = log2(counts.iter().sum());
    // The lengths of the codes take some bits too, and more after symbols that never come.
    let mut bits = 4 * u32::from(counts[0] > 0);
    for (&before, &n) in counts.iter().zip(&counts[1..]) {
        bits += (4 + 5 * u32::from(before == 0)) * u32::from(n > 0);
    }
    for &n in counts {
        bits += n * all.saturating_sub(log2(n)).max(PARTS_OF_BIT) / PARTS_OF_BIT;
    }
    bits
}

/// Count the bytes of a part, which are fewer than 16 bits can count.
#[inline(always)]
fn count_bytes(bytes: &[u8], counts: &mut [u32; SYMBOLS]) {
    // With one table, equal bytes would have to wait for each other.
    let mut tables = [[0_u16; 256]; 8];
    let (eights, rest) = bytes.as_chunks::<8>();
    for eight in eights {
        for (table, &byte) in tables.iter_mut().zip(eight) {
            table[usize::from(byte)] += 1;
        }
    }
    for &byte in rest {
        tables[0][usize::from(byte)] += 1;
    }
    for table in &tables {
        for (sum, &n) in counts.iter_mut().zip(table) {
            *sum += u32::from(n);
        }
    }
}

/// The logarithm to base 2, in parts of a bit, and 0 for 0. Every processor gives the same: the way to a float is
/// exact, and the rest are integers.
#[inline(always)]
fn log2(n: u32) -> u32 {
    let bits = (n.max(1) as i32 as f32).to_bits() >> 7;
    let fraction = bits & 0xffff;
    let curve = ((fraction * (0x1_0000 - fraction)) >> 16) * 22_600 / 0x1_0000;
    (bits + curve - (127 << 16)) >> 6
}

/// Choose the shortest way to write some bytes.
#[inline(always)]
fn write_block(
    window: &Window,
    place: Range<usize>,
    matches: &[Match],
    counts: &mut Counts,
    is_last: bool,
    out: &mut Writer,
) -> Option<()> {
    let Window { bytes, start, .. } = *window;
    counts.symbols[END] = 1;
    let symbols = code_lengths(&counts.symbols, MOST_BITS);
    let distances = code_lengths(&counts.distances, MOST_BITS);
    let header = Header::new(&symbols, &distances);
    let extra = counts.extra_bits();
    let (mut own, mut fixed) = (header.bits, 0);
    for ((&n, &bits), &fixed_bits) in counts.symbols.iter().zip(&symbols).zip(&FIXED_CODES) {
        own += n * u32::from(bits);
        fixed += n * u32::from(fixed_bits);
    }
    for (&n, &bits) in counts.distances.iter().zip(&distances) {
        own += n * u32::from(bits);
        fixed += 5 * n;
    }
    let stored = 8 * (place.len() + 5 * place.len().div_ceil(MOST_STORED).max(1)) as u32;

    if stored < own.min(fixed) + extra {
        let mut rest = &bytes[place];
        loop {
            let (now, later) = rest.split_at(rest.len().min(MOST_STORED));
            out.push(u64::from(is_last && later.is_empty()), 3);
            out.finish_byte()?;
            let n = now.len() as u16;
            out.push(u64::from(n) | u64::from(!n) << 16, 32);
            out.finish_byte()?;
            out.write(now)?;
            rest = later;
            if rest.is_empty() {
                return Some(());
            }
        }
    }
    out.push(is_last.into(), 1);
    let (symbols, distances) = if fixed <= own {
        out.push(1, 2);
        (codes(&FIXED_CODES), codes(&[5; DISTANCE_SYMBOLS]))
    } else {
        out.push(2, 2);
        header.write(out)?;
        (codes(&symbols), codes(&distances))
    };
    let mut from = place.start;
    for item in matches {
        let place = item.bytes(start);
        write_literals(&bytes[from..place.start], &symbols, out)?;
        from = place.end;
        let symbol = item.length_symbol();
        out.push_code(symbols[END + 1 + symbol]);
        let (base, bits) = LENGTHS[symbol];
        out.push((item.length - base).into(), bits.into());
        let symbol = item.distance_symbol();
        out.push_code(distances[symbol]);
        let (base, bits) = DISTANCES[symbol];
        out.push((item.distance - base).into(), bits.into());
        out.flush()?;
    }
    write_literals(&bytes[from..place.end], &symbols, out)?;
    out.push_code(symbols[END]);
    out.flush()
}

#[inline(always)]
fn write_literals(literals: &[u8], symbols: &[Code; SYMBOLS], out: &mut Writer) -> Option<()> {
    let (fours, rest) = literals.as_chunks::<4>();
    for four in fours {
        for &literal in four {
            out.push_code(symbols[usize::from(literal)]);
        }
        out.flush()?;
    }
    for &literal in rest {
        out.push_code(symbols[usize::from(literal)]);
    }
    out.flush()
}

/// The bits of a code, in the order of the stream, and how many they are, times 2^16.
type Code = u32;

/// The codes that follow from their lengths. All of them count, also those that a block does not use.
#[inline(always)]
fn codes<const N: usize>(lengths: &[u8; N]) -> [Code; N] {
    let (mut next, mut code) = ([0_u32; 16], 0);
    for (bits, next) in next.iter_mut().enumerate().skip(1) {
        *next = code;
        let mut count = 0_u16;
        for &length in lengths {
            count += u16::from(length == bits as u8);
        }
        code = (code + u32::from(count)) << 1;
    }
    let mut codes = [0; N];
    for (code, &bits) in codes.iter_mut().zip(lengths) {
        // Most symbols of a small block have none.
        if bits > 0 {
            let next = &mut next[usize::from(bits & 15)];
            *code = *next;
            *next += 1;
        }
    }
    for (code, &bits) in codes.iter_mut().zip(lengths) {
        let bits = u32::from(bits & 15);
        // Shifts by 32 bits in two steps, for symbols that never come.
        *code = code.reverse_bits() >> (31 - bits) >> 1 | bits << 16;
    }
    codes
}

/// Sort symbols by how often they come. Most are rare, and only need to be counted.
#[inline(always)]
fn sort(symbols: &mut [u32]) {
    const FREQUENT: u32 = 255;
    let mut places = [0_u16; FREQUENT as usize + 2];
    let mut sorted = [0; SYMBOLS];
    let sorted = &mut sorted[..symbols.len()];
    for &symbol in &*symbols {
        places[(symbol >> 9).min(FREQUENT) as usize + 1] += 1;
    }
    let mut sum = 0;
    for place in &mut places {
        sum += *place;
        *place = sum;
    }
    let frequent = usize::from(places[FREQUENT as usize]);
    for &symbol in &*symbols {
        let place = &mut places[(symbol >> 9).min(FREQUENT) as usize];
        sorted[usize::from(*place)] = symbol;
        *place += 1;
    }
    sorted[frequent..].sort_unstable();
    symbols.copy_from_slice(sorted);
}

/// The lengths of the best codes for symbols that come so often, when none has more than `most` bits. A symbol that
/// never comes has none. If there is only one, its code has one bit.
#[inline(always)]
fn code_lengths<const N: usize>(counts: &[u32; N], most: usize) -> [u8; N] {
    // The symbols that come, with how often in the upper bits. After the last one there is a number that is larger than
    // any other can be.
    let (mut used, mut n) = ([u32::MAX; SYMBOLS + 1], 0);
    for (symbol, &count) in counts.iter().enumerate() {
        used[n] = count << 9 | symbol as u32;
        n += usize::from(count > 0);
    }
    used[n] = u32::MAX;
    sort(&mut used[..n]);
    let mut lengths = [0; N];
    if n <= 2 {
        used[..n].iter().for_each(|&symbol| lengths[symbol as usize & 511] = 1);
        return lengths;
    }
    // Join the two rarest nodes until there is only one. New nodes come in the order of their counts.
    let mut nodes = [u32::MAX; SYMBOLS];
    let mut parents = [0_u16; SYMBOLS];
    let (mut leaf, mut inner) = (0, 0);
    for new in 0..n - 1 {
        let mut sum = 0;
        for _ in 0..2 {
            let (of_leaf, of_inner) = (used[leaf] >> 9, nodes[inner]);
            let is_leaf = of_leaf <= of_inner;
            sum += of_leaf.min(of_inner);
            // Wrong for a leaf, but the next one that takes this node puts it right.
            parents[inner] = new as u16;
            leaf += usize::from(is_leaf);
            inner += usize::from(!is_leaf);
        }
        nodes[new] = sum;
    }
    // From the last node, which has all others below it, to the first one: splitting a leaf makes two that are longer.
    let mut count = [0_usize; 32];
    count[1] = 2;
    let mut depths = [0_u8; SYMBOLS];
    for node in (0..n - 2).rev() {
        let depth = depths[usize::from(parents[node])] + 1;
        depths[node] = depth;
        let mut depth = usize::from(depth);
        if depth >= most {
            depth = most - 1;
            while count[depth] == 0 {
                depth -= 1;
            }
        }
        count[depth] -= 1;
        count[depth + 1] += 2;
    }
    let mut rarest = used.iter();
    for bits in (1..=most).rev() {
        for &symbol in rarest.by_ref().take(count[bits]) {
            lengths[symbol as usize & 511] = bits as u8;
        }
    }
    lengths
}

/// The lengths of all codes, as a block begins with them.
struct Header {
    symbols: usize,
    distances: usize,
    /// How many lengths of the codes for lengths there are.
    lengths: usize,
    code: [u8; CODE_ORDER.len()],
    /// Each symbol, and its extra bits.
    items: [(u8, u8); SYMBOLS + DISTANCE_SYMBOLS],
    n_items: usize,
    bits: u32,
}

/// The extra bits of the symbols from 16 on, which stand for several lengths.
const REPEAT_BITS: [u8; CODE_ORDER.len()] = {
    let mut bits = [0; CODE_ORDER.len()];
    (bits[16], bits[17], bits[18]) = (2, 3, 7);
    bits
};

impl Header {
    #[inline(always)]
    fn new(symbols: &[u8; SYMBOLS], distances: &[u8; DISTANCE_SYMBOLS]) -> Header {
        let used = |lengths: &[u8], least: usize| {
            lengths
                .iter()
                .rposition(|&bits| bits > 0)
                .map_or(least, |i| least.max(i + 1))
        };
        let (n_symbols, n_distances) = (used(symbols, END + 1), used(distances, 1));
        let mut all = [0; SYMBOLS + DISTANCE_SYMBOLS];
        all[..n_symbols].copy_from_slice(&symbols[..n_symbols]);
        all[n_symbols..n_symbols + n_distances].copy_from_slice(&distances[..n_distances]);
        let mut rest = &all[..n_symbols + n_distances];
        let mut items = [(0, 0); SYMBOLS + DISTANCE_SYMBOLS];
        let mut n_items = 0;
        let mut counts = [0; CODE_ORDER.len()];
        let mut add = |item: u8, extra: usize| {
            items[n_items] = (item, extra as u8);
            n_items += 1;
            counts[usize::from(item)] += 1;
        };
        while let Some(&length) = rest.first() {
            let same = rest.iter().take_while(|&&other| other == length).count();
            let taken = match (length, same) {
                (0, 11..) => {
                    add(18, same.min(138) - 11);
                    same.min(138)
                }
                (0, 3..) => {
                    add(17, same - 3);
                    same
                }
                (1.., 4..) => {
                    add(length, 0);
                    let more = (same - 1).min(6);
                    add(16, more - 3);
                    1 + more
                }
                _ => {
                    add(length, 0);
                    1
                }
            };
            rest = &rest[taken..];
        }
        // zlib wants a code without gaps here. Only one for a single item has them, and there are always two or more:
        // more than 256 lengths are never the same without an item that repeats them.
        let code = code_lengths(&counts, MOST_BITS_OF_LENGTHS);
        let lengths = CODE_ORDER
            .iter()
            .rposition(|&i| code[i] > 0)
            .map_or(4, |i| (i + 1).max(4));
        let bits = (0..code.len())
            .map(|i| counts[i] * u32::from(code[i] + REPEAT_BITS[i]))
            .sum::<u32>();
        Header {
            symbols: n_symbols,
            distances: n_distances,
            lengths,
            code,
            items,
            n_items,
            bits: 14 + 3 * lengths as u32 + bits,
        }
    }

    #[inline(always)]
    fn write(&self, out: &mut Writer) -> Option<()> {
        out.push(
            (self.symbols - 257 + ((self.distances - 1) << 5) + ((self.lengths - 4) << 10)) as u64,
            14,
        );
        out.flush()?;
        for &i in &CODE_ORDER[..self.lengths] {
            out.push(self.code[i].into(), 3);
            out.flush()?;
        }
        let codes = codes(&self.code);
        for &(item, extra) in &self.items[..self.n_items] {
            out.push_code(codes[usize::from(item)]);
            out.push(extra.into(), REPEAT_BITS[usize::from(item)].into());
            out.flush()?;
        }
        Some(())
    }
}

/// Writes bits, the lowest one of each byte first.
pub struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
    /// The next `n` bits.
    bits: u64,
    n: u32,
}

impl<'a> Writer<'a> {
    /// Write to `out` from one place on.
    pub fn new(out: &'a mut [u8], at: usize) -> Self {
        Writer { out, at, bits: 0, n: 0 }
    }

    /// After a flush there is room for 56 bits.
    #[inline(always)]
    fn push(&mut self, bits: u64, n: u32) {
        self.bits |= bits << self.n;
        self.n += n;
    }

    #[inline(always)]
    fn push_code(&mut self, code: Code) {
        self.push((code & 0xffff).into(), code >> 16);
    }

    /// Write all whole bytes. None means that there is no room for them.
    #[inline(always)]
    fn flush(&mut self) -> Option<()> {
        let n = self.n as usize / 8;
        let bytes = self.bits.to_le_bytes();
        if let Some(room) = self.out.get_mut(self.at..).and_then(<[u8]>::first_chunk_mut) {
            *room = bytes;
        } else {
            self.out.get_mut(self.at..self.at + n)?.copy_from_slice(&bytes[..n]);
        }
        self.at += n;
        self.bits >>= 8 * n;
        self.n %= 8;
        Some(())
    }

    /// Fill the last byte with zeros.
    #[inline(always)]
    fn finish_byte(&mut self) -> Option<()> {
        self.flush()?;
        self.n = self.n.next_multiple_of(8);
        self.flush()
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) -> Option<()> {
        self.out.get_mut(self.at..self.at + bytes.len())?.copy_from_slice(bytes);
        self.at += bytes.len();
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_equal_bytes_everywhere() {
        // All differences that a byte can have, beside equal and other ones.
        for other in 0..=255 {
            for i in 0..64 {
                let a: [u8; 64] = array::from_fn(|k| (k * k) as u8);
                let mut b = a;
                b[i] ^= other;
                b[(i + 1) % 64] ^= 128;
                b[(i + 9) % 64] ^= 1;
                let expected = (0..64).fold(0, |bits, k| bits | u64::from(a[k] == b[k]) << k);
                assert_eq!(
                    (equal_bytes(&a, &b), portable_equal_bytes(&a, &b)),
                    (expected, expected)
                );
            }
        }
    }
}
