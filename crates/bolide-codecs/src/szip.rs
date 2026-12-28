//! The lossless code of CCSDS 121.0, as the library szip writes it.

use crate::bits::Bits;
use crate::{Result, damaged, unshuffle};

/// The number that stands for "all blocks up to the end of the segment are 0".
const REST_OF_SEGMENT: u32 = 5;

/// How numbers were packed with szip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Szip {
    /// Bits of a number, from 1 to 32, or 64. Those of 32 and 64 bits are packed as bytes: first all first bytes, then
    /// all second bytes, and so on.
    pub bits: usize,
    /// How many numbers share one way to write them. That is an even number up to 256.
    pub block: usize,
    /// How many numbers belong together, which are up to 4096 blocks. The code continues to the end of the last block
    /// of a line.
    pub line: usize,
    /// Whether only the distance of each number to the one before was packed.
    pub has_differences: bool,
    /// Whether the numbers that come out have their high byte first. They have 1, 2 or 4 bytes. It means nothing for
    /// those of 32 and 64 bits.
    pub is_big: bool,
}

impl Szip {
    /// Unpacks as many numbers as fill `out`, which has room for whole ones only.
    pub fn unpack(&self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let &Szip {
            bits,
            block,
            line,
            has_differences,
            is_big,
        } = self;
        let is_possible = (1..=32).contains(&bits) || bits == 64;
        if !is_possible || block == 0 || block > 256 || block % 2 == 1 || line == 0 || line > 4096 * block {
            return damaged("szip has impossible parameters");
        }
        let planes = if bits == 32 || bits == 64 { bits / 8 } else { 1 };
        if planes > 1 {
            let mut sorted = vec![0; out.len()];
            Code {
                bits: 8,
                block,
                line,
                has_differences,
            }
            .undo::<1>(packed, &mut sorted, false)?;
            return unshuffle(planes, &sorted, out);
        }
        let code = Code {
            bits: bits as u32,
            block,
            line,
            has_differences,
        };
        match bits {
            ..=8 => code.undo::<1>(packed, out, is_big)?,
            9..=16 => code.undo::<2>(packed, out, is_big)?,
            _ => code.undo::<4>(packed, out, is_big)?,
        }
        Ok(out.len())
    }
}

struct Code {
    bits: u32,
    block: usize,
    line: usize,
    has_differences: bool,
}

impl Code {
    fn undo<const SIZE: usize>(&self, data: &[u8], out: &mut [u8], is_big: bool) -> Result<()> {
        let mut input = Bits::new(data);
        if !out.len().is_multiple_of(SIZE) {
            return damaged("szip has a part of a number");
        }
        let blocks = self.line.div_ceil(self.block);
        let mut segment = vec![0; blocks * self.block];
        for out in out.chunks_mut(self.line * SIZE) {
            let needed = out.len().div_ceil(SIZE).div_ceil(self.block);
            self.segment(&mut input, &mut segment, blocks, needed)?;
            if self.has_differences {
                self.add_up(&mut segment);
            }
            for (out, number) in out.as_chunks_mut::<SIZE>().0.iter_mut().zip(&segment) {
                if is_big {
                    out.copy_from_slice(&number.to_be_bytes()[4 - SIZE..]);
                } else {
                    out.copy_from_slice(&number.to_le_bytes()[..SIZE]);
                }
            }
            input.check()?;
        }
        Ok(())
    }

    /// Reads the first `needed` blocks of a segment, and leaves zeros in the others.
    fn segment(&self, input: &mut Bits<'_>, out: &mut [u32], blocks: usize, needed: usize) -> Result<()> {
        let choice = if self.bits > 16 {
            5
        } else if self.bits > 8 {
            4
        } else {
            3
        };
        let last = (1 << choice) - 1;
        let mut at = 0;
        while at < needed {
            let first = usize::from(at == 0 && self.has_differences);
            let numbers = &mut out[at * self.block..(at + 1) * self.block];
            let id = input.get(choice) as u32;
            if id == last {
                numbers
                    .iter_mut()
                    .for_each(|number| *number = input.get(self.bits) as u32);
                at += 1;
                continue;
            }
            let is_pairs = id == 0 && input.get(1) == 1;
            if first == 1 {
                numbers[0] = input.get(self.bits) as u32;
            }
            if id > 0 {
                let low = id - 1;
                for number in &mut numbers[first..] {
                    *number = input.zeros().checked_shl(low).unwrap_or(0);
                }
                for number in &mut numbers[first..] {
                    *number = number.wrapping_add(input.get(low) as u32);
                }
            } else if is_pairs {
                let mut i = first;
                while i < self.block {
                    let (one, two) = pair(input.zeros())?;
                    if i % 2 == 0 {
                        numbers[i] = one;
                        i += 1;
                    }
                    numbers[i] = two;
                    i += 1;
                }
            } else {
                let count = match input.zeros().saturating_add(1) {
                    REST_OF_SEGMENT => (blocks - at).min(64 - at % 64),
                    count if count > REST_OF_SEGMENT => count as usize - 1,
                    count => count as usize,
                };
                if count > blocks - at {
                    return damaged("szip has more numbers than fit into a line");
                }
                out[at * self.block + first..(at + count) * self.block].fill(0);
                at += count;
                continue;
            }
            at += 1;
        }
        out[at * self.block..].fill(0);
        Ok(())
    }

    /// Numbers were written as the distance to the one before, with the sign in the lowest bit, and folded where one
    /// of the directions has no room left.
    fn add_up(&self, numbers: &mut [u32]) {
        let most = if self.bits == 32 {
            u32::MAX
        } else {
            (1 << self.bits) - 1
        };
        let mut last = numbers[0];
        for number in &mut numbers[1..] {
            let distance = *number;
            let half = distance / 2 + distance % 2;
            let folded = if last > most / 2 { most } else { 0 };
            last = if half <= folded ^ last {
                last.wrapping_add(distance >> 1 ^ (distance & 1).wrapping_neg())
            } else {
                folded ^ distance
            };
            *number = last;
        }
    }
}

/// Two small numbers that were written as one.
fn pair(code: u32) -> Result<(u32, u32)> {
    let mut start = 0;
    for sum in 0..13 {
        if code <= start + sum {
            return Ok((sum - (code - start), code - start));
        }
        start += sum + 1;
    }
    damaged("szip has an impossible pair of numbers")
}
