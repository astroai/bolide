//! The streams of a file, whose blocks several threads unpack.
//!
//! A block begins at any bit, but always with the same 48 bits, which are hardly ever there by accident. So one can
//! find the next blocks before the one in front of them is unpacked. Each has a checksum of its own, and all of it is
//! only taken if one block ends where the next one begins.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use super::unpack::{Bits, STEP, read_and_write, walk};

/// The first bits of a block, and how many these are together with its checksum.
const MAGIC: u64 = 0x3141_5926_5359;
const START: usize = 48 + 32;
/// The most bytes in a block of any stream, before runs become longer.
const LARGEST: usize = 9 * STEP;
/// What only looks like a block may not take more memory than this. One with longer runs has to wait for its turn.
const MOST_AHEAD: usize = 4 * LARGEST;

/// Does some work for each number below another one, on any threads, and comes back when all of it is done.
pub type Run<'r> = &'r dyn Fn(usize, &(dyn Fn(usize) + Sync));

/// Put the content of all streams that follow each other here behind `out`, with up to `at_once` blocks at the same
/// time. Returns how many bytes these streams have. It ends before the first one that is damaged, or unusual, as those
/// from before 1997 can be.
pub fn unpack_together(packed: &[u8], at_once: usize, run: Run, out: &mut Vec<u8>) -> usize {
    let mut blocks = Blocks {
        packed,
        at_once,
        starts: VecDeque::new(),
        searched: 0,
        done: VecDeque::new(),
        spare: Mutex::default(),
    };
    let mut read = 0;
    loop {
        let (mut bits, before) = (Bits::at(packed, 8 * read), out.len());
        let end = walk(&mut bits, |bits, size, expected| {
            let start = 8 * packed.len() - bits.left() - START;
            let found = blocks
                .at(start, run)
                .filter(|found| found.expected == expected && found.size <= size)?;
            *bits = Bits::at(packed, found.end);
            out.try_reserve(found.bytes.len()).ok()?;
            out.extend_from_slice(&found.bytes);
            Some(())
        });
        if end.is_none() {
            out.truncate(before);
            return read;
        }
        read = packed.len() - bits.left() / 8;
    }
}

/// Blocks that are unpacked before their turn.
struct Blocks<'a> {
    packed: &'a [u8],
    at_once: usize,
    /// The bits at which others can begin, and up to which byte somebody has looked for them.
    starts: VecDeque<usize>,
    searched: usize,
    done: VecDeque<(usize, Option<Found>)>,
    /// Memory for the next ones.
    spare: Mutex<Vec<Vec<u32>>>,
}

/// A block that has passed its checksum.
struct Found {
    bytes: Vec<u8>,
    expected: u32,
    /// How many bytes it has before runs become longer, and the bit behind its end.
    size: usize,
    end: usize,
}

impl Blocks<'_> {
    /// The block that begins at this bit. The others that come next are unpacked at the same time.
    fn at(&mut self, start: usize, run: Run) -> Option<Found> {
        while let Some((at, found)) = self.done.pop_front() {
            match found {
                Some(found) if at == start => return Some(found),
                // Its turn has come, and there is no reason to stop early any more.
                None if at == start => return self.unpack(start, usize::MAX),
                _ => {}
            }
        }
        self.starts.retain(|&at| at > start);
        while self.starts.len() + 1 < self.at_once && self.searched < self.packed.len() {
            self.search(start);
        }
        let others = self.starts.len().min(self.at_once.saturating_sub(1));
        let starts: Vec<usize> = std::iter::once(start).chain(self.starts.drain(..others)).collect();
        let done: Vec<Mutex<Option<Found>>> = starts.iter().map(|_| Mutex::default()).collect();
        run(starts.len(), &|i| {
            let found = self.unpack(starts[i], if i == 0 { usize::MAX } else { MOST_AHEAD });
            *done[i].lock().unwrap_or_else(PoisonError::into_inner) = found;
        });
        let done = done
            .into_iter()
            .map(|found| found.into_inner().unwrap_or_else(PoisonError::into_inner));
        self.done = starts.into_iter().zip(done).collect();
        self.done.pop_front()?.1
    }

    /// Look for blocks behind this bit in the next bytes.
    fn search(&mut self, start: usize) {
        const AT_ONCE: usize = 1 << 16;
        let from = self.searched.max(start / 8);
        let end = self.packed.len().min(from + AT_ONCE);
        let starts = starts(self.packed, from..end);
        self.starts.extend(starts.filter(|&at| at > start));
        self.searched = end;
    }

    /// Unpack the block that begins at this bit, if it does and has no more than `most` bytes.
    fn unpack(&self, start: usize, most: usize) -> Option<Found> {
        let mut bits = Bits::at(self.packed, start + 48);
        let expected = bits.take(32)?;
        let block = self.spare.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let (mut block, mut bytes) = (block.unwrap_or_default(), Vec::new());
        let is_right = read_and_write(&mut bits, LARGEST, expected, most, &mut block, &mut bytes).is_some();
        let size = block.len();
        self.spare.lock().unwrap_or_else(PoisonError::into_inner).push(block);
        is_right.then(|| Found {
            bytes,
            expected,
            size,
            end: 8 * self.packed.len() - bits.left(),
        })
    }
}

/// All bits in these bytes at which [`MAGIC`] begins.
fn starts(packed: &[u8], bytes: std::ops::Range<usize>) -> impl Iterator<Item = usize> {
    /// For the third byte from the one where it begins: at which of the eight bits of that one it can be.
    const POSSIBLE: [u8; 256] = {
        let (mut possible, mut bit) = ([0; 256], 0);
        while bit < 8 {
            possible[(MAGIC >> (24 + bit)) as usize & 0xff] |= 1 << bit;
            bit += 1;
        }
        possible
    };
    let possible = move |byte: usize| packed.get(byte + 2).map_or(0, |&third| POSSIBLE[usize::from(third)]);
    bytes.filter(move |&byte| possible(byte) != 0).flat_map(move |byte| {
        let bits = (0..8).filter(move |bit| possible(byte) >> bit & 1 == 1);
        bits.map(move |bit| 8 * byte + bit).filter(|&at| {
            let mut bits = Bits::at(packed, at);
            bits.take(24) == Some((MAGIC >> 24) as u32) && bits.take(24) == Some(MAGIC as u32 & 0xff_ffff)
        })
    })
}
