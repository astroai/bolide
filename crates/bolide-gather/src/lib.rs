//! Reads many small pieces of a file into one piece of memory, with as few and as short reads as make sense.
//!
//! Somebody who knows a format says where its values are: [`Block`]s of a file that repeat at fixed distances, as they
//! do in tiles, chunks and the rows of tables. How they are read does not depend on the format, and is decided here:
//! pieces that lie close together come with one read, long ones go straight to their place, and a slow disk hears of
//! all of them before the first one is needed.
//!
//! The file here has an array of 1000 rows and 1000 columns, and we want three numbers from each of two rows:
//!
//! ```
//! use std::sync::Arc;
//!
//! use bolide_base::{Array, DType};
//! use bolide_gather::{Block, Disk, Encoding, Gather, Goal, Origin};
//!
//! # let path = std::env::temp_dir().join(format!("gather-example-{}", std::process::id()));
//! let numbers: Vec<u8> = (0..1_000_000u32).flat_map(u32::to_be_bytes).collect();
//! std::fs::write(&path, numbers).unwrap();
//!
//! // From row 500 and column 400 on, and again one row later, which goes behind the first three.
//! let mut block = Block::run(0, 500 * 1000 + 400, 0, 3);
//! block.repeat(2, 1000, 3);
//!
//! let file: Arc<dyn Origin> = Arc::new(Disk::open(&path)?);
//! let mut array = Array::new(DType::UInt32, &[2, 3])?;
//! // Each number has four bytes, and in this file the highest one comes first.
//! let encoding = Encoding::Plain { size: 4, swapped: cfg!(target_endian = "little").then_some(4) };
//! let mut gather = Gather::new(&file, encoding, Goal::Read(array.bytes_mut()));
//! gather.add(block)?;
//! gather.finish()?;
//! assert_eq!(array.numbers::<u32>(), [500400, 500401, 500402, 501400, 501401, 501402]);
//! # std::fs::remove_file(path).unwrap();
//! # Ok::<_, bolide_base::Error>(())
//! ```
//!
//! [`Disk`] is a file on a disk. What is in memory is a [`Bytes`](bolide_base::file::Bytes), and a file on a server, or any
//! other [`Source`], becomes an [`Origin`] within a [`Timed`](bolide_base::slow::Timed).
//!
//! If another program may write to the file meanwhile, do all of it within [`Kept::steady`], or within
//! [`steady`](mod@bolide_base::steady).

mod disk;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::thread;

use bolide_base::file::check;
use bolide_base::slow::{Soon, Together, WINDOW, is_slow};
use bolide_base::{Error, Result, Source, pool, stores};
use bolide_pack::wide::{Work, with_wide_vectors};
pub use disk::{Disk, Goal, Kept, Origin, Plan, in_order, past_the_cache};
use smallvec::{SmallVec, smallvec};

/// The most bytes that are read at once. What happens to them next should find them in the processor's cache.
const LONGEST: u64 = 1 << 19;
/// A longer piece becomes several, so that a slow disk can be asked for one after the other.
const LONG: u64 = 1 << 23;
/// Pieces of this length are read straight to where they belong.
const DIRECT: u64 = 1 << 13;
/// If the blocks of a file go over so many bytes, they are not read. The system shows the file, if they are in memory. For
/// less, that takes longer than to copy everything.
const SHOWN: u64 = 1 << 16;
/// To copy so many bytes takes as long as to ask for a few.
const PAGE: u64 = 1 << 12;
/// What is between two pieces is read as well when they are closer than this, because one more read takes as long as
/// so many bytes.
const GAP: u64 = 1 << 14;
/// A slow disk is asked for pieces together that are closer than this, until they are so long.
const FAR_GAP: u64 = 1 << 18;
const QUESTION: u64 = 1 << 18;
/// To begin with a loop takes as long as so many steps of it. So a longer loop runs inside of a shorter one, as long as
/// it stays in the caches of the processor.
const FEW: usize = 8;
/// No file is longer. Two places below this can be added to each other without a second thought.
const END: u64 = 1 << 62;
/// So many blocks are looked at together, or more if that gives a slow disk enough to do.
const MOST_BLOCKS: usize = 1 << 12;
const MOST_SLOW_BLOCKS: usize = 1 << 15;

/// How a value is written in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Bytes as they are, or turned around.
    Plain {
        /// So many bytes for each value.
        size: usize,
        /// The file has the bytes in the other order than this machine, in every word of so many bytes. A complex
        /// number has two words. If rows of a file can have any length, count its values in bytes, so with a size of 1
        /// and words of 8 bytes for a number of 64 bits. Every run then has whole words.
        swapped: Option<usize>,
    },
    /// A bit, the lowest one of a byte first. In memory it takes a byte.
    Bits,
}

impl Encoding {
    /// The bytes of a value in memory.
    pub fn size(self) -> usize {
        match self {
            Encoding::Plain { size, .. } => size,
            Encoding::Bits => 1,
        }
    }

    /// The bytes in the file that hold the values from `first` on.
    fn bytes(self, first: u64, n: u64) -> (u64, u64) {
        match self {
            Encoding::Plain { size, .. } => (first * size as u64, (first + n) * size as u64),
            Encoding::Bits => (first / 8, (first + n).div_ceil(8)),
        }
    }
}

/// Something that comes several times, always as far from the one before.
#[derive(Clone, Copy, Debug)]
pub struct Repeat {
    /// How often it comes.
    pub count: usize,
    /// So many values lie between the beginnings of two of them in the file.
    pub from: u64,
    /// The same in memory.
    pub to: usize,
}

/// Values in a row, and how they repeat. All places are counted in values, and not in bytes.
#[derive(Clone, Debug)]
pub struct Block {
    /// The byte of the file from which values are counted.
    pub base: u64,
    /// The first value after that.
    pub from: u64,
    /// The first value in memory.
    pub to: usize,
    /// So many values follow each other.
    pub run: usize,
    /// How that comes again.
    pub repeats: SmallVec<[Repeat; 3]>,
}

impl Block {
    /// A block without repeats.
    pub fn run(base: u64, from: u64, to: usize, run: usize) -> Block {
        Block {
            base,
            from,
            to,
            run,
            repeats: SmallVec::new(),
        }
    }

    /// Repeat everything so far. What follows directly, in the file and in memory, makes the run longer instead.
    ///
    /// Any number can come from a damaged file. If that makes places that no file has, [`Gather::add`] says so.
    pub fn repeat(&mut self, count: usize, from: u64, to: usize) {
        if count == 1 {
            return;
        }
        match self.repeats.last_mut() {
            None if from == self.run as u64 && to == self.run => self.run = self.run.saturating_mul(count),
            Some(last)
                if last.from.checked_mul(last.count as u64) == Some(from)
                    && last.to.checked_mul(last.count) == Some(to) =>
            {
                last.count = last.count.saturating_mul(count);
            }
            _ => self.repeats.push(Repeat { count, from, to }),
        }
    }

    /// Whether the other one is the next step of the same repeat, or can be the first step of a new one.
    fn goes_on_with(&self, next: &Block) -> bool {
        self.run == next.run
            && self.base == next.base
            && next.repeats.is_empty()
            && match self.repeats[..] {
                [] => next.from >= self.from + self.run as u64 && next.to >= self.to + self.run,
                [Repeat { count, from, to }] => {
                    next.from == self.from + count as u64 * from && next.to == self.to + count * to
                }
                _ => false,
            }
    }

    fn go_on_with(&mut self, next: &Block) {
        match self.repeats.first_mut() {
            Some(repeat) => repeat.count += 1,
            None => self.repeats.push(Repeat {
                count: 2,
                from: next.from - self.from,
                to: next.to - self.to,
            }),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.repeats.iter().fold(self.run, |all, repeat| all * repeat.count)
    }

    /// The bytes of a file from the first value to the last one, if there can be a file and a memory that have them
    /// all.
    fn place(&self, encoding: Encoding) -> Option<(u64, u64)> {
        let (mut from, mut to) = (self.from.checked_add(self.run as u64)?, self.to.checked_add(self.run)?);
        for repeat in &self.repeats {
            // Also the distance of one that comes only once has to be a number of bytes.
            repeat.from.checked_mul(encoding.size() as u64)?;
            repeat.to.checked_mul(encoding.size())?;
            let steps = repeat.count.checked_sub(1)?;
            from = from.checked_add(repeat.from.checked_mul(steps as u64)?)?;
            to = to.checked_add(repeat.to.checked_mul(steps)?)?;
        }
        isize::try_from(to.checked_mul(encoding.size())?).ok()?;
        if from > END {
            return None;
        }
        let (start, end) = match encoding {
            Encoding::Plain { size, .. } => (self.from.checked_mul(size as u64)?, from.checked_mul(size as u64)?),
            Encoding::Bits => (self.from / 8, from.div_ceil(8)),
        };
        let end = self.base.checked_add(end).filter(|&end| end <= END)?;
        Some((self.base + start, end))
    }

    /// Values from the first to the last one, with everything in between.
    fn extent(&self) -> u64 {
        self.run as u64
            + self
                .repeats
                .iter()
                .map(|repeat| (repeat.count as u64 - 1) * repeat.from)
                .sum::<u64>()
    }
}

/// A block, with its first byte in the file and the one behind its last.
type Placed = (u64, u64, Block);

/// Collects blocks, and reads those together that lie close to each other.
///
/// Give it the blocks in the order of the file as far as you can. It sorts them, but only some thousand at a time.
///
/// Whoever wants many small boxes of a file should give all of them to one, or about a megabyte to each, and not make
/// one for each box. Then it counts what all of them take, and asks only once whether the system can show them the
/// file. For 256 boxes of 16 x 16 x 16 numbers, that took half of the time and 36 reads in place of 1074.
pub struct Gather<'a> {
    source: &'a Arc<dyn Origin>,
    encoding: Encoding,
    goal: Goal<'a>,
    /// Blocks that are read together soon.
    blocks: Vec<Placed>,
    scratch: Vec<u8>,
}

impl<'a> Gather<'a> {
    /// For blocks of one file, whose values are all written in the same way.
    pub fn new(source: &'a Arc<dyn Origin>, encoding: Encoding, goal: Goal<'a>) -> Self {
        Gather {
            source,
            encoding,
            goal,
            blocks: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Take one more block. It is read now or later, together with others.
    ///
    /// The place of a block in the file can come from the file itself, and is checked. Its place in memory is yours,
    /// and has to be in the memory of the [`Goal`]: anything else is an error or a panic, but never a write behind the
    /// end.
    pub fn add(&mut self, mut block: Block) -> Result<()> {
        if block.run == 0 || block.repeats.iter().any(|repeat| repeat.count == 0) {
            return Ok(());
        }
        block.repeats.retain(|repeat| repeat.count > 1);
        // The order says nothing about the values, but the steps below begin with the widest one.
        if !block.repeats.is_sorted_by_key(|repeat| repeat.from) {
            block.repeats.sort_by_key(|repeat| repeat.from);
        }
        let (start, end) = block.place(self.encoding).ok_or_else(outside)?;
        check(&(start..end), self.source.size())?;
        if let Some((first, last_end, last)) = self.blocks.last_mut() {
            // The next tile often goes on where the last one ended.
            let is_next = last.repeats.is_empty() && block.repeats.is_empty() && last.to + last.run == block.to;
            let is_plain = matches!(self.encoding, Encoding::Plain { .. });
            if is_plain && is_next && *last_end - *first < LONG && *last_end == start {
                last.run += block.run;
                *last_end = end;
                return Ok(());
            }
            // Rows of a table often alternate with others in the same way for a long time.
            if last.goes_on_with(&block) && end <= *last_end + GAP && end - *first <= LONGEST {
                last.go_on_with(&block);
                *last_end = end;
                return Ok(());
            }
        }
        let extent = block.extent();
        if let Some(widest) = block.repeats.last().copied() {
            // Between two steps can be much that nobody wants. Then every step is a read of its own.
            let inner = extent - (widest.count as u64 - 1) * widest.from;
            let is_sparse = self.encoding.bytes(0, widest.from.saturating_sub(inner)).1 > GAP;
            let steps = if is_sparse {
                1
            } else {
                (LONGEST / self.encoding.bytes(0, widest.from).1.max(1)).max(1)
            };
            if is_sparse || end - start > LONGEST && steps < widest.count as u64 {
                block.repeats.pop();
                for first in (0..widest.count).step_by(steps as usize) {
                    let mut part = block.clone();
                    part.from += first as u64 * widest.from;
                    part.to += first * widest.to;
                    part.repeat((steps as usize).min(widest.count - first), widest.from, widest.to);
                    self.add(part)?;
                }
                return Ok(());
            }
        }
        let most = match self.encoding {
            Encoding::Plain { size, swapped } => whole_words(LONG as usize / size.max(1), swapped),
            // Without the last byte, because the first and the last one can be shared with other runs.
            Encoding::Bits => (LONGEST as usize - 1) * 8,
        };
        if block.repeats.is_empty() && block.run > most {
            for first in (0..block.run).step_by(most) {
                let run = most.min(block.run - first);
                self.add(Block::run(block.base, block.from + first as u64, block.to + first, run))?;
            }
            return Ok(());
        }
        self.blocks.push((start, end, block));
        let n = self.blocks.len();
        if n.is_multiple_of(MOST_BLOCKS) && (n >= MOST_SLOW_BLOCKS || !is_slow()) {
            return self.flush();
        }
        Ok(())
    }

    /// Read what is left. Nothing is complete before that.
    pub fn finish(mut self) -> Result<()> {
        self.flush()
    }

    fn flush(&mut self) -> Result<()> {
        let mut blocks = std::mem::take(&mut self.blocks);
        if !blocks.is_sorted_by_key(|block| block.0) {
            blocks.sort_by_key(|block| block.0);
        }
        let (out, is_past) = match &mut self.goal {
            Goal::Read(out) => (&mut **out, false),
            Goal::Past(out) => (&mut **out, true),
            Goal::Ask => {
                self.ask(&blocks);
                return Ok(());
            }
            Goal::Plan(plan, start) => {
                plan.add(self.source, self.encoding, *start, blocks);
                return Ok(());
            }
        };
        let (source, encoding, scratch) = (self.source, self.encoding, &mut self.scratch);
        let read = read(&**source, encoding, &blocks, out, is_past, scratch);
        source.check()?;
        read?;
        blocks.clear();
        self.blocks = blocks;
        Ok(())
    }

    fn ask(&self, blocks: &[Placed]) {
        let mut together = Together::new(|range| self.source.prepare(range));
        let mut left = WINDOW;
        for (_, range) in questions(blocks) {
            left = left.saturating_sub(range.end - range.start);
            together.add(range);
            if left == 0 {
                break;
            }
        }
        together.finish();
    }
}

/// Read blocks, which are in order, into `out`.
fn read(
    source: &dyn Origin,
    encoding: Encoding,
    blocks: &[Placed],
    out: &mut [u8],
    is_past: bool,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let questions = questions(blocks);
    let bytes = questions.iter().map(|(_, range)| range.end - range.start).sum();
    let ranges = |i: usize, each: &mut dyn FnMut(Range<u64>)| each(questions[i].1.clone());
    let span = blocks.first().zip(blocks.last()).map(|(first, last)| first.0..last.1);
    let span = span.filter(|span| span.end - span.start >= SHOWN && !is_slow());
    let span = span.filter(|span| {
        let (reads, parts) = costs(encoding, blocks);
        // What goes past the caches takes one copy less if the system shows it.
        is_past || reads > 0 && source.pays_to_look(span, reads, parts)
    });
    let look = span.and_then(|span| source.look(span));
    let soon = Soon::of_copies(source, questions.len(), bytes, &ranges);
    let (mut i, mut question) = (0, 0);
    while let Some(&(start, end, ref first)) = blocks.get(i) {
        check(&(start..end), source.size())?;
        while questions.get(question + 1).is_some_and(|next| next.0 <= i) {
            question += 1;
        }
        soon.ask(question);
        if let Encoding::Plain { size, swapped } = encoding
            && first.repeats.is_empty()
            && end - start >= DIRECT
        {
            let to = first.to * size..(first.to + first.run) * size;
            let (out, mut at) = (out.get_mut(to).ok_or_else(outside)?, start);
            if let (true, Some(look)) = (is_past, &look) {
                copy_past(&look.bytes()[start as usize..end as usize], swapped, out);
                i += 1;
                continue;
            }
            for part in out.chunks_mut(whole_words(LONGEST as usize, swapped)) {
                source.read_once(part, at)?;
                swap(part, swapped);
                at += part.len() as u64;
            }
            i += 1;
            continue;
        }
        let (mut n, mut range) = (1, start..end);
        for (next, next_end, _) in &blocks[i + 1..] {
            if !is_close(&range, *next, *next_end) {
                break;
            }
            range.end = range.end.max(*next_end);
            n += 1;
        }
        let length = check(&range, source.size())?;
        let bytes = match &look {
            Some(look) => &look.bytes()[start as usize..range.end as usize],
            None => {
                if scratch.len() < length {
                    scratch.resize(length, 0);
                }
                source.read_once(&mut scratch[..length], start)?;
                &scratch[..length]
            }
        };
        for (_, _, block) in &blocks[i..i + n] {
            scatter(bytes, start, block, encoding, out)?;
        }
        i += n;
    }
    if let Some(look) = look {
        look.check()?;
    }
    Ok(())
}

/// What it takes to read blocks, as so many reads of a few bytes, and in how many parts of a file they lie at most.
/// Long pieces do not count, because they are read in any case.
fn costs(encoding: Encoding, blocks: &[Placed]) -> (u64, u64) {
    let (mut reads, mut parts) = (0_u64, 0_u64);
    for (start, end, block) in blocks {
        let extent = end - start;
        let count = |count: u64, repeat: &Repeat| count.saturating_mul(repeat.count as u64);
        let count = block.repeats.iter().fold(block.run as u64, count);
        let wanted = match encoding {
            Encoding::Plain { size, .. } => count.saturating_mul(size as u64),
            Encoding::Bits => count / 8,
        };
        if block.repeats.is_empty() && extent >= DIRECT {
            continue;
        }
        // A read brings what lies between the pieces, too, and that takes as long as another read for each page.
        reads = reads.saturating_add(1 + extent.saturating_sub(wanted) / PAGE);
        parts = parts.saturating_add(extent.div_ceil(SHOWN));
    }
    (reads, parts)
}

/// Whether one read should bring this range and the next block, because the gap between them is short, and both
/// together are not too long.
fn is_close(range: &Range<u64>, start: u64, end: u64) -> bool {
    start <= range.end.saturating_add(GAP) && end.max(range.end) - range.start <= LONGEST
}

/// What a slow disk is asked for, and which block is the first one of each question. Blocks can be a few bytes long,
/// and one question for each of them would be too many.
fn questions(blocks: &[Placed]) -> SmallVec<[(usize, Range<u64>); 2]> {
    let mut questions: SmallVec<[(usize, Range<u64>); 2]> = SmallVec::new();
    for (i, &(start, end, _)) in blocks.iter().enumerate() {
        let mut from = start;
        if let Some((_, last)) = questions.last_mut() {
            if last.end - last.start < QUESTION && start <= last.end.saturating_add(FAR_GAP) {
                last.end = last.end.max(end);
                continue;
            }
            // Short gaps are read as well.
            if start <= last.end.saturating_add(GAP) {
                from = start.min(last.end);
            }
        }
        questions.push((i, from..end));
    }
    questions
}

/// Calls `read` with each part, on several threads and in order. While reads are slow, `ask` gets the numbers of parts
/// that come soon, and gives the system a hint. Every part is about so many bytes of a file.
pub fn each_part<T: Send>(
    parts: Vec<T>,
    bytes: usize,
    threads: usize,
    ask: impl Fn(usize) + Sync,
    read: impl Fn(T) -> Result<()> + Sync,
) -> Result<()> {
    let soon = Soon::of_each(parts.len(), (parts.len() as u64).saturating_mul(bytes as u64), &ask);
    pool::run_each(parts.into_iter().enumerate().collect(), threads, |(i, part)| {
        soon.ask(i);
        read(part)
    })
}

/// Runs `work` while another thread asks for files that are needed soon. On some storage that takes as long as to read
/// them, even with many questions at once. Without another thread, nobody asks.
pub fn meanwhile<T>(ask: impl FnOnce() + Send, work: impl FnOnce() -> T) -> T {
    thread::scope(|scope| {
        let other = thread::Builder::new().spawn_scoped(scope, ask);
        let made = work();
        // At the end of the scope, this thread would park, which a child process on macOS cannot always do. See
        // `bolide_base::lock::Awaited`.
        if let Ok(other) = other {
            other.join().unwrap_or_else(|panic| resume_unwind(panic));
        }
        made
    })
}

/// The next lower number that has whole words, or a single one.
fn whole_words(n: usize, swapped: Option<usize>) -> usize {
    let word = swapped.unwrap_or(1).max(1);
    (n / word).max(1).saturating_mul(word)
}

fn outside() -> Error {
    Error::File("this file is damaged: some of its values would lie outside of it, or of their array".into())
}

/// Copy a block from `bytes`, which start at the byte `start` of the file, to where it belongs.
pub fn scatter(bytes: &[u8], start: u64, block: &Block, encoding: Encoding, out: &mut [u8]) -> Result<()> {
    if block.repeats.iter().any(|repeat| repeat.count == 0) {
        return Ok(());
    }
    block.place(encoding).ok_or_else(outside)?;
    if block.repeats.is_empty() {
        return scatter_run(bytes, start, block, encoding, out);
    }
    let mut repeats = block.repeats.clone();
    if let [first, second, ..] = &mut repeats[..]
        && first.count < FEW
        && first.count < second.count
        && encoding.bytes(0, second.from * second.count as u64).1 <= LONGEST
    {
        std::mem::swap(first, second);
    }
    let (inner, outer) = (repeats[0], &repeats[1..]);
    // Counts through the outer repeats like an odometer.
    let mut place: SmallVec<[usize; 4]> = smallvec![0; outer.len()];
    let (mut from, mut to) = (block.from, block.to);
    loop {
        match encoding {
            Encoding::Plain { size, swapped } => {
                let from = (block.base + from * size as u64)
                    .checked_sub(start)
                    .ok_or_else(outside)? as usize;
                let bytes = bytes.get(from..).ok_or_else(outside)?;
                let out = out.get_mut(to * size..).ok_or_else(outside)?;
                let steps = (inner.count, inner.from as usize * size, inner.to * size);
                copy(bytes, out, block.run * size, swapped, steps).ok_or_else(outside)?;
            }
            Encoding::Bits => {
                let base = block.base.checked_sub(start);
                for i in 0..inner.count {
                    let bit = from + i as u64 * inner.from;
                    // The base can be in front of the bytes that were read.
                    let byte = match base {
                        Some(base) => base + bit / 8,
                        None => (bit / 8).checked_sub(start - block.base).ok_or_else(outside)?,
                    };
                    let bytes = bytes.get(byte as usize..).ok_or_else(outside)?;
                    let out = out
                        .get_mut(to + i * inner.to..)
                        .and_then(|out| out.get_mut(..block.run));
                    unpack_bits(bytes, (bit % 8) as u32, out.ok_or_else(outside)?).ok_or_else(outside)?;
                }
            }
        }
        let mut axis = 0;
        loop {
            let Some(repeat) = outer.get(axis) else {
                return Ok(());
            };
            place[axis] += 1;
            if place[axis] < repeat.count {
                (from, to) = (from + repeat.from, to + repeat.to);
                break;
            }
            let steps = std::mem::take(&mut place[axis]) - 1;
            (from, to) = (from - steps as u64 * repeat.from, to - steps * repeat.to);
            axis += 1;
        }
    }
}

/// The same for a block without repeats.
fn scatter_run(bytes: &[u8], start: u64, block: &Block, encoding: Encoding, out: &mut [u8]) -> Result<()> {
    let (first, end) = encoding.bytes(block.from, block.run as u64);
    let place = |byte: u64| (block.base + byte).checked_sub(start).map(|byte| byte as usize);
    let bytes = place(first)
        .zip(place(end))
        .and_then(|(first, end)| bytes.get(first..end));
    let size = encoding.size();
    let out = out.get_mut(block.to * size..(block.to + block.run) * size);
    let (bytes, out) = bytes.zip(out).ok_or_else(outside)?;
    match encoding {
        Encoding::Plain { swapped, .. } => {
            out.copy_from_slice(bytes);
            swap(out, swapped);
        }
        Encoding::Bits => unpack_bits(bytes, (block.from % 8) as u32, out).ok_or_else(outside)?,
    }
    Ok(())
}

/// Copy bytes to a part of a large result, past the processor's caches.
fn copy_past(mut bytes: &[u8], swapped: Option<usize>, out: &mut [u8]) {
    let ends_with_words = |word: usize| matches!(word, 2 | 4 | 8 | 16) && out.as_ptr().addr().is_multiple_of(word);
    match swapped {
        None => return stores::copy(bytes, out),
        Some(word) if ends_with_words(word) => (),
        // Some of the parts below would end within a word.
        Some(_) => {
            out.copy_from_slice(bytes);
            return swap(out, swapped);
        }
    }
    stores::fill(out, |out| {
        let (now, later) = bytes.split_at(out.len());
        out.copy_from_slice(now);
        swap(out, swapped);
        bytes = later;
    });
}

/// Copy `count` pieces of `length` bytes that are `from` and `to` bytes apart, and turn their words around.
fn copy(
    bytes: &[u8],
    out: &mut [u8],
    length: usize,
    swapped: Option<usize>,
    steps: (usize, usize, usize),
) -> Option<()> {
    macro_rules! copy {
        ($($word:literal: $($length:literal)*,)*) => {
            match (swapped.unwrap_or(1).max(1), length) {
                $($(($word, $length) => copy_short::<$length, $word>(bytes, out, steps),)*)*
                $(($word, _) if $word > 1 => with_wide_vectors(Pieces::<$word> { bytes, out, length, steps }),)*
                _ => {
                    for i in 0..steps.0 {
                        let out = out.get_mut(i * steps.2..)?.get_mut(..length)?;
                        out.copy_from_slice(bytes.get(i * steps.1..)?.get(..length)?);
                        swap_words(out, swapped);
                    }
                    Some(())
                }
            }
        };
    }
    copy! {
        1: 1 2 3 4 6 8 12 16 24 32,
        2: 2 4 6 8,
        4: 4 8 12 16,
        8: 8 16 24 32,
        16: 16 32,
    }
}

/// The same for lengths that the compiler knows, which turns every copy into a few instructions.
fn copy_short<const N: usize, const WORD: usize>(
    bytes: &[u8],
    out: &mut [u8],
    (count, from, to): (usize, usize, usize),
) -> Option<()> {
    let copy = |bytes: &[u8], out: &mut [u8]| {
        let mut piece: [u8; N] = *bytes.first_chunk()?;
        swap_words(&mut piece, Some(WORD));
        *out.first_chunk_mut()? = piece;
        Some(())
    };
    if count < FEW || from < N || to < N {
        return (0..count).try_for_each(|i| copy(bytes.get(i * from..)?, out.get_mut(i * to..)?));
    }
    // For many pieces, it pays to cut both into parts that begin with one. Then nobody looks at the length of each.
    let last = count - 1;
    let (bytes, last_bytes) = bytes.split_at_checked(last * from)?;
    let (out, last_out) = out.split_at_mut_checked(last * to)?;
    for (bytes, out) in bytes.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
        copy(bytes, out)?;
    }
    copy(last_bytes, last_out)
}

/// The same for lengths that the compiler does not know, with the widest vectors that this processor has.
struct Pieces<'a, const WORD: usize> {
    bytes: &'a [u8],
    out: &'a mut [u8],
    length: usize,
    steps: (usize, usize, usize),
}

impl<const WORD: usize> Work for Pieces<'_, WORD> {
    type Result = Option<()>;

    #[inline(always)]
    fn run(self) -> Option<()> {
        let (count, from, to) = self.steps;
        for i in 0..count {
            let bytes = self.bytes.get(i * from..)?.get(..self.length)?;
            let out = self.out.get_mut(i * to..)?.get_mut(..self.length)?;
            let ((words, rest), (words_out, rest_out)) = (bytes.as_chunks::<WORD>(), out.as_chunks_mut());
            for (word, out) in words.iter().zip(words_out) {
                let mut word = *word;
                swap_words(&mut word, Some(WORD));
                *out = word;
            }
            rest_out.copy_from_slice(rest);
        }
        Some(())
    }
}

/// Write each piece of `size` bytes `n` times.
pub fn repeat(from: &[u8], size: usize, n: usize, out: &mut [u8]) {
    if size == 0 || n == 0 {
        return;
    }
    match size {
        1 => repeat_short::<1>(from, n, out),
        2 => repeat_short::<2>(from, n, out),
        4 => repeat_short::<4>(from, n, out),
        8 => repeat_short::<8>(from, n, out),
        16 => repeat_short::<16>(from, n, out),
        _ => {
            for (piece, out) in from.chunks(size).zip(out.chunks_mut(size * n)) {
                out.chunks_mut(size).for_each(|out| out.copy_from_slice(piece));
            }
        }
    }
}

/// The same for a size that the compiler knows. A few of these take less time than a call to copy them.
fn repeat_short<const N: usize>(from: &[u8], n: usize, out: &mut [u8]) {
    const FEW: usize = 256;
    let (from, out) = (from.as_chunks::<N>().0, out.as_chunks_mut::<N>().0);
    for (piece, out) in from.iter().zip(out.chunks_mut(n)) {
        let mut done = out.len().min(FEW / N);
        out[..done].fill(*piece);
        // What is there is copied as a whole, which soon is a lot at once.
        while done < out.len() {
            let more = done.min(out.len() - done);
            out.copy_within(..more, done);
            done += more;
        }
    }
}

/// Turn the bytes of every word around. A word can have any number of bytes, and what is left behind the last whole one
/// stays as it is.
pub fn swap(bytes: &mut [u8], word: Option<usize>) {
    struct Swap<'a>(&'a mut [u8], Option<usize>);
    impl Work for Swap<'_> {
        type Result = ();

        #[inline(always)]
        fn run(self) {
            swap_words(self.0, self.1);
        }
    }
    if word.is_some_and(|word| word > 1) {
        with_wide_vectors(Swap(bytes, word));
    }
}

/// The same with the vectors that every processor has, for a few words, or as a part of a longer loop.
#[inline(always)]
fn swap_words(bytes: &mut [u8], word: Option<usize>) {
    macro_rules! turn {
        ($type:ty) => {
            for word in bytes.as_chunks_mut().0 {
                *word = <$type>::from_ne_bytes(*word).swap_bytes().to_ne_bytes();
            }
        };
    }
    match word {
        Some(2) => turn!(u16),
        Some(4) => turn!(u32),
        Some(8) => turn!(u64),
        Some(16) => turn!(u128),
        None | Some(0 | 1) => (),
        Some(word) => bytes.chunks_exact_mut(word).for_each(<[u8]>::reverse),
    }
}

/// What the eight bits of a byte look like as bytes.
const BYTES_OF_BITS: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut i = 0;
    while i < 256 * 8 {
        table[i / 8][i % 8] = ((i / 8) >> (i % 8) & 1) as u8;
        i += 1;
    }
    table
};

/// One byte for every bit, from the bit `first` of the first byte on.
pub fn unpack_bits(bytes: &[u8], first: u32, out: &mut [u8]) -> Option<()> {
    let bytes = bytes.get(..(first as usize + out.len()).div_ceil(8))?;
    let (whole, rest) = out.as_chunks_mut::<8>();
    if first == 0 {
        for (out, &byte) in whole.iter_mut().zip(bytes) {
            *out = BYTES_OF_BITS[byte as usize];
        }
    } else {
        for (out, pair) in whole.iter_mut().zip(bytes.windows(2)) {
            *out = BYTES_OF_BITS[(u16::from_le_bytes([pair[0], pair[1]]) >> first) as usize & 255];
        }
    }
    let done = whole.len() * 8 + first as usize;
    for (i, out) in rest.iter_mut().enumerate() {
        *out = bytes[(done + i) / 8] >> ((done + i) % 8) & 1;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use bolide_base::direct::seems_cached;
    use bolide_base::file::File;
    use bolide_base::slow::{expect_very_slow, timed};

    use super::*;

    struct Memory(Vec<u8>);

    impl Origin for Memory {}
    impl Origin for Far {}

    impl Source for Memory {
        fn size(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_at(&self, out: &mut [u8], offset: u64) -> Result<()> {
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
    }

    /// A small generator of numbers, so that the tests need no other crate.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }

    /// A long file that nobody reads before it was asked for the same bytes.
    #[derive(Default)]
    struct Far(Mutex<Vec<Range<u64>>>);

    impl Source for Far {
        fn size(&self) -> u64 {
            1 << 40
        }
        fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
            let (asked, end) = (self.0.lock().unwrap(), at + out.len() as u64);
            let is_known = |at: u64| asked.iter().any(|range| range.contains(&at));
            // Where one question ends, the next one goes on.
            let ends = asked
                .iter()
                .map(|range| range.end)
                .filter(|at| (at + 1..end).contains(at));
            assert!(
                is_known(at) && is_known(end - 1) && ends.into_iter().all(is_known),
                "{at}..{end}"
            );
            Ok(())
        }
        fn prepare(&self, range: Range<u64>) {
            self.0.lock().unwrap().push(range);
        }
    }

    #[test]
    fn a_slow_disk_is_asked_first_and_with_few_questions() {
        let encoding = Encoding::Plain { size: 1, swapped: None };
        // How many pieces, how long and how far apart they are, and how many questions that makes at most.
        for (count, run, step, most) in [
            (20_000, 500, 2300, 20),
            (5000, 100, 15_000, 20),
            (300, 100_000, 110_000, 20),
            (100, 700_000, 1 << 20, 100),
            (1, 50_000_000, 0, 10),
        ] {
            expect_very_slow();
            let (file, mut out) = (Arc::new(Far::default()), vec![0; count * run]);
            let source: Arc<dyn Origin> = file.clone();
            let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
            (0..count).for_each(|i| gather.add(Block::run(0, (i * step) as u64, i * run, run)).unwrap());
            gather.finish().unwrap();
            let n = file.0.lock().unwrap().len();
            assert!(n <= most, "{n} questions for {count} pieces");
        }
    }

    /// The values that a block names, and their places in memory.
    fn named(block: &Block, encoding: Encoding, bytes: &[u8]) -> Vec<(usize, Vec<u8>)> {
        let mut places = vec![(block.from as usize, block.to)];
        for repeat in block.repeats.iter().rev() {
            let step = |&(from, to): &(usize, usize)| {
                (0..repeat.count).map(move |i| (from + i * repeat.from as usize, to + i * repeat.to))
            };
            places = places.iter().flat_map(step).collect();
        }
        let base = block.base as usize;
        let value = |from: usize| match encoding {
            Encoding::Bits => vec![bytes[base + from / 8] >> (from % 8) & 1],
            Encoding::Plain { size, swapped } => {
                let mut value = bytes[base + from * size..][..size].to_vec();
                value.chunks_mut(swapped.unwrap_or(1)).for_each(<[u8]>::reverse);
                value
            }
        };
        let values = places
            .iter()
            .flat_map(|&(from, to)| (0..block.run).map(move |i| (from + i, to + i)));
        values.map(|(from, to)| (to, value(from))).collect()
    }

    /// What a damaged file says about the places of its values can be any number.
    #[test]
    fn a_question_goes_on_until_it_is_a_quarter_of_a_megabyte() {
        let blocks = |step: u64| (0..40).map(move |i| (i * step, i * step + 100, Block::run(i * step, 0, 0, 100)));
        let asked = |step: u64| questions(&blocks(step).collect::<Vec<_>>());
        // Six blocks have that, and the next question begins with the seventh one.
        let right = |i: usize| (i * 6, i as u64 * 360_000..(i * 6 + 5).min(39) as u64 * 60_000 + 100);
        assert_eq!(asked(60_000).to_vec(), (0..7).map(right).collect::<Vec<_>>());
        // It takes a short gap along, because the read will.
        assert_eq!(asked(10_000)[1], (28, 270_100..390_100));
        assert_eq!(asked(QUESTION + 101).len(), 40);
    }

    #[test]
    fn places_that_no_file_has_are_an_error() {
        const ODD: [u64; 9] = [0, 1, 7, 1 << 20, 1 << 40, 1 << 61, 1 << 62, 1 << 63, u64::MAX];
        let mut random = Random(7);
        let source: Arc<dyn Origin> = Arc::new(Memory(vec![7; 100]));
        let mut count = 0;
        for _ in 0..20_000 {
            let mut odd = || match random.below(3) {
                0 => ODD[random.below(ODD.len())],
                1 => ODD[random.below(ODD.len())].wrapping_sub(random.below(10) as u64),
                _ => random.below(20) as u64,
            };
            let mut block = Block::run(odd(), odd(), odd() as usize, 1 + odd() as usize % 50);
            for _ in 0..odd() % 3 {
                // More steps than that would only take time.
                let count = odd() as usize % 6;
                let (from, to) = (odd(), odd() as usize);
                match odd() % 2 {
                    0 => block.repeats.push(Repeat { count, from, to }),
                    _ => block.repeat(count, from, to),
                }
            }
            let encoding = match odd() % 3 {
                0 => Encoding::Bits,
                1 => Encoding::Plain { size: 1, swapped: None },
                _ => Encoding::Plain {
                    size: 16,
                    swapped: Some(8),
                },
            };
            let (mut out, mut plan) = ([0; 1000], Plan::default());
            for goal in [Goal::Ask, Goal::Plan(&mut plan, 0), Goal::Read(&mut out)] {
                let is_read = matches!(goal, Goal::Read(_));
                let mut gather = Gather::new(&source, encoding, goal);
                // The second one comes behind the first one, or is the same once more.
                let added = gather.add(block.clone()).and_then(|()| gather.add(block.clone()));
                let done = added.and_then(|()| gather.finish());
                count += usize::from(is_read && done.is_ok());
            }
            let _ = scatter(&[7; 100], 0, &block, encoding, &mut out);
        }
        assert!((100..10_000).contains(&count), "{count} of them were right");
    }

    #[test]
    fn rows_that_alternate_with_others_are_one_block() {
        let source: Arc<dyn Origin> = Arc::new(Memory((0..2_240_000).map(|i| (i % 251) as u8).collect()));
        let encoding = Encoding::Plain { size: 1, swapped: None };
        // At the end of a long file, too.
        for first in [0, 2_000_000] {
            let mut out = vec![0; 60_000];
            let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
            for i in 0..10_000 {
                gather.add(Block::run(0, (first + i * 24) as u64, i * 6, 6)).unwrap();
            }
            assert_eq!(gather.blocks.len(), 1);
            gather.finish().unwrap();
            let right = |i: usize| (first + i / 6 * 24 + i % 6) % 251;
            assert!(out.iter().enumerate().all(|(i, value)| usize::from(*value) == right(i)));
        }
    }

    #[test]
    fn every_part_comes_once() {
        let done = Mutex::new(Vec::new());
        let part = |part: usize| {
            done.lock().unwrap().push(part);
            if part == 77 { Err(outside()) } else { Ok(()) }
        };
        each_part((0..50).collect(), 10, 1, |_| {}, part).unwrap();
        assert!(done.lock().unwrap().drain(..).eq(0..50));
        each_part((0..50).collect(), 10, 4, |_| {}, part).unwrap();
        let mut all = std::mem::take(&mut *done.lock().unwrap());
        all.sort_unstable();
        assert!(all.into_iter().eq(0..50));
        for threads in [1, 4] {
            assert!(each_part((0..100).collect(), 10, threads, |_| {}, part).is_err());
        }
    }

    #[test]
    fn pieces_go_past_the_caches_to_any_address() {
        let from: Vec<u8> = (0..300_000_usize).map(|i| ((i * i) >> 7) as u8).collect();
        let mut out = vec![0; from.len() + 100];
        for word in [None, Some(1), Some(2), Some(3), Some(4), Some(8), Some(16), Some(24)] {
            for at in [0, 1, 2, 4, 8, 12, 16, 33, 63, 64] {
                for len in [0, 48, 960, 288_000] {
                    out.fill(0xaa);
                    copy_past(&from[..len], word, &mut out[at..at + len]);
                    let mut right = from[..len].to_vec();
                    right.chunks_mut(word.unwrap_or(1)).for_each(<[u8]>::reverse);
                    assert!(out[at..at + len] == right, "{word:?} at {at}, {len} bytes");
                    assert!(out[..at].iter().chain(&out[at + len..]).all(|&byte| byte == 0xaa));
                }
            }
        }
    }

    /// Bits count from the start of an array, which can be long before the first one that is read.
    #[test]
    fn some_bits_of_a_long_array() {
        let bytes: Vec<u8> = (0..200_000_usize).map(|i| ((i * i) >> 5) as u8).collect();
        let source: Arc<dyn Origin> = Arc::new(Memory(bytes.clone()));
        for from in [5, 1_000_003] {
            let mut block = Block::run(3, from, 1, 10);
            block.repeat(40, 123, 11);
            let mut out = vec![9; 440];
            let mut gather = Gather::new(&source, Encoding::Bits, Goal::Read(&mut out));
            gather.add(block).unwrap();
            gather.finish().unwrap();
            for (i, &found) in out.iter().enumerate() {
                let bit = |column: usize| from as usize + i / 11 * 123 + column;
                let bit = (i % 11).checked_sub(1).map(bit);
                let right = bit.map_or(9, |bit| bytes[3 + bit / 8] >> (bit % 8) & 1);
                assert_eq!(found, right, "{i}");
            }
        }
    }

    #[test]
    fn repeated_pieces_are_the_same_everywhere() {
        let from: Vec<u8> = (0..240).collect();
        for size in [1, 2, 3, 4, 8, 12, 16, 20, 24] {
            for n in [1, 2, 3, 7, 16, 33, 100, 255, 256, 257, 700] {
                let mut out = vec![0; from.len() * n];
                repeat(&from, size, n, &mut out);
                let wanted = from.chunks(size).flat_map(|piece| piece.repeat(n));
                assert!(out.into_iter().eq(wanted), "{size} bytes, {n} times");
            }
        }
    }

    /// There is a loop of its own for the usual lengths, for few and for many of them, and for a short and a long axis.
    #[test]
    fn pieces_of_any_length_and_distance() {
        let bytes: Vec<u8> = (0..200_000_usize).map(|i| ((i * i) >> 7) as u8).collect();
        let short = [(1, 1..35), (2, 1..6), (3, 1..4), (4, 1..6), (8, 1..6), (16, 1..4)];
        for (word, words) in short
            .into_iter()
            .chain([(2, 63..66), (4, 15..18), (8, 19..20), (16, 5..7)])
        {
            for (run, count) in words.flat_map(|n| [1, 7, 8, 30].map(|count| (n * word, count))) {
                for (gap, gap_in_memory, rows) in [(0, 2, 1), (1, 0, 5), (9, 3, 1), (9, 0, 9), (40, 5, 20)] {
                    let mut block = Block::run(1, 2, 3, run);
                    let (from, to) = (run + gap, run + gap_in_memory);
                    block.repeat(count, from as u64, to);
                    block.repeat(rows, (count * from + gap) as u64, count * to);
                    let encoding = Encoding::Plain {
                        size: 1,
                        swapped: Some(word),
                    };
                    let mut right = vec![0xaa; 3 + rows * count * to];
                    // The bytes come in the order of the file here, because each is a value.
                    for pieces in named(&block, encoding, &bytes).chunks(word) {
                        let place = pieces[0].0;
                        for (i, (_, byte)) in pieces.iter().rev().enumerate() {
                            right[place + i] = byte[0];
                        }
                    }
                    // Nobody may need a byte behind the last one.
                    let end = block.place(encoding).unwrap().1;
                    let mut out = vec![0xaa; right.len()];
                    scatter(&bytes[..end as usize], 0, &block, encoding, &mut out).unwrap();
                    assert!(out == right, "words of {word}, {block:?}");
                    let less = scatter(&bytes[..end as usize - 1], 0, &block, encoding, &mut out);
                    assert!(less.is_err(), "words of {word}, {block:?}");
                }
            }
        }
    }

    #[test]
    fn a_piece_that_ends_within_a_word() {
        let bytes: Vec<u8> = (0..100).collect();
        let encoding = Encoding::Plain {
            size: 1,
            swapped: Some(4),
        };
        for run in [3, 7, 71] {
            let mut block = Block::run(0, 5, 0, run);
            block.repeat(2, 1, run);
            let mut right = [&bytes[5..5 + run], &bytes[6..6 + run]].concat();
            right.chunks_mut(run).for_each(|piece| swap(piece, Some(4)));
            let mut out = vec![0; 2 * run];
            scatter(&bytes, 0, &block, encoding, &mut out).unwrap();
            assert_eq!(out, right);
        }
    }

    #[test]
    fn any_blocks_give_the_values_that_they_name() {
        let mut random = Random(1);
        let memory = Arc::new(Memory((0..3 << 20).map(|_| random.below(256) as u8).collect()));
        let (bytes, source): (_, Arc<dyn Origin>) = (&memory.0, memory.clone());
        let path = std::env::temp_dir().join(format!("gather-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let disk: Arc<dyn Origin> = Arc::new(Disk::open(&path).unwrap());
        let file = File::open(&path).unwrap();
        // Not every system says what it has in memory.
        let is_told = !file.is_far() && seems_cached(file.file(), &[0..file.size()]).is_some();
        assert!(
            !is_told || disk.look(0..disk.size()).is_some(),
            "it was written just now, so it is in memory"
        );
        let encodings = [
            Encoding::Bits,
            Encoding::Plain { size: 1, swapped: None },
            Encoding::Plain {
                size: 4,
                swapped: Some(4),
            },
            Encoding::Plain {
                size: 8,
                swapped: Some(4),
            },
            Encoding::Plain { size: 8, swapped: None },
            Encoding::Plain {
                size: 16,
                swapped: Some(8),
            },
        ];
        for round in 0..200 {
            let encoding = encodings[random.below(encodings.len())];
            // Asking for bytes changes nothing about them. Once nobody expects a slow disk any more, the system shows
            // the file, and nothing is asked.
            match round < 100 {
                true => expect_very_slow(),
                false => {
                    while is_slow() {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        // Quick reads count.
                        timed(0, || Ok(())).unwrap();
                    }
                }
            }
            let values = bytes.len() * if encoding == Encoding::Bits { 8 } else { 1 } / encoding.size();
            let (mut wanted, mut to) = (Vec::new(), 0);
            let mut blocks = Vec::new();
            // Some blocks come again a few times, always as far away.
            let (mut same, mut last) = (0, Block::run(0, 0, 0, 0));
            for _ in 0..1 + random.below(60) {
                if same > 0 {
                    same -= 1;
                    let step = (last.extent() + last.run as u64 * 3) as usize;
                    if last.from as usize + step + (last.extent() as usize) < values - 64 {
                        last.from += step as u64;
                        last.to = to;
                        wanted.extend(named(&last, encoding, bytes));
                        to += last.len();
                        blocks.push(last.clone());
                    }
                    continue;
                }
                let long = if random.below(8) == 0 { 30_000 } else { 50 };
                let mut block = Block::run(0, 0, to, 1 + random.below(long));
                let mut size = block.run;
                for _ in 0..random.below(4) {
                    let (count, apart) = (1 + random.below(12), 1 + random.below(3));
                    block.repeat(count, block.extent() * apart as u64, size);
                    size *= count;
                }
                let extent = block.extent() as usize;
                if extent >= values - 64 {
                    continue;
                }
                block.from = random.below(values - extent - 64) as u64;
                if encoding == Encoding::Bits || random.below(2) == 0 {
                    block.base = random.below(8) as u64;
                }
                wanted.extend(named(&block, encoding, bytes));
                to += size;
                (same, last) = (random.below(3) * random.below(30), block.clone());
                blocks.push(block);
            }
            let mut out = vec![0; to * encoding.size()];
            let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
            blocks.iter().for_each(|block| gather.add(block.clone()).unwrap());
            gather.finish().unwrap();
            assert_eq!(wanted.len(), to);
            // The same from a file that the system shows, also past the caches.
            let mut shown = [vec![0; out.len()], vec![0; out.len()]];
            let [near, past] = &mut shown;
            for goal in [Goal::Read(near), Goal::Past(past)] {
                let mut gather = Gather::new(&disk, encoding, goal);
                blocks.iter().for_each(|block| gather.add(block.clone()).unwrap());
                gather.finish().unwrap();
            }
            assert!(shown.iter().all(|shown| *shown == out), "round {round}");
            // The same when somebody first makes a plan.
            let (mut plan, mut again) = (Plan::default(), vec![0; 5 + out.len()]);
            let mut gather = Gather::new(&source, encoding, Goal::Plan(&mut plan, 5));
            blocks.into_iter().for_each(|block| gather.add(block).unwrap());
            gather.finish().unwrap();
            let loaded = plan
                .reads
                .iter()
                .map(|read| &bytes[read.range.start as usize..read.range.end as usize]);
            disk::fill(&plan.reads, loaded, &mut again).unwrap();
            assert_eq!(again[5..], out);
            for (to, value) in wanted {
                assert_eq!(
                    out[to * value.len()..][..value.len()],
                    value,
                    "round {round}, {encoding:?}, value {to}"
                );
            }
        }
        std::fs::remove_file(&path).unwrap();
    }
}
