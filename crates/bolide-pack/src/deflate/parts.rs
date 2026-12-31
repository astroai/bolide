//! One long stream of gzip on several threads.
//!
//! Nobody knows where a block begins before everything in front of it is decoded, and a match copies bytes that another
//! thread may still be busy with. So for its part of the stream, a thread looks for the first bits that can only be the
//! start of a block, and decodes from there on. What a match would copy from the part before are numbers then, which
//! stand for the places of these bytes. Once the part before is done, the thread knows what they are, and where its own
//! bytes belong.
//!
//! All of this is a guess. If a part does not end where the next one began, or the checksum is wrong, nobody takes what
//! came out, and the stream has to be unpacked again from its start to its end. So this never says that a stream is
//! damaged.

use std::mem::{ManuallyDrop, MaybeUninit};
use std::ops::Range;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use super::codes::{Bits, BlockCodes};
use super::unpack::{Block, Stop, Stream, Unpack};
use super::whole::Whole;
use super::{Finish, ROOM_BEHIND, Wrapper, header, size_of_all};
use crate::wide::{Work, with_wide_vectors};

/// Packed bytes of a part. In shorter ones the search for their start takes too long, and what comes out of longer ones
/// leaves the first caches.
const FEWEST: usize = 256 << 10;
const MOST: usize = 768 << 10;
/// So many parts for each thread, because some take longer than others.
const FOR_EACH_THREAD: usize = 4;
/// A block begins within the first bytes of a part, or never. Few blocks are longer, and to search takes about as long
/// as to unpack.
const SEARCHED: usize = 256 << 10;
/// How far back a match can go.
const WINDOW: usize = 1 << 15;
/// Smaller numbers are bytes. This one and those that follow are the places in the window before a part.
const PLACES: u16 = 1 << 8;
/// So many numbers for each packed byte. Few images need more, and masks would take a lot of memory.
const MOST_NUMBERS: usize = 16;

/// A stream that several threads unpack.
pub struct Parts<'a> {
    packed: &'a [u8],
    /// Where DEFLATE begins, behind the header.
    begin: usize,
    /// Packed bytes of each part.
    size: usize,
    /// Whether somebody has begun with a part. Only this one may write to its bytes.
    begun: Vec<AtomicBool>,
    /// The bit at which the first block of each part begins, if there is one.
    starts: Vec<Mutex<Option<Option<usize>>>>,
    /// How many bytes come before each part, and before the end of the last one. Then the last ones of them are
    /// written, as far as a match can go back. None if the stream has ended, or something went wrong.
    before: Vec<OnceLock<Option<usize>>>,
    /// Whoever adds one of these has this lock, and tells those that wait. `OnceLock` can wait itself, but on macOS, a
    /// child process can end with a signal then, if its parent has waited in the same way.
    turn: Mutex<()>,
    come: Condvar,
    /// The checksum of each part, and how many bytes it has.
    sums: Vec<OnceLock<(u32, usize)>>,
    /// The bit at which the stream ends.
    end: OnceLock<usize>,
    room: Room,
    /// Memory for the next part.
    spare: Mutex<Vec<Box<Memory>>>,
    /// Whether the others should stop, because the stream has ended or the guess was wrong.
    is_over: AtomicBool,
}

/// Where all bytes go. Each part has its own ones, once it knows where they begin.
struct Room {
    start: *mut u8,
    size: usize,
}

// SAFETY: these are the bytes of a vector, and nobody uses those that another thread writes. Each part has its own
// ones, and only one thread unpacks a part.
unsafe impl Send for Room {}
// SAFETY: as above.
unsafe impl Sync for Room {}

impl Drop for Room {
    fn drop(&mut self) {
        // SAFETY: this was such a vector, and nobody has taken it.
        drop(unsafe { Vec::from_raw_parts(self.start, 0, self.size) });
    }
}

/// What a thread needs for a part.
struct Memory {
    block: Block<Whole>,
    /// The places in the window, and what comes behind it: bytes and places.
    numbers: Vec<u16>,
    /// What each number stands for.
    meaning: [u8; 1 << 16],
}

impl<'a> Parts<'a> {
    /// For a gzip stream, and maybe more behind it. None if several threads would not be faster, or if there is no room
    /// for what comes out.
    pub fn new(packed: &'a [u8], threads: usize) -> Option<Parts<'a>> {
        let size = packed.len() / (threads * FOR_EACH_THREAD).max(1);
        let is_worth_it = threads > 1 && packed.len() >= 2 * FEWEST;
        is_worth_it.then(|| Parts::of(packed, size.clamp(FEWEST, MOST)))?
    }

    /// The same with parts of so many packed bytes.
    #[doc(hidden)]
    pub fn of(packed: &'a [u8], size: usize) -> Option<Parts<'a>> {
        let begin = header(packed, Wrapper::Gzip).ok()?;
        let count = (packed.len() - begin) / size;
        if count == 0 {
            return None;
        }
        let mut room = Vec::new();
        room.try_reserve_exact(size_of_all(packed)? + ROOM_BEHIND).ok()?;
        let mut room = ManuallyDrop::new(room);
        fn some<T>(count: usize) -> Vec<OnceLock<T>> {
            (0..count).map(|_| OnceLock::new()).collect()
        }
        let parts = Parts {
            packed,
            begin,
            size,
            begun: (0..count).map(|_| AtomicBool::new(false)).collect(),
            starts: (0..count)
                .map(|part| Mutex::new((part == 0).then_some(Some(0))))
                .collect(),
            before: some(count + 1),
            turn: Mutex::new(()),
            come: Condvar::new(),
            sums: some(count),
            end: OnceLock::new(),
            room: Room {
                start: room.as_mut_ptr(),
                size: room.capacity(),
            },
            spare: Mutex::default(),
            is_over: AtomicBool::new(false),
        };
        parts.before[0].set(Some(0)).ok()?;
        Some(parts)
    }

    /// The memory for all bytes, before any part is unpacked.
    pub fn room(&mut self) -> &mut [MaybeUninit<u8>] {
        // SAFETY: this is all of the vector, and nobody else uses it yet.
        unsafe { slice::from_raw_parts_mut(self.room.start.cast(), self.room.size) }
    }

    /// How many parts there are.
    pub fn count(&self) -> usize {
        self.starts.len()
    }

    fn stream(&self) -> &'a [u8] {
        &self.packed[self.begin..]
    }

    /// Unpack a part, on any thread. All of them have to be unpacked, and none before those with smaller numbers have
    /// begun, because it waits for them. The second time does nothing.
    pub fn unpack(&self, part: usize) {
        if self.begun[part].swap(true, Relaxed) {
            return;
        }
        /// Nobody waits for a thread that has failed.
        struct Leave<'r, 'a>(&'r Parts<'a>, usize);
        impl Drop for Leave<'_, '_> {
            fn drop(&mut self) {
                if self.0.tell(self.1, None) {
                    self.0.is_over.store(true, Relaxed);
                }
            }
        }
        let _leave = Leave(self, part + 1);
        if self.is_over.load(Relaxed) {
            return;
        }
        let Some(start) = self.start(part) else {
            // The one before goes on until the next one begins.
            self.tell(part + 1, self.wait(part));
            return;
        };
        let memory = self.spare.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let mut memory = memory.unwrap_or_else(Memory::new);
        if let Some(sum) = self.unpack_from(start, part, &mut memory) {
            self.sums[part].set(sum).ok();
        }
        self.spare.lock().unwrap_or_else(PoisonError::into_inner).push(memory);
    }

    /// All bytes that came out, and how many were packed. None if the guess was wrong. The vector can have far more
    /// room than bytes, because nobody knew how many there would be, so whoever keeps it should shrink it.
    pub fn finish(self) -> Option<(Vec<u8>, usize)> {
        let end = self.begin + self.end.get()?.div_ceil(8);
        let mut sum = crc32fast::Hasher::new();
        let mut size = 0;
        for &(part, bytes) in self.sums.iter().filter_map(|sum| sum.get()) {
            sum.combine(&crc32fast::Hasher::new_with_initial_len(part, bytes as u64));
            size += bytes;
        }
        let right = [sum.finalize(), size as u32].map(u32::to_le_bytes);
        if *self.packed.get(end..)?.first_chunk::<8>()? != *right.as_flattened() {
            return None;
        }
        let room = ManuallyDrop::new(self.room);
        // SAFETY: this is the vector from the start, and the parts have written so many bytes, one after the other.
        let bytes = unsafe { Vec::from_raw_parts(room.start, size, room.size) };
        Some((bytes, end + 8))
    }

    /// Where the first block of a part begins. The first one that asks has to look for it.
    fn start(&self, part: usize) -> Option<usize> {
        let mut known = self.starts[part].lock().unwrap_or_else(PoisonError::into_inner);
        *known.get_or_insert_with(|| {
            let (start, end) = (part * self.size, (part + 1) * self.size);
            find(self.stream(), 8 * start..8 * end.min(start + SEARCHED))
        })
    }

    /// Say how many bytes come before a part. False if somebody has said so already.
    fn tell(&self, part: usize, before: Option<usize>) -> bool {
        let turn = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        let is_new = self.before[part].set(before).is_ok();
        drop(turn);
        self.come.notify_all();
        is_new
    }

    /// How many bytes come before a part, once somebody has said so.
    fn wait(&self, part: usize) -> Option<usize> {
        let mut turn = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(before) = self.before[part].get() {
                return *before;
            }
            turn = self.come.wait(turn).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Unpack the blocks from this bit on up to the next part. Returns the checksum and the number of their bytes, or
    /// None if something is wrong.
    fn unpack_from(&self, start: usize, part: usize, memory: &mut Memory) -> Option<(u32, usize)> {
        let Memory {
            block,
            numbers,
            meaning,
        } = memory;
        let stop = (part + 1..self.count()).find_map(|part| self.start(part));
        let stop = stop.unwrap_or(usize::MAX);
        let mut stream = Stream::new(self.stream());
        stream.bits.go_to(start);
        let is_done = |stream: &Stream| stream.is_last || stream.bits.at() >= stop;

        // One block after the other, until it is known what comes before, or until there is no more room.
        numbers.clear();
        numbers.try_reserve(WINDOW + MOST_NUMBERS * self.size).ok()?;
        numbers.extend(PLACES..PLACES + WINDOW as u16);
        let mut is_within = false;
        let begin = loop {
            if is_within || is_done(&stream) {
                break self.wait(part)?;
            }
            if let Some(&begin) = self.before[part].get() {
                break begin?;
            }
            if self.is_over.load(Relaxed) {
                return None;
            }
            (stream.stop, stream.written) = (stream.bits.at() + 1, numbers.len());
            // SAFETY: the vector has this room, and what is written comes from this stream or stands before it.
            let unpack = unsafe { Unpack::new(&mut stream, block, numbers.as_mut_ptr(), numbers.capacity()) };
            let result = with_wide_vectors(Finish(unpack));
            // SAFETY: so many are written.
            unsafe { numbers.set_len(stream.written) };
            match result {
                Ok(()) => {}
                Err(Stop::Full) => is_within = true,
                Err(Stop::Trouble(_)) => return None,
            }
        };

        // Now the numbers can become bytes. The last ones come first, because others wait for them.
        let numbers = &numbers[WINDOW..];
        let (first, last) = numbers.split_at(numbers.len().saturating_sub(WINDOW));
        let middle = begin + numbers.len();
        if !numbers.is_empty() {
            if begin < WINDOW || middle > self.room.size {
                return None;
            }
            (0..=u8::MAX).for_each(|byte| meaning[usize::from(byte)] = byte);
            // SAFETY: the parts before have written these bytes, and nobody writes there again.
            let window = unsafe { slice::from_raw_parts(self.room.start.add(begin - WINDOW), WINDOW) };
            meaning[PLACES.into()..][..WINDOW].copy_from_slice(window);
            // SAFETY: there is room for them, which belongs to this part.
            unsafe { self.write(last, meaning, middle - last.len()) };
        }
        let mut end = middle;
        if is_within || !is_done(&stream) {
            // Go on where the bytes belong.
            let back = middle.min(WINDOW);
            (stream.stop, stream.written) = (stop, back);
            // SAFETY: the bytes before are written, nobody writes there again, and what comes behind them belongs to
            // this part until the next one knows where it begins.
            let unpack = unsafe {
                let start = self.room.start.add(middle - back);
                Unpack::new(&mut stream, block, start, self.room.size - (middle - back))
            };
            with_wide_vectors(Finish(unpack)).ok()?;
            end += stream.written - back;
        }
        if stream.is_last {
            self.end.set(stream.bits.at()).ok()?;
        } else if stream.bits.at() == stop {
            self.tell(part + 1, Some(end)).then_some(())?;
        } else {
            // The next one has begun with something else than a block.
            return None;
        }
        // SAFETY: as above. Nobody waits for these.
        unsafe { self.write(first, meaning, begin) };
        // SAFETY: all of them are written now.
        let bytes = unsafe { slice::from_raw_parts(self.room.start.add(begin), end - begin) };
        Some((crc32fast::hash(bytes), bytes.len()))
    }

    /// Write the bytes that these numbers stand for.
    ///
    /// # Safety
    /// There is room for them from this place on, and nobody else uses it.
    unsafe fn write(&self, numbers: &[u16], meaning: &[u8; 1 << 16], at: usize) {
        // SAFETY: as above.
        let out = unsafe { slice::from_raw_parts_mut(self.room.start.add(at).cast(), numbers.len()) };
        with_wide_vectors(Resolve { numbers, meaning, out });
    }
}

impl Memory {
    fn new() -> Box<Memory> {
        Box::new(Memory {
            block: Block::EMPTY,
            numbers: Vec::new(),
            meaning: [0; _],
        })
    }
}

/// So many places may look like the beginning of a block after a first look and be none. In 256 KB of a real stream there
/// are about 1000 of them, but somebody can make a file of nothing else, and each of them takes a microsecond.
const MOST_TRIES: usize = 1 << 12;

/// The first of these bits where a block with codes of its own can begin that is not the last one.
fn find(stream: &[u8], bits: Range<usize>) -> Option<usize> {
    /// So many places are looked at together.
    const AT_ONCE: usize = 48;
    let (mut codes, mut tries) = (BlockCodes::NONE, 0);
    for first in bits.clone().step_by(AT_ONCE) {
        let word = u64::from_le_bytes(*stream.get(first / 8..)?.first_chunk()?);
        // For each place, whether the next bits are 001, and then come two numbers of 5 bits below 30.
        let has_codes = !word & !(word >> 1) & word >> 2;
        let is_large = |i: usize| word >> (i + 1) & word >> (i + 2) & word >> (i + 3) & word >> (i + 4);
        let mut places = has_codes & !is_large(3) & !is_large(8) & !(u64::MAX << AT_ONCE);
        while places > 0 {
            let place = first + places.trailing_zeros() as usize;
            if place < bits.end && is_block(stream, place, &mut codes, &mut tries) {
                return Some(place);
            }
            places &= places - 1;
        }
        if tries > MOST_TRIES {
            break;
        }
    }
    None
}

/// Whether the codes of a block can begin here, behind the first three bits.
#[inline(always)]
fn is_block(stream: &[u8], at: usize, codes: &mut BlockCodes, tries: &mut usize) -> bool {
    /// Whatever codes have to use up together, and how much the codes of four lengths do.
    const FULL: usize = 1 << 7;
    const USED: [u16; 1 << 12] = {
        let mut used = [0; 1 << 12];
        let mut i = 0;
        while i < 4 * used.len() {
            let length = (i / 4) >> (3 * (i % 4)) & 7;
            used[i / 4] += (FULL >> length) as u16 % FULL as u16;
            i += 1;
        }
        used
    };
    let Some(next) = stream.get(at / 8..).and_then(|rest| rest.first_chunk()) else {
        return false;
    };
    let next = u128::from_le_bytes(*next) >> (at % 8);
    let count = 4 + (next >> 13) as u32 % 16;
    let lengths = (next >> 17) as u64 & !(u64::MAX << (3 * count));
    let used = (0..5)
        .map(|i| USED[(lengths >> (12 * i)) as usize % USED.len()])
        .sum::<u16>();
    // Nearly all other places end here.
    usize::from(used) == FULL && {
        *tries += 1;
        let mut bits = Bits::new(stream);
        bits.go_to(at + 3);
        codes.read(&mut bits).is_ok()
    }
}

/// Puts bytes in the place of numbers.
struct Resolve<'a> {
    numbers: &'a [u16],
    meaning: &'a [u8; 1 << 16],
    out: &'a mut [MaybeUninit<u8>],
}

impl Work for Resolve<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        const WIDTH: usize = 64;
        let (numbers, rest) = self.numbers.as_chunks::<WIDTH>();
        let (out, rest_out) = self.out.split_at_mut(WIDTH * numbers.len());
        for (numbers, out) in numbers.iter().zip(out.as_chunks_mut::<WIDTH>().0) {
            if numbers.iter().fold(0, |all, number| all | number) < PLACES {
                for (out, &byte) in out.iter_mut().zip(numbers) {
                    out.write(byte as u8);
                }
            } else {
                for (out, &number) in out.iter_mut().zip(numbers) {
                    out.write(self.meaning[usize::from(number)]);
                }
            }
        }
        for (out, &number) in rest_out.iter_mut().zip(rest) {
            out.write(self.meaning[usize::from(number)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::deflate::{CODE_ORDER, unpack};

    /// A row of bits, the lowest one of each byte first.
    #[derive(Default)]
    struct Row(Vec<bool>);

    impl Row {
        fn push(&mut self, number: usize, bits: usize) {
            self.0.extend((0..bits).map(|i| number >> i & 1 == 1));
        }

        /// The code of this symbol. The first `few` ones have a bit less than the others.
        fn push_code(&mut self, symbol: usize, few: usize, bits: usize) {
            let (code, bits) = if symbol < few {
                (symbol, bits - 1)
            } else {
                (symbol + few, bits)
            };
            self.0.extend((0..bits).rev().map(|i| code >> i & 1 == 1));
        }

        /// A block of a few literals, and many matches from all over the window. Returns the number of its bytes.
        fn push_block(&mut self, seed: usize, is_last: bool, written: usize) -> usize {
            let random = |i: usize| (((seed + i) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize;
            self.push(0b100 | usize::from(is_last), 3);
            // 286 symbols, 30 distances, and 12 lengths of codes.
            for (number, bits) in [(286 - 257, 5), (30 - 1, 5), (12 - 4, 4)] {
                self.push(number, bits);
            }
            // The lengths of codes that appear are 4, 5, 8 and 9, and each of these has a code of 2 bits.
            for length in &CODE_ORDER[..12] {
                self.push(if [4, 5, 8, 9].contains(length) { 2 } else { 0 }, 3);
            }
            (0..286).for_each(|symbol| self.push_code(if symbol < 226 { 2 } else { 3 }, 0, 2));
            (0..30).for_each(|distance| self.push_code(usize::from(distance >= 2), 0, 2));
            let mut bytes = 0;
            for i in 0..60 {
                if i % 3 == 0 || written + bytes < 4 {
                    self.push_code(random(i) % 256, 226, 9);
                    bytes += 1;
                } else {
                    // The longest match, from as far away as it can be.
                    let distance = 2 * (written + bytes).ilog2().min(15) as usize - 1 - random(i) % 2;
                    self.push_code(285, 226, 9);
                    self.push_code(distance, 2, 5);
                    self.push(random(i + 1), distance / 2 - 1);
                    bytes += 258;
                }
            }
            self.push_code(256, 226, 9);
            bytes
        }
    }

    /// Bytes that look like the beginning of a block again and again must not keep anybody for long.
    #[test]
    fn a_search_ends_after_many_tries() {
        let looks_right = [0x88, 0xce, 0xa8];
        let mut row = Row::default();
        row.push_block(1, false, 0);
        let byte = |bits: &[bool]| bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
        let block: Vec<u8> = row.0.chunks(8).map(byte).collect();
        for (times, found) in [(100, true), (100_000, false)] {
            let mut stream = looks_right.repeat(times);
            let start = 8 * stream.len();
            stream.extend(&block);
            let end = 8 * stream.len();
            assert_eq!(find(&stream, 0..end), found.then_some(start));
        }
    }

    #[test]
    fn threads_leave_each_other_alone() {
        // This is most of all for Miri, which sees when two threads use the same bytes, or bytes that nobody has
        // written.
        let (mut row, mut size) = (Row::default(), 0);
        for block in 0..16 {
            size += row.push_block(100 * block, block == 15, size);
        }
        let byte = |bits: &[bool]| bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
        let deflate: Vec<u8> = row.0.chunks(8).map(byte).collect();
        let mut out = vec![0; size];
        unpack(&deflate, Wrapper::None, &mut out).unwrap();
        let end = [crc32fast::hash(&out), size as u32].map(u32::to_le_bytes);
        let stream = [Wrapper::Gzip.start(), &deflate, end.as_flattened()].concat();

        for threads in if cfg!(miri) { 3..4 } else { 1..4 } {
            // The first part needs some blocks to fill the window.
            let parts = Parts::of(&stream, stream.len() / 4).unwrap();
            let numbers = Mutex::new(0..parts.count());
            let next = || numbers.lock().unwrap().next();
            thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        while let Some(part) = next() {
                            parts.unpack(part)
                        }
                    });
                }
            });
            assert!(parts.finish() == Some((out.clone(), stream.len())), "{threads} threads");
        }
    }
}
