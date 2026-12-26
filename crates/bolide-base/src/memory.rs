//! Memory that comes back.
//!
//! The system sets every page to 0 before a program gets it, and that takes longer than to read an image from the page
//! cache. A loop that reads one image after the other needs as much memory each time, and what the last but one had is
//! free by then. So what was freed last stays here for a while.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::lock::{Lock, process};
use crate::{Error, Result, direct};

/// Memory starts at a multiple of this many bytes. With less, JAX makes a copy.
pub const ALIGNED: usize = 64;
/// Smaller blocks wait in [`SMALL`], because there can be many of them.
const SMALLEST: usize = 256 << 10;
/// Those that take less than a page do not wait at all. The allocator has them ready.
const SMALL_PAGE: usize = 4 << 10;
/// Blocks from 1 MB on begin where a page does, so that a disk can write to them.
const LONG: usize = direct::LEAST as usize;
/// Those from 4 MB on are made of large pages, if the system has them. Those have 2 MB.
const LARGE: usize = 4 << 20;
const PAGE: usize = 2 << 20;
/// No more bytes than this wait for somebody who needs them, and none for longer than this.
const MOST: usize = 256 << 20;
static KEPT: AtomicUsize = AtomicUsize::new(MOST);
const LONGEST: Duration = Duration::from_secs(10);
/// All small blocks together take no more than one of so many parts of that. There are this many sizes of them.
const PART_FOR_SMALL: usize = 4;
const SMALL_SIZES: usize = 8 * (SMALLEST / SMALL_PAGE).ilog2() as usize;
/// After so many small blocks, look which of them nobody needs.
const LOOK: u32 = 256;
/// The same for a [`Buffer`]. Nobody gets one that is so many times larger than what they need, unless it is small.
const LARGEST_BUFFER: usize = 8 << 20;
const MOST_IN_BUFFERS: usize = 64 << 20;
const TOO_LARGE: usize = 4;
const SMALL_BUFFER: usize = 256 << 10;
const SMALLEST_BUFFER: usize = 64 << 10;

/// Room for some bytes, which can be anything at first.
pub(crate) struct Block {
    pub start: NonNull<u8>,
    layout: Layout,
}

// SAFETY: a `Block` owns its bytes.
unsafe impl Send for Block {}

/// What was freed, with that at the end which was freed last.
pub(crate) struct Spare<T> {
    pub waiting: Vec<(T, Instant)>,
    /// The process where that was. A child process would have to copy every page before it can write to it.
    process: u32,
}

/// Small blocks that were freed. Whoever frees a batch of cutouts gives back hundreds at once, and an allocator hands their
/// pages back to the system. The next batch would wait for new ones, for longer than it takes to read it.
struct Small {
    /// Those of each size, with that at the end which was freed last.
    waiting: [Vec<Block>; SMALL_SIZES],
    /// So many of each size have waited all the time since then.
    idle: [usize; SMALL_SIZES],
    since: Option<Instant>,
    /// What all of them take.
    bytes: usize,
    /// How many have come since the last look.
    count: u32,
    /// As in [`Spare`].
    process: u32,
}

static BLOCKS: Lock<Spare<Block>> = Lock::new(Spare::new());
static SMALL: Lock<Small> = Lock::new(Small::new());
static BUFFERS: Lock<Spare<Vec<u8>>> = Lock::new(Spare::new());

impl<T> Default for Spare<T> {
    fn default() -> Spare<T> {
        Spare::new()
    }
}

impl<T> Spare<T> {
    pub const fn new() -> Spare<T> {
        Spare {
            waiting: Vec::new(),
            process: 0,
        }
    }

    /// Those of this process.
    pub fn ours(&self) -> &[(T, Instant)] {
        if self.process == process() { &self.waiting } else { &[] }
    }

    /// Let one more wait, together with those before it that have room among `most` bytes and have not waited for long.
    /// The others are for the caller to free, once the lock is open again.
    pub fn put(&mut self, one: T, size: impl Fn(&T) -> usize, most: usize) -> Vec<(T, Instant)> {
        let (now, mut room) = (Instant::now(), most.saturating_sub(size(&one)));
        let stay = self.ours().iter().rev().take_while(|(other, since)| {
            let fits = size(other) <= room;
            room = room.saturating_sub(size(other));
            fits && now.duration_since(*since) < LONGEST
        });
        let old = self.waiting.len() - stay.count();
        let old = self.waiting.drain(..old).collect();
        self.waiting.push((one, now));
        self.process = process();
        old
    }
}

impl Default for Small {
    fn default() -> Small {
        Small::new()
    }
}

impl Small {
    const fn new() -> Small {
        Small {
            waiting: [const { Vec::new() }; SMALL_SIZES],
            idle: [0; SMALL_SIZES],
            since: None,
            bytes: 0,
            count: 0,
            process: 0,
        }
    }

    /// The place of a size among those that [`layout`] makes, which are eight for each power of two.
    fn place(size: usize) -> usize {
        let power = size.ilog2();
        8 * (power - SMALL_PAGE.ilog2()) as usize + (size >> (power - 3)) - 8
    }

    fn take(&mut self, size: usize) -> Option<Block> {
        if self.process != process() {
            return None;
        }
        let place = Small::place(size);
        let block = self.waiting[place].pop()?;
        self.bytes -= size;
        self.idle[place] = self.idle[place].min(self.waiting[place].len());
        Some(block)
    }

    /// Let one more wait if there is room for it among `most` bytes. What comes back is for the caller to free, once the
    /// lock is open again.
    fn put(&mut self, block: Block, most: usize) -> Vec<Block> {
        if self.process != process() {
            // They belong to the parent. To free them would copy their pages.
            std::mem::forget(std::mem::take(self));
            self.process = process();
        }
        let size = block.layout.size();
        if self.bytes + size > most {
            return vec![block];
        }
        self.bytes += size;
        self.waiting[Small::place(size)].push(block);
        self.count += 1;
        if self.count.is_multiple_of(LOOK) {
            self.idle()
        } else {
            Vec::new()
        }
    }

    /// Those that nobody has needed for a while.
    fn idle(&mut self) -> Vec<Block> {
        if self.process != process() {
            return Vec::new();
        }
        let now = Instant::now();
        let since = *self.since.get_or_insert(now);
        if now.duration_since(since) < LONGEST {
            return Vec::new();
        }
        let mut idle = Vec::new();
        for (waiting, count) in self.waiting.iter_mut().zip(&mut self.idle) {
            idle.extend(waiting.drain(..*count));
            *count = waiting.len();
        }
        self.bytes -= idle.iter().map(|block| block.layout.size()).sum::<usize>();
        self.since = Some(now);
        idle
    }
}

impl Block {
    pub fn new(size: usize) -> Result<Block> {
        let no_room = || Error::Memory(format!("there is no room for {size} bytes"));
        let layout = layout(size).ok_or_else(no_room)?;
        if (SMALL_PAGE..SMALLEST).contains(&layout.size()) {
            if let Some(block) = SMALL.lock().take(layout.size()) {
                return Ok(block);
            }
        } else if layout.size() >= SMALLEST {
            let mut spare = BLOCKS.lock();
            if let Some(place) = spare.ours().iter().rposition(|(block, _)| block.layout == layout) {
                return Ok(spare.waiting.remove(place).0);
            }
        }
        // SAFETY: the size is not 0.
        let start = NonNull::new(unsafe { alloc(layout) }).ok_or_else(no_room)?;
        #[cfg(target_os = "linux")]
        if layout.size() >= LARGE {
            // SAFETY: these pages are ours, and this only says what kind of pages would be best.
            unsafe { libc::madvise(start.as_ptr().cast(), layout.size(), libc::MADV_HUGEPAGE) };
        }
        Ok(Block { start, layout })
    }

    fn free(&mut self) {
        // SAFETY: `new` allocated it with this layout, and it is freed only once.
        unsafe { dealloc(self.start.as_ptr(), self.layout) };
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let (size, most) = (self.layout.size(), KEPT.load(Relaxed));
        if !(SMALL_PAGE..=most).contains(&size) {
            return self.free();
        }
        let us = Block {
            start: self.start,
            layout: self.layout,
        };
        if size < SMALLEST {
            let old = SMALL.lock().put(us, most / PART_FOR_SMALL);
            return free(old);
        }
        #[cfg(target_os = "linux")]
        if size >= LARGE && has_large_pages() {
            // The system may take them if it runs out of memory. For small pages, this costs as much time as new ones.
            // SAFETY: these pages are ours, and nobody needs any more what is there.
            unsafe { libc::madvise(self.start.as_ptr().cast(), size, libc::MADV_FREE) };
        }
        let old = BLOCKS.lock().put(us, |block| block.layout.size(), most);
        free(old.into_iter().map(|(block, _)| block));
        let idle = SMALL.lock().idle();
        free(idle);
    }
}

fn free(blocks: impl IntoIterator<Item = Block>) {
    for block in blocks {
        ManuallyDrop::new(block).free();
    }
}

/// Let no more bytes than this wait for the next one who needs memory.
pub fn keep(most: usize) {
    KEPT.store(most, Relaxed);
    clear();
}

/// Give all memory back that nobody needs.
pub fn clear() {
    let blocks = std::mem::take(&mut BLOCKS.lock().waiting);
    free(blocks.into_iter().map(|(block, _)| block));
    let small = std::mem::take(&mut *SMALL.lock());
    if small.process == process() {
        free(small.waiting.into_iter().flatten());
    } else {
        std::mem::forget(small);
    }
    let buffers = std::mem::take(&mut BUFFERS.lock().waiting);
    drop(buffers);
}

/// Bytes to read a file into, or for anything else that takes the place of all of them. They hold what the last one who
/// had them left there, because it would take longer to clear them than to read a small part of a file.
#[derive(Default)]
pub struct Buffer {
    bytes: Vec<u8>,
    size: usize,
}

impl Buffer {
    pub fn new(size: usize) -> Result<Buffer> {
        let most = SMALL_BUFFER.max(size.saturating_mul(TOO_LARGE));
        let mut spare = BUFFERS.lock();
        let fitting = spare.ours().iter().enumerate();
        let fitting = fitting.filter(|(_, (bytes, _))| (size..=most).contains(&bytes.len()));
        // Of those that are equally large, the last one is the most likely to be in the processor's cache.
        let best = fitting.rev().min_by_key(|(_, (bytes, _))| bytes.len());
        let known = best.map(|(place, _)| place).map(|place| spare.waiting.remove(place).0);
        drop(spare);
        let bytes = known.map_or_else(|| zeros(size), Ok)?;
        Ok(Buffer { bytes, size })
    }
}

impl Deref for Buffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes[..self.size]
    }
}

impl DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[..self.size]
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if (1..=LARGEST_BUFFER).contains(&self.bytes.len()) {
            let old = BUFFERS
                .lock()
                .put(std::mem::take(&mut self.bytes), Vec::len, MOST_IN_BUFFERS);
            drop(old);
        }
    }
}

/// New bytes, at least so many. A small file can claim to be larger than the memory, so there may be no room.
fn zeros(size: usize) -> Result<Vec<u8>> {
    let no_room = || Error::Memory(format!("there is no room for {size} bytes"));
    if size == 0 {
        return Ok(Vec::new());
    }
    let rounded = size.checked_next_multiple_of(SMALLEST_BUFFER).and_then(layout);
    let rounded = rounded.and_then(|layout| Layout::from_size_align(layout.size(), 1).ok());
    let layout = rounded.ok_or_else(no_room)?;
    // SAFETY: the size is not 0.
    let start = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(no_room)?;
    // SAFETY: the allocation has this size and the alignment of bytes, and all of them are 0.
    let bytes = unsafe { Vec::from_raw_parts(start.as_ptr(), layout.size(), layout.size()) };
    #[cfg(target_os = "linux")]
    if bytes.len() >= LARGE {
        let start = bytes.as_ptr() as usize;
        let (first, end) = (start.next_multiple_of(PAGE), (start + bytes.len()) / PAGE * PAGE);
        // SAFETY: these pages are ours, and this only says what kind of pages would be best.
        unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_HUGEPAGE) };
    }
    Ok(bytes)
}

/// Have the system find the pages for these bytes now, which stay as they are. That is for a thread that has time, so
/// that nobody waits who writes them soon. Slices that follow each other in memory count as one.
pub fn populate<'a>(slices: impl IntoIterator<Item = &'a mut [u8]>) {
    let mut whole = 0..0;
    for slice in slices {
        let at = slice.as_ptr() as usize;
        if at != whole.end {
            populate_pages(&whole);
            whole.start = at;
        }
        whole.end = at + slice.len();
    }
    populate_pages(&whole);
}

/// The slices that this range is made of belong to the caller.
fn populate_pages(range: &std::ops::Range<usize>) {
    // No system has larger pages, apart from those that are made of many.
    const PAGES: usize = 1 << 16;
    let (start, end) = (range.start.next_multiple_of(PAGES), range.end / PAGES * PAGES);
    #[cfg(target_os = "linux")]
    if start < end {
        // SAFETY: the caller may write to these pages, and this does not change them. Older systems do nothing.
        unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_POPULATE_WRITE) };
    }
}

/// A few sizes only, so that blocks of nearly the same size are the same. Nobody touches the pages at the end that are
/// not needed.
fn layout(size: usize) -> Option<Layout> {
    let align = match size {
        LARGE.. => PAGE,
        LONG.. => direct::PAGE,
        _ => ALIGNED,
    };
    let step = match size.max(1) {
        size if size < SMALL_PAGE => 1,
        size => 1 << (size.ilog2() - 3),
    };
    Layout::from_size_align(size.max(1).checked_next_multiple_of(step)?, align).ok()
}

#[cfg(target_os = "linux")]
fn has_large_pages() -> bool {
    static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ANSWER.get_or_init(|| {
        let modes = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled");
        modes.is_ok_and(|modes| !modes.contains("[never]"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the list.
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn waiting() -> usize {
        let blocks = BLOCKS.lock();
        blocks.waiting.iter().map(|(block, _)| block.layout.size()).sum()
    }

    fn small() -> usize {
        let small = SMALL.lock();
        let all = small.waiting.iter().flatten().map(|block| block.layout.size());
        assert_eq!(all.sum::<usize>(), small.bytes);
        small.bytes
    }

    fn starts(blocks: &[Block]) -> Vec<usize> {
        let mut starts: Vec<usize> = blocks.iter().map(|block| block.start.as_ptr() as usize).collect();
        starts.sort_unstable();
        starts
    }

    #[test]
    fn a_batch_of_small_blocks_comes_back() {
        let _alone = ALONE.lock();
        clear();
        let batch = |size: usize| (0..200).map(|_| Block::new(size).unwrap()).collect::<Vec<_>>();
        for size in [SMALL_PAGE, 5000, 16 << 10, 100_000, (SMALLEST / 16) * 15] {
            clear();
            let first = batch(size);
            let (all, takes) = (starts(&first), first[0].layout.size());
            assert!((size..=size + size / 8).contains(&takes));
            drop(first);
            assert_eq!(small(), 200 * takes);
            // Another size has blocks of its own.
            assert!(!all.contains(&(Block::new(size * 5 / 4).unwrap().start.as_ptr() as usize)));
            assert_eq!(starts(&batch(size)), all);
        }
        // There is a limit.
        let many: Vec<_> = (0..700).map(|_| Block::new(200 << 10).unwrap()).collect();
        drop(many);
        let most = MOST / PART_FOR_SMALL;
        assert!((most - (200 << 10)..=most).contains(&small()));
        clear();
        assert_eq!(small(), 0);
        // What takes less than a page does not wait.
        drop(Block::new(SMALL_PAGE - 1).unwrap());
        assert_eq!(small(), 0);
    }

    #[test]
    fn small_blocks_that_nobody_needs_go() {
        let _alone = ALONE.lock();
        clear();
        let blocks = |count: usize| (0..count).map(|_| Block::new(SMALL_PAGE).unwrap()).collect::<Vec<_>>();
        let long_ago = || SMALL.lock().since = Instant::now().checked_sub(LONGEST);
        let look = || {
            let idle = SMALL.lock().idle();
            free(idle);
        };
        drop(blocks(100));
        look();
        assert_eq!(small(), 100 * SMALL_PAGE);
        // All of them came since the last look.
        long_ago();
        look();
        assert_eq!(small(), 100 * SMALL_PAGE);
        // Only 30 of them were needed.
        drop(blocks(30));
        long_ago();
        look();
        assert_eq!(small(), 30 * SMALL_PAGE);
        // Nobody has asked for any. A large block is enough to notice it.
        long_ago();
        drop(Block::new(SMALLEST).unwrap());
        assert_eq!(small(), 0);
        clear();
    }

    #[test]
    fn blocks_come_back() {
        let _alone = ALONE.lock();
        clear();
        for size in [SMALLEST + 5000, 3 << 20, LARGE + 5000, 100 << 20] {
            let block = Block::new(size).unwrap();
            assert!(block.layout.size() >= size && block.layout.size() <= size + size / 8);
            let start = block.start;
            drop(block);
            let again = Block::new(size - 1).unwrap();
            assert_eq!(again.start, start);
            assert_ne!(Block::new(size).unwrap().start, start);
        }
        assert!(waiting() > 0);
        clear();
        assert_eq!(waiting(), 0);
    }

    #[test]
    fn populated_bytes_stay_as_they_are() {
        let mut bytes: Vec<u8> = (0..3 << 20).map(|i| (i % 251) as u8).collect();
        let copy = bytes.clone();
        populate([&mut bytes[..]]);
        populate(bytes.chunks_mut(777));
        populate(bytes.chunks_mut(1000).step_by(3));
        populate([&mut bytes[5..5], &mut [][..]]);
        populate([]);
        assert_eq!(bytes, copy);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nobody_waits_for_populated_pages() {
        let faults = || {
            // SAFETY: only numbers, and 0 is one.
            let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
            // SAFETY: it fills the structure that it gets.
            unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) };
            usage.ru_minflt
        };
        let _alone = ALONE.lock();
        let size = 8 << 20;
        let block = Block::new(size).unwrap();
        // SAFETY: the block has these bytes, and nobody else uses them. They are written before anybody reads them.
        let bytes = unsafe { std::slice::from_raw_parts_mut(block.start.as_ptr(), size) };
        populate(bytes.chunks_mut(5000));
        let before = faults();
        bytes.fill(1);
        assert!(faults() - before < 100, "{} faults", faults() - before);
    }

    #[test]
    fn not_too_many_wait() {
        let _alone = ALONE.lock();
        clear();
        drop(Block::new(MOST + 1).unwrap());
        assert_eq!(waiting(), 0);
        for megabytes in 1..64 {
            drop(Block::new(megabytes << 20).unwrap());
            assert!(waiting() <= MOST);
        }
        assert!(waiting() > MOST / 2);
        // The largest one takes the place of all others.
        drop(Block::new(MOST).unwrap());
        assert_eq!(waiting(), MOST);
        keep(1 << 20);
        assert_eq!(waiting(), 0);
        drop(Block::new(2 << 20).unwrap());
        assert_eq!(waiting(), 0);
        drop(Block::new(1 << 20).unwrap());
        assert_eq!(waiting(), 1 << 20);
        keep(MOST);
        clear();
    }

    #[test]
    fn small_and_impossible_sizes() {
        let _alone = ALONE.lock();
        for size in [0, 1, 63, 64, 1000, SMALL_PAGE - 1] {
            let block = Block::new(size).unwrap();
            assert_eq!(block.start.as_ptr() as usize % ALIGNED, 0);
            assert_eq!(block.layout.size(), size.max(1));
        }
        for size in [usize::MAX, isize::MAX as usize, 1 << 60] {
            assert!(matches!(Block::new(size), Err(Error::Memory(_))));
        }
    }

    #[test]
    fn buffers_come_back() {
        let _alone = ALONE.lock();
        clear();
        let mut one = Buffer::new(100_000).unwrap();
        assert_eq!(*one, [0; 100_000]);
        one.fill(1);
        let start = one.as_ptr();
        drop(one);
        // A small one is good for all that are smaller, and nobody has cleared it.
        let (two, three) = (Buffer::new(5).unwrap(), Buffer::new(5).unwrap());
        assert_eq!((two.as_ptr(), &*two), (start, &[1; 5][..]));
        assert_ne!(three.as_ptr(), start);
        drop((two, three));
        // The smallest one that is large enough comes first, and none that is much too large.
        drop(Buffer::new(5 << 20).unwrap());
        assert_ne!(Buffer::new(1 << 20).unwrap().bytes.len(), 5 << 20);
        assert_eq!(Buffer::new(3 << 20).unwrap().bytes.len(), 5 << 20);
        assert!(Buffer::new(100_000).unwrap().bytes.len() < SMALL_BUFFER);
        assert_eq!(Buffer::new(0).unwrap().len(), 0);

        let size = |buffers: &Spare<Vec<u8>>| buffers.waiting.iter().map(|(bytes, _)| bytes.len()).sum::<usize>();
        let many: Vec<_> = (0..20).map(|_| Buffer::new(LARGEST_BUFFER).unwrap()).collect();
        drop(many);
        let waiting = size(&BUFFERS.lock());
        assert!((MOST_IN_BUFFERS / 2..=MOST_IN_BUFFERS).contains(&waiting));
        clear();
        drop(Buffer::new(LARGEST_BUFFER + 1).unwrap());
        assert_eq!(size(&BUFFERS.lock()), 0);
        for size in [usize::MAX, isize::MAX as usize, 1 << 60] {
            assert!(matches!(Buffer::new(size), Err(Error::Memory(_))));
        }
    }

    #[test]
    fn a_child_takes_none_of_its_parent() {
        let _alone = ALONE.lock();
        clear();
        drop((Block::new(LARGE).unwrap(), Block::new(SMALL_PAGE).unwrap()));
        drop((Block::new(SMALL_PAGE).unwrap(), Block::new(SMALL_PAGE).unwrap()));
        // SAFETY: the child only asks for memory and ends.
        unsafe {
            let child = libc::fork();
            if child == 0 {
                let (block, few) = (Block::new(LARGE), Block::new(SMALL_PAGE));
                let count = || SMALL.lock().waiting[0].len();
                let is_new = block.is_ok() && BLOCKS.lock().waiting.len() == 1 && count() == 2;
                drop((block, few));
                libc::_exit(i32::from(!is_new || BLOCKS.lock().waiting.len() != 1 || count() != 1));
            }
            let mut status = -1;
            libc::waitpid(child, &mut status, 0);
            assert_eq!(status, 0);
        }
        clear();
    }
}
