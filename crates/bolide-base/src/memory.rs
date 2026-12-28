//! Memory that comes back.
//!
//! The system sets every page to 0 before a program gets it, and that takes longer than to read an image from the page
//! cache. A loop that reads one image after the other needs as much memory each time, and what the last but one had is
//! free by then. So what was freed last stays here for a while.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use std::mem::{ManuallyDrop, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::lock::{Lock, process};
use crate::{Error, Result, direct, pool};

mod large;
#[cfg(target_os = "linux")]
mod pages;
mod small;

use small::Small;

/// Memory starts at a multiple of this many bytes. With less, JAX makes a copy.
pub const ALIGNED: usize = 64;
/// Smaller blocks wait in [`SMALL`], because there can be many of them.
const SMALLEST: usize = 256 << 10;
/// Those that take less than a page do not wait at all. The allocator has them ready.
const SMALL_PAGE: usize = 4 << 10;
/// Blocks from 1 MB on begin where a page does, so that a disk can write to them.
const LONG: usize = direct::LEAST as usize;
/// Large pages have 2 MB, and the system finds one in less than half of the time that it needs for as many bytes of
/// small ones. So blocks that need at least three quarters of one are made of them, if the system has them.
const PAGE: usize = 2 << 20;
const LARGE: usize = PAGE / 4 * 3;
/// The last page of such a block is a large one as well, if no more than one of so many parts of the block is left
/// over.
const LEFT_OVER: usize = 4;
/// So many bytes are lent at a time, because nobody can take the block meanwhile.
const LENT_AT_ONCE: usize = 8 << 20;
/// No more bytes than this wait for somebody who needs them, apart from [`large`] blocks.
const MOST: usize = 256 << 20;
static KEPT: AtomicUsize = AtomicUsize::new(MOST);
/// All small blocks together take no more than one of so many parts of that, and so do the buffers.
const PART: usize = 4;
/// What has waited for so long goes with the next one that comes, or when a thread of the [`pool`] sees to it that has
/// no work. In a process that never had such threads, the rest stays until the next call. The tests cannot wait for
/// that long.
pub(crate) const LONGEST: Duration = Duration::from_millis(if cfg!(test) { 500 } else { 10_000 });
/// Larger ones of these do not wait. Nobody gets one that is so many times larger than what they need, unless it is
/// small.
const LARGEST_BUFFER: usize = 8 << 20;
const MOST_IN_BUFFERS: usize = 64 << 20;
const TOO_LARGE: usize = 4;
const SMALL_BUFFER: usize = 256 << 10;
/// Buffers have a whole number of these, and those below the first one a whole number of small pages, because somebody
/// can keep thousands of them.
const STEP: usize = 64 << 10;
/// If so many buffers wait, no more of these small ones do. To look through them would take longer than to allocate
/// one.
const MANY_BUFFERS: usize = 64;

/// Room for some bytes, which can be anything at first.
pub(crate) struct Block {
    pub start: NonNull<u8>,
    layout: Layout,
    /// So many bytes the system can take, if it needs them, while the block waits.
    lent: usize,
}

// SAFETY: a `Block` owns its bytes.
unsafe impl Send for Block {}

/// What was freed, with that at the end which was freed last.
pub(crate) struct Spare<T> {
    pub waiting: Vec<(T, Instant)>,
    /// The process where that was. A child process would have to copy every page before it can write to it.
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
        let old = self.limit(size, &mut room, now);
        self.waiting.push((one, now));
        self.process = process();
        old
    }

    /// Take out all but the last ones that have not waited for long and have this room together. It becomes less.
    pub fn limit(&mut self, size: impl Fn(&T) -> usize, room: &mut usize, now: Instant) -> Vec<(T, Instant)> {
        let stay = self.ours().iter().rev().take_while(|(other, since)| {
            let left = room.checked_sub(size(other));
            let stays = left.is_some() && now.duration_since(*since) < LONGEST;
            if let (true, Some(left)) = (stays, left) {
                *room = left;
            }
            stays
        });
        let old = self.waiting.len() - stay.count();
        self.waiting.drain(..old).collect()
    }
}

impl Spare<Block> {
    /// The block with this layout that was freed last.
    fn take(&mut self, layout: Layout) -> Option<Block> {
        let place = self.ours().iter().rposition(|(block, _)| block.layout == layout)?;
        Some(self.waiting.remove(place).0)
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
            let block = BLOCKS.lock().take(layout);
            if let Some(mut block) = block.or_else(|| large::take(layout)) {
                block.get_back(size);
                return Ok(block);
            }
        }
        #[cfg(target_os = "linux")]
        if is_large(&layout) {
            let start = from_system(|| pages::new(layout.size())).ok_or_else(no_room)?;
            return Ok(Block { start, layout, lent: 0 });
        }
        // SAFETY: the size is not 0.
        let start = from_system(|| NonNull::new(unsafe { alloc(layout) })).ok_or_else(no_room)?;
        Ok(Block { start, layout, lent: 0 })
    }

    /// Whether the system should be able to take more of it. This is for blocks of large pages.
    fn is_to_lend(&self) -> bool {
        is_large(&self.layout) && self.lent < self.layout.size()
    }

    /// Let the system take some more of its pages if it runs out of memory, for as long as nobody writes to them. The
    /// result is false if it does not do that.
    fn lend(&mut self) -> bool {
        let next = self.lent..self.layout.size().min(self.lent + LENT_AT_ONCE);
        self.lent = next.end;
        #[cfg(target_os = "linux")]
        // SAFETY: these pages are ours, and nobody needs any more what is there.
        return unsafe { libc::madvise(self.start.add(next.start).as_ptr().cast(), next.len(), libc::MADV_FREE) } == 0;
        #[cfg(not(target_os = "linux"))]
        false
    }

    /// The system may not take the pages with the first so many bytes any more.
    ///
    /// Until somebody writes to a page that was lent, it can become zeros at any time, also between two looks at the
    /// same byte. Rust does not allow that for anything behind a `&[u8]`, whatever the bytes are. So this writes to all
    /// of them without a change, or has the system do so, which is a lot quicker for large pages.
    fn get_back(&mut self, size: usize) {
        let size = std::mem::take(&mut self.lent).min(size);
        #[cfg(target_os = "linux")]
        // SAFETY: these pages are ours, and this does not change them.
        if size == 0 || unsafe { libc::madvise(self.start.as_ptr().cast(), size, libc::MADV_POPULATE_WRITE) } == 0 {
            return;
        }
        for at in (0..size).step_by(SMALL_PAGE) {
            // SAFETY: the block has this byte, and nobody else has the block.
            unsafe { self.start.add(at).cast::<AtomicU8>().as_ref() }.fetch_or(0, Relaxed);
        }
    }

    fn free(&mut self) {
        #[cfg(target_os = "linux")]
        if is_large(&self.layout) {
            // SAFETY: `new` got them there, and they are freed only once.
            return unsafe { pages::free(self.start, self.layout.size()) };
        }
        // SAFETY: `new` allocated it with this layout, and it is freed only once.
        unsafe { dealloc(self.start.as_ptr(), self.layout) };
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let (size, most) = (self.layout.size(), KEPT.load(Relaxed));
        let is_larger = size > MOST && most == MOST;
        if !is_larger && !(SMALL_PAGE..=most).contains(&size) {
            return self.free();
        }
        let us = Block {
            start: self.start,
            layout: self.layout,
            lent: 0,
        };
        if size < SMALLEST {
            let old = SMALL.lock().put(us, most / PART);
            free(old);
            return pool::see_to_memory();
        }
        if is_larger {
            large::put(us);
        } else {
            let (old, are_ours) = {
                let mut spare = BLOCKS.lock();
                let are_ours = spare.process == process();
                (spare.put(us, |block| block.layout.size(), most), are_ours)
            };
            for (block, since) in old {
                // If it only has no room here, and the system can take it back, it waits with others like that.
                let can_wait = are_ours && most == MOST && is_large(&block.layout) && since.elapsed() < LONGEST;
                if can_wait {
                    large::put(block);
                } else {
                    free([block]);
                }
            }
            let idle = SMALL.lock().idle();
            free(idle);
        }
        if is_large(&self.layout) && !pool::is_awake() {
            settle();
        }
        pool::see_to_memory();
    }
}

/// Let the system take what waits here if it runs out of memory.
///
/// This interrupts every processor that runs a thread of this process, once for each large page. So as long as threads
/// of the [`pool`] are awake, it is left to them, and the last one calls this before it sleeps. A loop that reads one
/// image after the other never waits for it then. With small pages, new ones are as good as those that come back.
pub(crate) fn settle() {
    if !has_large_pages() {
        return;
    }
    loop {
        let mut spare = BLOCKS.lock();
        if spare.process != process() {
            break;
        }
        let Some((block, _)) = spare.waiting.iter_mut().find(|(block, _)| block.is_to_lend()) else {
            break;
        };
        block.lend();
    }
    large::settle();
}

fn free(blocks: impl IntoIterator<Item = Block>) {
    for block in blocks {
        ManuallyDrop::new(block).free();
    }
}

/// Let no more bytes than this wait for the next one who needs memory, and in small blocks and in buffers no more than
/// a quarter of that each.
pub fn keep(most: usize) {
    KEPT.store(most, Relaxed);
    clear();
}

/// The number of [`keep`].
#[cfg(target_os = "linux")]
pub(crate) fn kept() -> usize {
    KEPT.load(Relaxed)
}

/// So many bytes can wait in all buffers of one kind.
pub(crate) fn most_in_buffers() -> usize {
    (KEPT.load(Relaxed) / PART).min(MOST_IN_BUFFERS)
}

/// The memory that `ask` gets from the system. If there is no more, all that waits goes back, and it asks once more.
#[inline]
pub(crate) fn from_system<T>(ask: impl Fn() -> Option<T>) -> Option<T> {
    ask().or_else(|| {
        clear();
        ask()
    })
}

/// Give all memory back that nobody needs.
pub fn clear() {
    limit(0);
    large::clear();
}

/// Give back what waits for longer than it should, and all large blocks that have no room among the others. Otherwise
/// that happens a while later.
pub fn trim() {
    limit(KEPT.load(Relaxed));
    large::clear();
}

/// Give back what waits for longer than it should, and say whether there is something else that a thread has to see to.
/// The [`large`] blocks have one of their own.
pub(crate) fn let_old_go() -> bool {
    limit(usize::MAX);
    let has_buffers = !BUFFERS.lock().ours().is_empty() || !direct::has_no_rooms();
    has_buffers || !BLOCKS.lock().ours().is_empty() || SMALL.lock().is_waiting()
}

fn limit(most: usize) {
    let (mut room, now) = (most, Instant::now());
    let blocks = BLOCKS.lock().limit(|block| block.layout.size(), &mut room, now);
    free(blocks.into_iter().map(|(block, _)| block));
    let buffers = BUFFERS.lock().limit(Vec::len, &mut room, now);
    drop(buffers);
    direct::limit_rooms(&mut room, now);
    let small = {
        let mut small = SMALL.lock();
        if small.bytes > room {
            small.take_all()
        } else {
            small.idle()
        }
    };
    free(small);
}

/// The memory that this process can use, if the system tells: what the machine has left, or less in a container.
#[cfg(windows)]
pub(crate) fn available() -> Option<u64> {
    crate::system::available_memory()
}

/// The memory that this process can use, if the system tells: what the machine has left, or less in a container.
#[cfg(not(windows))]
pub(crate) fn available() -> Option<u64> {
    let number = |text: &str| text.trim().trim_end_matches(" kB").trim().parse::<u64>().ok();
    let about = std::fs::read_to_string("/proc/meminfo").ok()?;
    let left = about.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let of_container = [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ];
    let limits = of_container
        .iter()
        .filter_map(|path| std::fs::read_to_string(path).ok());
    let least = limits.filter_map(|text| number(&text)).min().unwrap_or(u64::MAX);
    Some(number(left)?.saturating_mul(1 << 10).min(least))
}

/// About the same, without a question to the system each time. How much others use changes all the time, but not by
/// orders of magnitude.
pub(crate) fn roughly_available() -> u64 {
    static MEMORY: AtomicU64 = AtomicU64::new(0);
    match MEMORY.load(Relaxed) {
        0 => {
            let memory = available().unwrap_or(u64::MAX);
            MEMORY.store(memory, Relaxed);
            memory
        }
        memory => memory,
    }
}

/// Bytes to read a file into, or for anything else that takes the place of all of them. They hold what the last one who
/// had them left there, because it would take longer to clear them than to read a small part of a file.
#[derive(Default)]
pub struct Buffer {
    bytes: Vec<u8>,
    size: usize,
}

impl Buffer {
    /// So many bytes, whatever they hold. It is an error if there is no memory for them.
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
        let (size, most) = (self.bytes.len(), most_in_buffers());
        if (1..=LARGEST_BUFFER.min(most)).contains(&size) {
            let mut spare = BUFFERS.lock();
            if size < STEP && spare.waiting.len() >= MANY_BUFFERS {
                return;
            }
            let old = spare.put(std::mem::take(&mut self.bytes), Vec::len, most);
            drop(spare);
            drop(old);
            pool::see_to_memory();
        }
    }
}

/// New bytes, at least so many. A small file can claim to be larger than the memory, so there may be no room.
pub fn zeros(size: usize) -> Result<Vec<u8>> {
    let no_room = || Error::Memory(format!("there is no room for {size} bytes"));
    if size == 0 {
        return Ok(Vec::new());
    }
    let step = if size < STEP { SMALL_PAGE } else { STEP };
    let rounded = size.checked_next_multiple_of(step).and_then(layout);
    let rounded = rounded.and_then(|layout| Layout::from_size_align(layout.size(), 1).ok());
    let layout = rounded.ok_or_else(no_room)?;
    // SAFETY: the size is not 0.
    let start = from_system(|| NonNull::new(unsafe { alloc_zeroed(layout) })).ok_or_else(no_room)?;
    // SAFETY: this is all of the allocation, and nobody else uses it yet.
    prefer_large_pages(unsafe { slice::from_raw_parts_mut(start.cast().as_ptr(), layout.size()) });
    // SAFETY: the allocation has this size and the alignment of bytes, and all of them are 0.
    Ok(unsafe { Vec::from_raw_parts(start.as_ptr(), layout.size(), layout.size()) })
}

/// Have the system use large pages for new memory, if it has any and if it is worth it. It finds them in much less
/// time.
pub fn prefer_large_pages(room: &mut [MaybeUninit<u8>]) {
    #[cfg(target_os = "linux")]
    {
        let start = room.as_ptr() as usize;
        let (first, end) = (start.next_multiple_of(PAGE), (start + room.len()) / PAGE * PAGE);
        if first < end {
            // SAFETY: these pages are ours, and this only says what kind of pages would be best.
            unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = room;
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

/// The slices that this range is made of belong to the caller. Only Linux can do it.
fn populate_pages(#[cfg_attr(not(target_os = "linux"), expect(unused))] range: &std::ops::Range<usize>) {
    #[cfg(target_os = "linux")]
    {
        // No system has larger pages, apart from those that are made of many.
        const PAGES: usize = 1 << 16;
        let (start, end) = (range.start.next_multiple_of(PAGES), range.end / PAGES * PAGES);
        if start >= end {
            return;
        }
        // SAFETY: the caller may write to these pages, and this does not change them. Older systems do nothing.
        unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_POPULATE_WRITE) };
    }
}

/// A few sizes only, so that blocks of nearly the same size are the same. Nobody touches the pages at the end that are
/// not needed.
fn layout(size: usize) -> Option<Layout> {
    let step = match size {
        SMALL_PAGE.. => 1 << (size.ilog2() - 3),
        _ => 1,
    };
    let rounded = size.max(1).checked_next_multiple_of(step)?;
    let of_large_pages = size.checked_next_multiple_of(PAGE)?;
    let (size, align) = match size {
        LARGE.. if of_large_pages - size <= of_large_pages / LEFT_OVER => (of_large_pages, PAGE),
        LARGE.. => (rounded, PAGE),
        LONG.. => (rounded, direct::PAGE),
        _ => (rounded, ALIGNED),
    };
    Layout::from_size_align(size, align).ok()
}

/// Whether a block is made of large pages, if the system has them.
fn is_large(layout: &Layout) -> bool {
    layout.align() == PAGE
}

#[cfg(not(target_os = "linux"))]
fn has_large_pages() -> bool {
    false
}

#[cfg(target_os = "linux")]
fn has_large_pages() -> bool {
    static ANSWER: crate::lock::Once<bool> = crate::lock::Once::new();
    *ANSWER.get_or_init(|| {
        let modes = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled");
        modes.is_ok_and(|modes| !modes.contains("[never]"))
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The tests share the list, and so do others that have large arrays.
    pub static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub fn waiting() -> usize {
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
        let most = MOST / PART;
        assert!((most - (200 << 10)..=most).contains(&small()));
        clear();
        assert_eq!(small(), 0);
        // What takes less than a page does not wait.
        drop(Block::new(SMALL_PAGE - 1).unwrap());
        assert_eq!(small(), 0);
    }

    #[test]
    fn large_blocks_are_lent_when_no_thread_is_awake() {
        let _alone = ALONE.lock();
        clear();
        let lent = || BLOCKS.lock().waiting.iter().map(|(block, _)| block.lent).sum::<usize>();
        for size in [LONG, LARGE - 1, LARGE, PAGE + 1, LENT_AT_ONCE + 3 * PAGE] {
            pool::run(100, 2, |_| ());
            let block = Block::new(size).unwrap();
            let (size, is_large) = (block.layout.size(), size >= LARGE);
            assert!(!is_large || block.start.as_ptr().addr().is_multiple_of(PAGE));
            drop(block);
            let all = if is_large && has_large_pages() { size } else { 0 };
            let since = Instant::now();
            while lent() < all && since.elapsed() < Duration::from_secs(20) {
                std::thread::yield_now();
            }
            assert_eq!((waiting(), lent()), (size, all));
            clear();
        }
        settle();
        assert_eq!(lent(), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bytes_stay_as_they_are_in_a_block_that_was_lent() {
        let _alone = ALONE.lock();
        let size = 4 * PAGE;
        for is_large in [false, true] {
            clear();
            let block = Block::new(size).unwrap();
            // SAFETY: the block has these bytes, and nobody else uses them.
            unsafe { block.start.write_bytes(7, size) };
            if is_large {
                large::put(block)
            } else {
                drop(block)
            }
            settle();
            let block = Block::new(size - 5).unwrap();
            // SAFETY: as above, and all of them were written.
            let bytes = unsafe { slice::from_raw_parts(block.start.as_ptr(), size - 5) };
            let look = || {
                std::hint::black_box(bytes)
                    .iter()
                    .map(|&byte| u64::from(byte))
                    .sum::<u64>()
            };
            let first = look();
            // SAFETY: the pages are ours, and this only asks the system to take what it may.
            unsafe { libc::madvise(block.start.as_ptr().cast(), size, libc::MADV_PAGEOUT) };
            assert_eq!(look(), first);
        }
        clear();
    }

    /// The process gets no more memory than what it has now and so many bytes.
    #[cfg(target_os = "linux")]
    pub fn leave_only(more: u64) -> bool {
        let sizes = std::fs::read_to_string("/proc/self/statm").unwrap();
        let pages: u64 = sizes.split(' ').next().unwrap().parse().unwrap();
        let limit = libc::rlimit {
            rlim_cur: pages * SMALL_PAGE as u64 + more,
            rlim_max: libc::RLIM_INFINITY,
        };
        // SAFETY: this only sets a number.
        unsafe { libc::setrlimit(libc::RLIMIT_AS, &limit) == 0 }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn what_waits_goes_back_when_the_system_has_no_more() {
        use crate::lock::tests::holds_in_a_child;
        let asks: [fn() -> bool; 3] = [
            || Block::new(20 << 20).is_ok(),
            || zeros(20 << 20).is_ok(),
            || Buffer::new(20 << 20).is_ok(),
        ];
        let _alone = ALONE.lock();
        for ask in asks {
            assert!(holds_in_a_child(|| {
                drop(Block::new(100 << 20).unwrap());
                leave_only(5 << 20) && ask() && !Block::new(200 << 20).is_ok()
            }));
        }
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

    /// All that waits, in blocks, small ones and buffers.
    fn all_waiting() -> usize {
        waiting()
            + small()
            + BUFFERS
                .lock()
                .ours()
                .iter()
                .map(|(bytes, _)| bytes.len())
                .sum::<usize>()
    }

    fn free_some() {
        for size in [SMALL_PAGE, 100_000, SMALLEST, LONG, LARGE] {
            drop(Block::new(size).unwrap());
        }
        drop(Buffer::new(1 << 20).unwrap());
    }

    #[test]
    fn nothing_waits_if_nobody_wants_that() {
        let _alone = ALONE.lock();
        keep(0);
        free_some();
        assert_eq!(all_waiting(), 0);
        // A quarter of it is for small blocks, and one for buffers.
        keep(4 * SMALLEST);
        free_some();
        drop([(); 3].map(|()| Buffer::new(SMALLEST).unwrap()));
        assert!((1..=6 * SMALLEST).contains(&all_waiting()));
        assert_eq!(BUFFERS.lock().ours().len(), 1);
        keep(MOST);
    }

    #[test]
    fn a_thread_without_work_gives_memory_back() {
        let _alone = ALONE.lock();
        let is_empty_in_time = || {
            let since = Instant::now();
            while all_waiting() > 0 && since.elapsed() < 20 * LONGEST {
                std::thread::sleep(LONGEST / 50);
            }
            all_waiting() == 0
        };
        clear();
        pool::set_size(4);
        pool::run(8, 4, |_| ());
        free_some();
        assert!(all_waiting() > 0 && is_empty_in_time());
        // It also does so for what is freed when all threads sleep and none of them would wake up any more.
        std::thread::sleep(LONGEST / 10);
        free_some();
        assert!(all_waiting() > 0 && is_empty_in_time());
    }

    #[test]
    fn blocks_come_back() {
        let _alone = ALONE.lock();
        clear();
        for size in [SMALLEST + 5000, 5 << 18, LARGE + 5000, 5 << 19, 7 << 19, 100 << 20] {
            let block = Block::new(size).unwrap();
            let more = if size >= LARGE { size / 3 } else { size / 8 };
            assert!((size..=size + more).contains(&block.layout.size()));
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
        let counts = std::array::from_fn::<_, 5, _>(|_| {
            clear();
            let block = Block::new(size).unwrap();
            // SAFETY: the block has these bytes, and nobody else uses them. They are written before anybody reads them.
            let bytes = unsafe { std::slice::from_raw_parts_mut(block.start.as_ptr(), size) };
            populate(bytes.chunks_mut(5000));
            let before = faults();
            bytes.fill(1);
            faults() - before
        });
        // Now and then, a system with several memories takes some pages away to see who uses them.
        assert!(
            counts.iter().filter(|&&faults| faults < 100).count() >= 3,
            "{counts:?} faults"
        );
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
    fn what_waits_for_too_long_goes_back() {
        let _alone = ALONE.lock();
        clear();
        // Other tests have blocks as well, but none of these sizes.
        let sizes = [50, 10, 30, 20].map(|megabytes| layout(megabytes << 20).unwrap().size());
        let waiting = || {
            let spare = BLOCKS.lock();
            let all = spare.waiting.iter().map(|(block, _)| block.layout.size());
            all.filter(|size| sizes.contains(size)).collect::<Vec<_>>()
        };
        for size in sizes {
            drop(Block::new(size).unwrap());
        }
        trim();
        assert_eq!(waiting(), sizes);
        for (block, since) in &mut BLOCKS.lock().waiting {
            if sizes[..2].contains(&block.layout.size()) {
                *since -= LONGEST;
            }
        }
        trim();
        assert_eq!(waiting(), sizes[2..]);
        clear();
        assert!(waiting().is_empty());
    }

    #[test]
    fn large_blocks_have_whole_pages() {
        const MB: usize = 1 << 20;
        let size = |size: usize| {
            let layout = layout(size).unwrap();
            assert!(layout.size() >= size && layout.size().is_multiple_of(ALIGNED));
            (layout.size(), is_large(&layout))
        };
        assert_eq!(size(LARGE - 1), (LARGE, false));
        for (needed, all) in [
            (LARGE, 2),
            (2 * MB, 2),
            (3 * MB, 4),
            (9 * MB / 2, 6),
            (100 * MB - 7, 100),
        ] {
            assert_eq!(size(needed), (all * MB, true));
        }
        // Too much would be left over.
        assert_eq!(size(5 * MB / 2), (5 * MB / 2, true));
        assert_eq!(size(3 * MB - 1), (3 * MB, true));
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
    fn small_buffers_have_little_more_than_they_need() {
        let _alone = ALONE.lock();
        clear();
        let many: Vec<_> = (0..200).map(|_| Buffer::new(5000).unwrap()).collect();
        assert!(many.iter().all(|one| one.bytes.len() == 8192));
        drop(many);
        let waiting = || BUFFERS.lock().waiting.len();
        assert_eq!(waiting(), MANY_BUFFERS);
        // Larger ones still wait, and those that have not been used for longest go first if there are too many bytes.
        drop(Buffer::new(100_000).unwrap());
        assert_eq!(waiting(), MANY_BUFFERS + 1);
        assert_eq!(Buffer::new(8193).unwrap().bytes.len(), 2 * STEP);
        clear();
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
        drop(Buffer::new(6 << 20).unwrap());
        assert_ne!(Buffer::new(1 << 20).unwrap().bytes.len(), 6 << 20);
        assert_eq!(Buffer::new(3 << 20).unwrap().bytes.len(), 6 << 20);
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

    #[cfg(unix)]
    #[test]
    fn a_child_takes_none_of_its_parent() {
        let _alone = ALONE.lock();
        clear();
        drop((Block::new(LARGE).unwrap(), Block::new(SMALL_PAGE).unwrap()));
        drop((Block::new(SMALL_PAGE).unwrap(), Block::new(SMALL_PAGE).unwrap()));
        let _others = crate::lock::tests::FORKS.read();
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
