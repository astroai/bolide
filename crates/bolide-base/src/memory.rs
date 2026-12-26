//! Memory that comes back.
//!
//! The system sets every page to 0 before a program gets it, and that takes longer than to read an image from the page
//! cache. A loop that reads one image after the other needs as much memory each time, and what the last but one had is
//! free by then. So the blocks that were freed last stay here for a while.

use std::alloc::{Layout, alloc, dealloc};
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::lock::{Lock, process};
use crate::{Error, Result};

/// Memory starts at a multiple of this many bytes. With less, JAX makes a copy.
pub const ALIGNED: usize = 64;
/// The allocator gives smaller blocks again without a new page.
const SMALLEST: usize = 256 << 10;
/// Blocks from 4 MB on are made of large pages, if the system has them. Those have 2 MB.
const LARGE: usize = 4 << 20;
const PAGE: usize = 2 << 20;
/// No more bytes than this wait for somebody who needs them, and none for longer than this.
const MOST: usize = 256 << 20;
static KEPT: AtomicUsize = AtomicUsize::new(MOST);
const LONGEST: Duration = Duration::from_secs(10);

/// Room for some bytes, which can be anything at first.
pub(crate) struct Block {
    pub start: NonNull<u8>,
    layout: Layout,
}

// SAFETY: a `Block` owns its bytes.
unsafe impl Send for Block {}

/// Blocks that are free, with those at the end that were freed last.
#[derive(Default)]
struct Spare {
    blocks: Vec<(Block, Instant)>,
    /// The process that they were freed in. A child process would have to copy every page before it can write to it.
    process: u32,
}

static SPARE: Lock<Spare> = Lock::new(Spare {
    blocks: Vec::new(),
    process: 0,
});

impl Block {
    pub fn new(size: usize) -> Result<Block> {
        let no_room = || Error::Memory(format!("there is no room for {size} bytes"));
        let layout = layout(size).ok_or_else(no_room)?;
        if layout.size() >= SMALLEST {
            let mut spare = SPARE.lock();
            let known = spare.blocks.iter().rposition(|(block, _)| block.layout == layout);
            if let Some(index) = known.filter(|_| spare.process == process()) {
                return Ok(spare.blocks.remove(index).0);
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
        let size = self.layout.size();
        let most = KEPT.load(Relaxed);
        if !(SMALLEST..=most).contains(&size) {
            return self.free();
        }
        #[cfg(target_os = "linux")]
        if size >= LARGE && has_large_pages() {
            // The system may take them if it runs out of memory. For small pages, this costs as much time as new ones.
            // SAFETY: these pages are ours, and nobody needs any more what is there.
            unsafe { libc::madvise(self.start.as_ptr().cast(), size, libc::MADV_FREE) };
        }
        let us = Block {
            start: self.start,
            layout: self.layout,
        };
        let old = {
            let mut spare = SPARE.lock();
            let (now, mut room) = (Instant::now(), most - size);
            let is_ours = spare.process == process();
            let stay = spare.blocks.iter().rev().take_while(|(block, since)| {
                let fits = block.layout.size() <= room;
                room = room.saturating_sub(block.layout.size());
                fits && is_ours && now.duration_since(*since) < LONGEST
            });
            let old = spare.blocks.len() - stay.count();
            let old: Vec<_> = spare.blocks.drain(..old).collect();
            spare.blocks.push((us, now));
            spare.process = process();
            old
        };
        free(old);
    }
}

fn free(blocks: Vec<(Block, Instant)>) {
    for (block, _) in blocks {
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
    let blocks = std::mem::take(&mut SPARE.lock().blocks);
    free(blocks);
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
    let align = if size >= LARGE { PAGE } else { ALIGNED };
    let step = match size.max(1) {
        size if size < SMALLEST => 1,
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
        SPARE.lock().blocks.iter().map(|(block, _)| block.layout.size()).sum()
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
        for size in [0, 1, 63, 64, 1000, SMALLEST - 1] {
            let block = Block::new(size).unwrap();
            assert_eq!(block.start.as_ptr() as usize % ALIGNED, 0);
            assert_eq!(block.layout.size(), size.max(1));
        }
        for size in [usize::MAX, isize::MAX as usize, 1 << 60] {
            assert!(matches!(Block::new(size), Err(Error::Memory(_))));
        }
    }

    #[test]
    fn a_child_takes_none_of_its_parent() {
        let _alone = ALONE.lock();
        clear();
        drop(Block::new(LARGE).unwrap());
        // SAFETY: the child only asks for memory and ends.
        unsafe {
            let child = libc::fork();
            if child == 0 {
                let block = Block::new(LARGE);
                let is_new = block.is_ok() && SPARE.lock().blocks.len() == 1;
                drop(block);
                libc::_exit(i32::from(!is_new || SPARE.lock().blocks.len() != 1));
            }
            let mut status = -1;
            libc::waitpid(child, &mut status, 0);
            assert_eq!(status, 0);
        }
        clear();
    }
}
