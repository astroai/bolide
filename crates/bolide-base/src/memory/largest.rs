//! The last block that was larger than everything else that waits.
//!
//! For an image of some gigabytes, the system takes as long to set new memory to 0 as it takes to read the pixels from
//! the page cache. So this block waits as well, and the system can [take its pages](super::settle) meanwhile if it needs
//! them. But whoever looks at what the program takes sees them as long as they are there. So it does not need another call
//! to go.

use std::alloc::Layout;
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use super::{Block, LONGEST, available, free, has_large_pages};
use crate::lock::{Lock, process};

/// The tests cannot wait for that long.
const WHILE: Duration = if cfg!(test) {
    Duration::from_millis(500)
} else {
    LONGEST
};
/// It takes no more than one of so many parts of the memory that is left.
const PART: u64 = 2;

struct Largest {
    block: Option<(Block, Instant)>,
    /// Whether a thread sees to it that it goes.
    is_watched: bool,
    /// As in [`Spare`](super::Spare).
    process: u32,
}

static LAST: Lock<Largest> = Lock::new(Largest::new());

impl Default for Largest {
    fn default() -> Largest {
        Largest::new()
    }
}

impl Largest {
    const fn new() -> Largest {
        Largest {
            block: None,
            is_watched: false,
            process: 0,
        }
    }

    fn take(&mut self) -> Option<Block> {
        let is_ours = self.process == process();
        self.block.take_if(|_| is_ours).map(|(block, _)| block)
    }
}

/// The block that waits, if it has this layout. Any other one goes, so that the next one has room.
pub fn take(layout: Layout) -> Option<Block> {
    let block = LAST.lock().take()?;
    if block.layout == layout {
        return Some(block);
    }
    free([block]);
    None
}

pub fn put(block: Block) {
    let size = block.layout.size() as u64;
    if is_limited() || !has_large_pages() || available().is_none_or(|memory| size > memory / PART) {
        return free([block]);
    }
    let (old, is_watched) = {
        let mut last = LAST.lock();
        if last.process != process() {
            // It belongs to the parent.
            std::mem::forget(std::mem::take(&mut *last));
            last.process = process();
        }
        let old = last.block.replace((block, Instant::now()));
        (old, std::mem::replace(&mut last.is_watched, true))
    };
    free(old.map(|(block, _)| block));
    if !is_watched {
        let watcher = thread::Builder::new().name("bolide-memory".into()).stack_size(1 << 16);
        if watcher.spawn(watch).is_err() {
            LAST.lock().is_watched = false;
            clear();
        }
    }
}

/// See [`super::settle`]. The block goes if the system does not take its pages.
pub fn settle() {
    loop {
        let mut last = LAST.lock();
        let is_ours = last.process == process();
        let Some((block, _)) = last.block.as_mut().filter(|(block, _)| is_ours && block.is_to_lend()) else {
            return;
        };
        if !block.lend() {
            let block = last.take();
            drop(last);
            return free(block);
        }
    }
}

pub fn clear() {
    let block = LAST.lock().take();
    free(block);
}

/// Wait until nobody has come for the block for a while. This thread ends as soon as there is none.
fn watch() {
    loop {
        let (left, old) = {
            let mut last = LAST.lock();
            let left = match &last.block {
                Some((_, since)) => WHILE.saturating_sub(since.elapsed()),
                None => {
                    last.is_watched = false;
                    return;
                }
            };
            (left, if left.is_zero() { last.take() } else { None })
        };
        free(old);
        thread::sleep(left);
    }
}

/// Whether the system counts memory that nobody uses.
fn is_limited() -> bool {
    static ANSWER: OnceLock<bool> = OnceLock::new();
    *ANSWER.get_or_init(|| {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: this writes to `limit` and to nothing else.
        let is_known = unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut limit) } == 0;
        let mode = std::fs::read_to_string("/proc/sys/vm/overcommit_memory");
        !is_known || limit.rlim_cur != libc::RLIM_INFINITY || mode.is_ok_and(|mode| mode.trim() == "2")
    })
}

#[cfg(test)]
mod tests {
    use super::super::{MOST, tests::ALONE};
    use super::*;

    #[test]
    fn the_last_large_block_waits_for_a_while() {
        let _alone = ALONE.lock();
        clear();
        let size = MOST + 5;
        let one = Block::new(size).unwrap();
        let start = one.start;
        drop(one);
        let is_there = || LAST.lock().block.is_some();
        // Not on a machine without large pages.
        if !is_there() {
            return;
        }
        let one = Block::new(size - 1).unwrap();
        assert!(one.start == start && !is_there());
        let other = Block::new(size).unwrap();
        assert!(other.start != start);
        drop(one);
        // The last one takes its place.
        drop(other);
        assert_ne!(Block::new(size).unwrap().start, start);
        assert!(is_there());
        // One of another size has to have room.
        drop(Block::new(size + size / 2).unwrap());
        assert!(LAST.lock().block.as_ref().unwrap().0.layout.size() > size + size / 4);
        super::super::clear();
        assert!(!is_there());

        drop(Block::new(size).unwrap());
        thread::sleep(WHILE + Duration::from_millis(300));
        assert!(!is_there() && !LAST.lock().is_watched);
    }
}
