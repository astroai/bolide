//! Large blocks that have no room among the others that wait.
//!
//! For an image of some gigabytes, the system takes as long to set new memory to 0 as it takes to read the pixels from
//! the page cache. The same goes for ten images of some hundred megabytes. So these blocks wait as well, and the system
//! can [take their pages](super::settle) meanwhile if it needs them. But whoever looks at what the program takes sees
//! them as long as they are there. So they do not need another call to go.

use std::alloc::Layout;
use std::thread;

use super::{Block, LONGEST, MOST, Spare, available, free, has_large_pages, roughly_available};
#[cfg(unix)]
use crate::lock::Once;
use crate::lock::{Lock, process};

/// All together take no more than one of so many parts of the memory that is left.
const PART: u64 = 8;
/// One that is larger than that waits alone, but only up to this part.
const PART_FOR_ONE: u64 = 2;

struct Large {
    spare: Spare<Block>,
    /// Whether a thread sees to it that they go.
    is_watched: bool,
}

static ALL: Lock<Large> = Lock::new(Large::new());

impl Default for Large {
    fn default() -> Large {
        Large::new()
    }
}

impl Large {
    const fn new() -> Large {
        Large {
            spare: Spare::new(),
            is_watched: false,
        }
    }

    /// All blocks of this process.
    fn take(&mut self) -> Vec<Block> {
        let count = self.spare.ours().len();
        self.first(count)
    }

    fn first(&mut self, count: usize) -> Vec<Block> {
        let blocks = self.spare.waiting.drain(..count);
        blocks.map(|(block, _)| block).collect()
    }
}

/// A block with this layout, if one waits. Whoever needs one that is larger than any other gets the room of all of them
/// instead.
pub fn take(layout: Layout) -> Option<Block> {
    let mut all = ALL.lock();
    if let Some(block) = all.spare.take(layout) {
        return Some(block);
    }
    if layout.size() > MOST {
        let old = all.take();
        drop(all);
        free(old);
    }
    None
}

pub fn put(block: Block) {
    let size = block.layout.size();
    let has_room = || size <= MOST || available().is_some_and(|memory| size as u64 <= memory / PART_FOR_ONE);
    if is_limited() || !has_large_pages() || !has_room() {
        return free([block]);
    }
    let most = (roughly_available() / PART).try_into().unwrap_or(usize::MAX);
    let (old, is_watched) = {
        let mut all = ALL.lock();
        if all.spare.process != process() {
            // They belong to the parent.
            std::mem::forget(std::mem::take(&mut *all));
        }
        let old = all.spare.put(block, |block| block.layout.size(), most);
        (old, std::mem::replace(&mut all.is_watched, true))
    };
    free(old.into_iter().map(|(block, _)| block));
    if !is_watched {
        let watcher = thread::Builder::new().name("bolide-memory".into()).stack_size(1 << 16);
        if watcher.spawn(watch).is_err() {
            ALL.lock().is_watched = false;
            clear();
        }
    }
}

/// See [`super::settle`]. A block goes if the system does not take its pages.
pub fn settle() {
    loop {
        let mut all = ALL.lock();
        let Some(place) = all.spare.ours().iter().position(|(block, _)| block.is_to_lend()) else {
            return;
        };
        if !all.spare.waiting[place].0.lend() {
            let (block, _) = all.spare.waiting.remove(place);
            drop(all);
            free([block]);
        }
    }
}

pub fn clear() {
    let old = ALL.lock().take();
    free(old);
}

/// Wait until nobody has come for a block for a while. This thread ends as soon as there is none.
fn watch() {
    loop {
        let (old, next) = {
            let mut all = ALL.lock();
            let waiting = &all.spare.waiting;
            let count = waiting
                .iter()
                .take_while(|(_, since)| since.elapsed() >= LONGEST)
                .count();
            let old = all.first(count);
            let next = all.spare.waiting.first();
            let next = next.map(|(_, since)| LONGEST.saturating_sub(since.elapsed()));
            all.is_watched = next.is_some();
            (old, next)
        };
        free(old);
        let Some(next) = next else {
            return;
        };
        thread::sleep(next);
    }
}

/// Whether the system counts memory that nobody uses. Windows always does.
#[cfg(not(unix))]
fn is_limited() -> bool {
    true
}

/// Whether the system counts memory that nobody uses.
#[cfg(unix)]
fn is_limited() -> bool {
    static ANSWER: Once<bool> = Once::new();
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
    use std::time::Duration;

    use super::super::tests::{ALONE, waiting};
    use super::super::{clear, layout};
    use super::*;

    /// The sizes of those that wait here.
    fn sizes() -> Vec<usize> {
        let all = ALL.lock();
        all.spare.ours().iter().map(|(block, _)| block.layout.size()).collect()
    }

    fn free_one(size: usize) {
        drop(Block::new(size).unwrap());
    }

    #[test]
    fn the_last_large_block_waits_for_a_while() {
        let _alone = ALONE.lock();
        clear();
        let size = MOST + 5;
        let one = Block::new(size).unwrap();
        let start = one.start;
        drop(one);
        // Not on a machine without large pages.
        if sizes().is_empty() {
            return;
        }
        let one = Block::new(size - 1).unwrap();
        assert!(one.start == start && sizes().is_empty());
        let other = Block::new(size).unwrap();
        assert!(other.start != start);
        drop((one, other));
        // The one that was freed last comes back first.
        assert_ne!(Block::new(size).unwrap().start, start);
        // One of another size has to have room.
        free_one(size + size / 2);
        assert_eq!(sizes(), [layout(size + size / 2).unwrap().size()]);
        clear();
        assert!(sizes().is_empty());

        free_one(size);
        thread::sleep(LONGEST + Duration::from_millis(300));
        assert!(sizes().is_empty() && !ALL.lock().is_watched);
    }

    #[test]
    fn several_blocks_wait_that_are_larger_than_the_limit_together() {
        let _alone = ALONE.lock();
        clear();
        let (size, count) = (100 << 20, 5);
        if roughly_available() / PART < (count * size) as u64 || !has_large_pages() {
            return;
        }
        let new = || (0..count).map(|_| Block::new(size).unwrap()).collect::<Vec<_>>();
        let starts = |blocks: &[Block]| {
            let mut starts: Vec<_> = blocks.iter().map(|block| block.start).collect();
            starts.sort_unstable();
            starts
        };
        let blocks = new();
        let first = starts(&blocks);
        drop(blocks);
        // Two have room among the others.
        assert_eq!((waiting(), sizes().len()), (2 * size, 3));
        for _ in 0..3 {
            let blocks = new();
            assert!(starts(&blocks) == first && waiting() == 0 && sizes().is_empty());
        }
        // Smaller ones are not worth it, because the system could not take them back.
        clear();
        let small = 1 << 20;
        let blocks: Vec<_> = (0..400).map(|_| Block::new(small).unwrap()).collect();
        drop(blocks);
        assert!(waiting() <= MOST && sizes().is_empty());
        clear();
    }
}
