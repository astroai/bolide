//! Small blocks that were freed.
//!
//! Whoever frees a batch of cutouts gives back hundreds at once, and an allocator hands their pages back to the system. The
//! next batch would wait for new ones, for longer than it takes to read it.

use std::time::Instant;

use super::{Block, LONGEST, SMALL_PAGE, SMALLEST};
use crate::lock::process;

/// There are this many sizes of them.
const SIZES: usize = 8 * (SMALLEST / SMALL_PAGE).ilog2() as usize;
/// After so many small blocks, look which of them nobody needs.
const LOOK: u32 = 256;

pub struct Small {
    /// Those of each size, with that at the end which was freed last.
    pub waiting: [Vec<Block>; SIZES],
    /// So many of each size have waited all the time since then.
    idle: [usize; SIZES],
    pub since: Option<Instant>,
    /// What all of them take.
    pub bytes: usize,
    /// How many have come since the last look.
    count: u32,
    /// As in [`Spare`](super::Spare).
    pub process: u32,
}

impl Default for Small {
    fn default() -> Small {
        Small::new()
    }
}

impl Small {
    pub const fn new() -> Small {
        Small {
            waiting: [const { Vec::new() }; SIZES],
            idle: [0; SIZES],
            since: None,
            bytes: 0,
            count: 0,
            process: 0,
        }
    }

    /// The place of a size among those that [`layout`](super::layout) makes, which are eight for each power of two.
    fn place(size: usize) -> usize {
        let power = size.ilog2();
        8 * (power - SMALL_PAGE.ilog2()) as usize + (size >> (power - 3)) - 8
    }

    pub fn take(&mut self, size: usize) -> Option<Block> {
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
    pub fn put(&mut self, block: Block, most: usize) -> Vec<Block> {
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

    /// Whether some of this process wait.
    pub fn is_waiting(&self) -> bool {
        self.bytes > 0 && self.process == process()
    }

    /// All of them.
    pub fn take_all(&mut self) -> Vec<Block> {
        let all = std::mem::take(self);
        if all.process == process() {
            return all.waiting.into_iter().flatten().collect();
        }
        std::mem::forget(all);
        Vec::new()
    }

    /// Those that nobody has needed for a while.
    pub fn idle(&mut self) -> Vec<Block> {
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
