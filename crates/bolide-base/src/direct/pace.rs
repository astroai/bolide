//! How quick disks are, as far as this process has seen.

use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::lock::Lock;
use crate::memory;

/// What a disk has shown counts for so long. Then other processes may have left it, or come to it.
const WHILE: Duration = Duration::from_secs(60);
/// Any disk is slow at times. One that was too slow for writes gets its next chance after this, and then after twice as
/// long each time.
const NEXT_CHANCE: Duration = Duration::from_secs(1);
/// A disk is quick if a thread that reads through the page cache waits for less than this part of the time.
const QUICK: u32 = 4;
/// So many nanoseconds takes a thread to copy a byte that the page cache has. Threads are too many for a disk if they wait
/// longer than that for its bytes.
const COPY: f64 = 0.15;
/// Files with fewer bytes than this always stay in memory.
const LARGE: u64 = 512 << 20;

/// What a disk has shown.
pub struct Disk {
    device: u64,
    shown: Lock<Shown>,
    writes: Lock<Option<SeenWrites>>,
}

/// What a disk has shown when somebody wrote to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Writes {
    /// Whether it takes bytes quicker than the page cache does.
    pub is_quick: bool,
    /// Nanoseconds that a byte takes through the page cache.
    pub cost: f64,
}

#[derive(Clone, Copy)]
struct SeenWrites {
    writes: Writes,
    until: Instant,
    next_chance: Duration,
}

#[derive(Clone, Copy, Default)]
struct Shown {
    /// Whether it is quicker than the page cache can take its bytes.
    is_quick: Option<bool>,
    /// So many threads were too many for it: those that only copy, and those that decode.
    too_many: [Option<usize>; 2],
    until: Option<Instant>,
}

impl Disk {
    /// The disk with this file.
    pub fn of(about: &Metadata) -> &'static Disk {
        static ALL: Lock<Vec<&'static Disk>> = Lock::new(Vec::new());
        let (device, mut all) = (about.dev(), ALL.lock());
        if let Some(disk) = all.iter().find(|disk| disk.device == device) {
            return disk;
        }
        // There are never many of them.
        let disk = Box::leak(Box::new(Disk {
            device,
            shown: Lock::default(),
            writes: Lock::default(),
        }));
        all.push(disk);
        disk
    }

    /// A disk that nobody else has.
    #[cfg(test)]
    pub fn known(is_quick: Option<bool>) -> &'static Disk {
        let until = is_quick.map(|_| Instant::now() + WHILE);
        let shown = Shown {
            is_quick,
            until,
            ..Shown::default()
        };
        Box::leak(Box::new(Disk {
            device: 0,
            shown: Lock::new(shown),
            writes: Lock::default(),
        }))
    }

    fn shown(&self) -> Shown {
        let mut shown = self.shown.lock();
        if shown.until.is_some_and(|until| Instant::now() > until) {
            *shown = Shown::default();
        }
        *shown
    }

    /// Whether it is quicker than the page cache can take its bytes, if this process has seen that lately.
    pub fn is_quick(&self) -> Option<bool> {
        self.shown().is_quick
    }

    /// Whether it seems to have enough for so many threads.
    pub fn feeds(&self, threads: usize, has_decoders: bool) -> bool {
        let shown = self.shown();
        shown.is_quick == Some(true) && shown.too_many[usize::from(has_decoders)].is_none_or(|many| threads < many)
    }

    /// A thread has read a few megabytes through the page cache, and was busy for a part of this time.
    pub fn note_first(&self, took: Duration, busy: Duration) {
        *self.shown.lock() = Shown {
            is_quick: Some(took.saturating_sub(busy) < took / QUICK),
            until: Some(Instant::now() + WHILE),
            ..Shown::default()
        };
    }

    /// What this process has seen lately when it wrote to the disk.
    pub fn writes(&self) -> Option<Writes> {
        let seen = self.writes.lock().filter(|seen| Instant::now() <= seen.until);
        seen.map(|seen| seen.writes)
    }

    pub fn note_writes(&self, writes: Writes) {
        let mut seen = self.writes.lock();
        let next_chance = seen.as_ref().map_or(NEXT_CHANCE, |seen| seen.next_chance);
        let (lasts, next_chance) = match writes.is_quick {
            true => (WHILE, NEXT_CHANCE),
            false => (next_chance, WHILE.min(next_chance * 2)),
        };
        *seen = Some(SeenWrites {
            writes,
            until: Instant::now() + lasts,
            next_chance,
        });
    }

    /// Threads have read so many bytes past the page cache, and all of them together waited for so long.
    pub fn note(&self, threads: usize, has_decoders: bool, bytes: u64, waited: Duration) {
        if waited.as_nanos() as f64 > COPY * bytes as f64 {
            let many = &mut self.shown.lock().too_many[usize::from(has_decoders)];
            *many = Some(many.map_or(threads, |many| many.min(threads)));
        }
    }
}

/// Whether so many bytes would hardly stay in memory.
pub fn is_huge(bytes: u64) -> bool {
    static MEMORY: AtomicU64 = AtomicU64::new(0);
    if bytes < LARGE {
        return false;
    }
    // Which memory others use changes all the time, but not by orders of magnitude.
    let memory = match MEMORY.load(Relaxed) {
        0 => {
            let memory = memory::available().unwrap_or(u64::MAX);
            MEMORY.store(memory, Relaxed);
            memory
        }
        memory => memory,
    };
    bytes > memory / 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disk_is_quick_until_threads_wait_for_it() {
        let ms = Duration::from_millis;
        let disk = Disk::known(None);
        assert_eq!(disk.is_quick(), None);
        assert!(!disk.feeds(1, false));
        disk.note_first(ms(10), ms(5));
        assert_eq!(disk.is_quick(), Some(false));
        disk.note_first(ms(10), ms(9));
        assert_eq!(disk.is_quick(), Some(true));
        disk.note(4, false, 100_000_000, ms(10));
        assert!(disk.feeds(4, false) && disk.feeds(4, true));
        disk.note(4, false, 100_000_000, ms(30));
        assert!(disk.feeds(3, false) && !disk.feeds(4, false) && disk.feeds(8, true));
        // After a while, all of that is forgotten.
        disk.shown.lock().until = Some(Instant::now());
        std::thread::sleep(ms(1));
        assert_eq!(disk.is_quick(), None);
        assert!(!is_huge(1 << 20) && is_huge(u64::MAX));
    }

    #[test]
    fn a_disk_that_was_slow_gets_another_chance() {
        let disk = Disk::known(None);
        let note = |is_quick| {
            disk.note_writes(Writes { is_quick, cost: 0.5 });
            let seen = disk.writes.lock().unwrap();
            (seen.until - Instant::now()).as_secs_f64().ceil() as u64
        };
        assert_eq!([false, false, false, true, false].map(note), [1, 2, 4, 60, 1]);
        assert_eq!((0..9).map(|_| note(false)).max(), Some(60));
        assert!(!disk.writes().unwrap().is_quick);
    }
}
