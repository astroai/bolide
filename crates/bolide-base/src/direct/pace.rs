//! How quick disks are, and the system with their files, as far as this process has seen.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::lock::Lock;
use crate::memory;

/// What a disk has shown counts for so long. Then other processes may have left it, or come to it.
const WHILE: Duration = Duration::from_secs(60);
/// Any disk is slow at times. One that was too slow gets its next chance after this, and then after twice as long each
/// time.
const NEXT_CHANCE: Duration = Duration::from_secs(1);
/// A disk is quick if it needs no more nanoseconds than this for a byte. A processor takes half as long to get one through
/// the page cache, and does nothing else meanwhile.
const QUICK: f64 = 0.5;
/// So many requests that went past the page cache are known.
const PAST: usize = 1 << 10;
/// A system that shows many pages at once needs half of this for a byte or less, and one that shows each alone twice as
/// much, which is as long as a copy takes on a good machine.
const SHOWN: f64 = 0.04;
/// Files with fewer bytes than this always stay in memory.
const LARGE: u64 = 512 << 20;

/// What a disk has shown.
pub struct Disk {
    device: u64,
    /// Whether it is quick.
    reads: Lock<Option<Seen<bool>>>,
    writes: Lock<Option<Seen<Writes>>>,
    maps: Lock<Option<Seen<bool>>>,
    /// What went past the page cache, with the number of its file, and the last at the end.
    past: Lock<VecDeque<(u64, Range<u64>)>>,
}

/// What a disk has shown when somebody wrote to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Writes {
    /// Whether it takes bytes quicker than the page cache does.
    pub is_quick: bool,
    /// Nanoseconds that a byte takes through the page cache.
    pub cost: f64,
}

/// Something that was seen, and until when that counts.
#[derive(Clone, Copy)]
struct Seen<T> {
    what: T,
    until: Instant,
    /// If it was not good, how long the next one counts that is not good either.
    next_chance: Duration,
}

impl<T: Copy> Seen<T> {
    fn last(seen: &Lock<Option<Seen<T>>>) -> Option<T> {
        let seen = seen.lock().filter(|seen| Instant::now() <= seen.until);
        seen.map(|seen| seen.what)
    }

    fn note(seen: &Lock<Option<Seen<T>>>, what: T, is_good: bool) {
        let mut seen = seen.lock();
        let next_chance = seen.as_ref().map_or(NEXT_CHANCE, |seen| seen.next_chance);
        let (lasts, next_chance) = match is_good {
            true => (WHILE, NEXT_CHANCE),
            false => (next_chance, WHILE.min(next_chance * 2)),
        };
        *seen = Some(Seen {
            what,
            until: Instant::now() + lasts,
            next_chance,
        });
    }
}

static DISKS: Lock<Vec<&'static Disk>> = Lock::new(Vec::new());

impl Disk {
    /// The disk with this number, which the system gives to each.
    pub fn on(device: u64) -> &'static Disk {
        let mut disks = DISKS.lock();
        if let Some(disk) = disks.iter().find(|disk| disk.device == device) {
            return disk;
        }
        // There are never many of them.
        let disk = Box::leak(Box::new(Disk::new(device)));
        disks.push(disk);
        disk
    }

    fn new(device: u64) -> Disk {
        Disk {
            device,
            reads: Lock::default(),
            writes: Lock::default(),
            maps: Lock::default(),
            past: Lock::default(),
        }
    }

    /// A disk that nobody else has.
    #[cfg(test)]
    pub fn known(is_quick: Option<bool>) -> &'static Disk {
        let disk = Box::leak(Box::new(Disk::new(0)));
        if let Some(is_quick) = is_quick {
            Seen::note(&disk.reads, is_quick, is_quick);
        }
        disk
    }

    /// Whether it is so quick that reads should go past the page cache, if this process has seen that lately.
    pub fn is_quick(&self) -> Option<bool> {
        Seen::last(&self.reads)
    }

    /// It took so long to get so many bytes through the page cache.
    pub fn note_first(&self, bytes: u64, took: Duration) {
        let is_quick = took.as_nanos() as f64 <= QUICK * bytes as f64;
        Seen::note(&self.reads, is_quick, is_quick);
    }

    /// It took some threads so long to get so many bytes past the page cache and to do something with them. All of them
    /// together have waited for a part of this time.
    pub fn note(&self, bytes: u64, took: Duration, threads: usize, waited: Duration) {
        let is_quick = took.as_nanos() as f64 <= QUICK * bytes as f64;
        // Otherwise the threads were the slower ones, and nobody knows what the disk can do.
        if is_quick || waited > took * threads as u32 / 2 {
            Seen::note(&self.reads, is_quick, is_quick);
        }
    }

    /// Whether these bytes of a file went past the page cache before. If not, they are about to do that.
    pub fn comes_again(&self, file: u64, bytes: &Range<u64>) -> bool {
        let mut past = self.past.lock();
        let has_them =
            |(other, range): &(u64, Range<u64>)| *other == file && range.start <= bytes.start && bytes.end <= range.end;
        if let Some(place) = past.iter().position(has_them) {
            past.remove(place);
            return true;
        }
        if past.len() == PAST {
            past.pop_front();
        }
        past.push_back((file, bytes.clone()));
        false
    }

    /// What this process has seen lately when it wrote to the disk.
    pub fn writes(&self) -> Option<Writes> {
        Seen::last(&self.writes)
    }

    pub fn note_writes(&self, writes: Writes) {
        Seen::note(&self.writes, writes, writes.is_quick);
    }

    /// Whether the system shows a page of the disk's files in less time than it takes to copy it, if this process has
    /// seen that lately.
    pub fn shows_quickly(&self) -> Option<bool> {
        Seen::last(&self.maps)
    }

    /// It took so long to show so many bytes that the page cache has.
    pub fn note_shown(&self, bytes: u64, took: Duration) -> bool {
        let is_quick = took.as_nanos() as f64 <= SHOWN * bytes as f64;
        Seen::note(&self.maps, is_quick, is_quick);
        is_quick
    }
}

/// Forget what went past the page cache.
pub fn forget() {
    let disks = DISKS.lock().clone();
    for disk in disks {
        disk.past.lock().clear();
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
        const BYTES: u64 = 100_000_000;
        let ms = Duration::from_millis;
        let disk = Disk::known(None);
        assert_eq!(disk.is_quick(), None);
        disk.note_first(BYTES, ms(51));
        assert_eq!(disk.is_quick(), Some(false));
        disk.note_first(BYTES, ms(50));
        assert_eq!(disk.is_quick(), Some(true));
        // Here the threads have something else to do for most of the time.
        disk.note(BYTES, ms(200), 4, ms(400));
        assert_eq!(disk.is_quick(), Some(true));
        disk.note(BYTES, ms(200), 4, ms(401));
        assert_eq!(disk.is_quick(), Some(false));
        disk.note(BYTES, ms(50), 4, ms(200));
        assert_eq!(disk.is_quick(), Some(true));
        assert!(!is_huge(1 << 20) && is_huge(u64::MAX));
    }

    #[test]
    fn what_comes_again_is_known() {
        let disk = Disk::known(None);
        assert!(!disk.comes_again(1, &(100..200)));
        assert!(!disk.comes_again(2, &(100..200)) && !disk.comes_again(1, &(100..201)));
        // It is known once, because the page cache should have it from then on.
        assert!(disk.comes_again(1, &(150..200)) && disk.comes_again(1, &(150..200)));
        assert!(!disk.comes_again(1, &(150..200)));
        for file in 0..PAST as u64 {
            disk.comes_again(10 + file, &(0..1));
        }
        assert!(!disk.comes_again(2, &(100..200)) && disk.past.lock().len() == PAST);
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
        assert_eq!(disk.shows_quickly(), None);
        assert!(disk.note_shown(1_000_000, Duration::from_micros(20)) && disk.shows_quickly() == Some(true));
        assert!(!disk.note_shown(1_000_000, Duration::from_micros(80)) && disk.shows_quickly() == Some(false));
    }
}
