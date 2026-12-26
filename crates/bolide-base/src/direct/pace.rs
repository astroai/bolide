//! How quick disks are, as far as this process has seen.

use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::lock::Lock;

/// What a disk has shown counts for so long. Then other processes may have left it, or come to it.
const WHILE: Duration = Duration::from_secs(60);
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
            let memory = memory().unwrap_or(u64::MAX);
            MEMORY.store(memory, Relaxed);
            memory
        }
        memory => memory,
    };
    bytes > memory / 2
}

/// The memory that this process can use, if the system tells: what the machine has left, or less in a container.
fn memory() -> Option<u64> {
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
}
