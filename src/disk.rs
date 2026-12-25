//! Bytes of a file. At first every request reads the ranges that it needs, and when that was done often enough, all
//! tiles are read once and stay in memory.

use std::fs::File;
use std::ops::{Deref, Range};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::kernels::PADDING;
use crate::{Result, file_error};

/// Longer ranges are read in parts of this size, so that all readers have work.
const LONGEST_READ: usize = 1 << 20;
/// [`Disk::read`] takes at least this many bytes at once. Most headers are shorter, and so are most tables.
const SHORTEST_READ: u64 = 1 << 16;
/// Bytes that the page cache delivers while it answers one more read.
const CACHED_GAP: u64 = 1 << 12;

pub struct Disk {
    file: File,
    pub size: u64,
    /// What [`Disk::read`] read last.
    window: Mutex<Piece>,
    /// Whether the last read was so fast that its bytes must have been in the page cache.
    is_cached: AtomicBool,
}

/// Bytes of a file from `start` on. Pieces of the same read share their memory.
#[derive(Clone, Default)]
pub struct Piece {
    data: Arc<Vec<u8>>,
    start: u64,
    part: Range<usize>,
}

impl Piece {
    fn part(&self, range: &Range<u64>) -> Option<Piece> {
        let place = |at: u64| usize::try_from(at.checked_sub(self.start)?).ok();
        let part = place(range.start)?..place(range.end)?;
        (part.end <= self.data.len()).then(|| Piece { part, ..self.clone() })
    }
}

impl Deref for Piece {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.data[self.part.clone()]
    }
}

impl Disk {
    pub fn open(path: &Path) -> Result<Disk> {
        let open = || {
            // Opening a pipe would wait for its other end.
            if !std::fs::metadata(path)?.is_file() {
                return Err(std::io::Error::other("not a file"));
            }
            let file = File::open(path)?;
            Ok(Disk {
                size: file.metadata()?.len(),
                file,
                window: Mutex::default(),
                is_cached: AtomicBool::new(false),
            })
        };
        open().map_err(|error| file_error!("{error}"))
    }

    /// Read a range of a header or a table. What follows it is read as well, so that the next call may not have to:
    /// on shared storage, every read is a round trip. To read several ranges in one go, read all of them first.
    pub fn read(&self, range: Range<u64>) -> Result<Piece> {
        self.check(&range)?;
        let mut window = self.window.lock().unwrap();
        if let Some(piece) = window.part(&range) {
            return Ok(piece);
        }
        let end = range.end.max(range.start.saturating_add(SHORTEST_READ).min(self.size));
        let mut data = vec![0; (end - range.start) as usize];
        self.read_exact(range.start, &mut data)?;
        *window = Piece {
            part: 0..data.len(),
            data: Arc::new(data),
            start: range.start,
        };
        Ok(window.part(&range).expect("it was just read"))
    }

    /// Read ranges that do not overlap and are in the order of the file, with up to `readers` reads at the same time.
    /// They replace what is in `bytes`.
    pub fn read_many(&self, ranges: &[Range<u64>], readers: usize, bytes: &mut Bytes) -> Result<()> {
        bytes.parts.clear();
        let mut size = 0;
        for range in ranges {
            bytes.parts.push(Part {
                start: range.start,
                end: range.end,
                at: size,
            });
            size += self.check(range)?;
        }
        if bytes.data.len() < size + PADDING {
            bytes.data = vec![0; size + PADDING];
        }
        let (mut jobs, mut rest) = (Vec::with_capacity(ranges.len()), &mut bytes.data[..size]);
        for range in ranges {
            let (part, after) = rest.split_at_mut((range.end - range.start) as usize);
            jobs.extend((range.start..).step_by(LONGEST_READ).zip(part.chunks_mut(LONGEST_READ)));
            rest = after;
        }
        in_parallel(readers, jobs, |(at, bytes)| self.read_exact(at, bytes))
    }

    /// The length of a range. It is compared with the size of the file before any memory is set aside.
    fn check(&self, range: &Range<u64>) -> Result<usize> {
        if range.start > range.end || range.end > self.size {
            return Err(file_error!(
                "the file ends at byte {}, before byte {}",
                self.size,
                range.end
            ));
        }
        Ok((range.end - range.start) as usize)
    }

    fn read_exact(&self, at: u64, bytes: &mut [u8]) -> Result<()> {
        let start = Instant::now();
        let read = self.file.read_exact_at(bytes, at);
        // No disk answers in 25 microseconds, and the page cache delivers more than a gigabyte per second.
        let limit = Duration::from_nanos(25_000 + bytes.len() as u64);
        self.is_cached.store(start.elapsed() < limit, Relaxed);
        read.map_err(|error| file_error!("reading byte {at}: {error}"))
    }
}

/// Parts of a file in memory. At least [`PADDING`] more bytes follow each of them.
#[derive(Default)]
pub struct Bytes {
    data: Vec<u8>,
    parts: Vec<Part>,
}

/// Where the bytes of the file from `start` to `end` are.
struct Part {
    start: u64,
    end: u64,
    at: usize,
}

impl Bytes {
    /// These bytes of the file, all of which must be in memory.
    pub fn get(&self, range: Range<u64>) -> &[u8] {
        let padded = self.padded(range.start, range.end);
        &padded[..(range.end - range.start) as usize]
    }

    /// The bytes of the file from `start` to `end`, or as many of them as are in memory, followed by the padding.
    pub fn padded(&self, start: u64, end: u64) -> &[u8] {
        let part = &self.parts[self.parts.partition_point(|part| part.end <= start)];
        let at = part.at + (start - part.start) as usize;
        &self.data[at..at + (part.end.min(end) - start) as usize + PADDING]
    }

    /// Room for this many bytes is set aside.
    pub fn room(&self) -> usize {
        self.data.len()
    }
}

/// The compressed tiles of an image.
///
/// Nobody knows how many requests will follow, so their bytes are rented until they are bought: every request reads
/// what it needs, until these reads would have cost as much as reading all tiles. Then all tiles are read and kept.
/// However many requests come, this costs less than twice as much as the better one of always renting and buying at
/// once.
pub struct Store {
    disk: Disk,
    /// From the first tile to the last.
    tiles: Range<u64>,
    /// Whether to buy at all.
    keep: bool,
    /// The number of reads at the same time. Shared storage answers each small read slowly, but many at once.
    pub readers: usize,
    /// Ranges that are closer than this many bytes are read as one, unless the page cache has them.
    pub gap: u64,
    /// What the requests so far have cost.
    spent: AtomicU64,
    all: OnceLock<Bytes>,
    buying: Mutex<()>,
}

impl Store {
    pub fn new(disk: Disk, tiles: Range<u64>, keep: bool, readers: usize, gap: u64) -> Store {
        let (spent, all, buying) = Default::default();
        Store {
            disk,
            tiles,
            keep,
            readers,
            gap,
            spent,
            all,
            buying,
        }
    }

    /// Ranges should be read as one when they are closer than this, because a read costs as much as so many bytes. That
    /// depends on where the bytes are, and the last read shows it.
    pub fn gap_now(&self) -> u64 {
        let is_cached = self.disk.is_cached.load(Relaxed);
        self.gap.min(if is_cached { CACHED_GAP } else { u64::MAX })
    }

    /// All tiles, if they are in memory.
    pub fn all(&self) -> Option<&Bytes> {
        self.all.get()
    }

    /// Pay for reading these ranges, which are merged already. When it is time to buy, this returns all tiles instead.
    pub fn pay<'r>(&self, ranges: impl Iterator<Item = &'r Range<u64>>) -> Option<&Bytes> {
        if self.all().is_some() || !self.keep {
            return self.all();
        }
        let gap = self.gap_now();
        let cost = |range: &Range<u64>| (range.end - range.start).saturating_add(gap);
        let costs = ranges.map(cost).fold(0, u64::saturating_add);
        let before = self.spent.fetch_add(costs, Relaxed);
        if before.saturating_add(costs) < cost(&self.tiles) {
            return None;
        }
        // While one thread buys, the others go on renting.
        let _buying = self.buying.try_lock().ok()?;
        if self.all().is_none() {
            let mut all = Bytes::default();
            // This can fail because of tiles that nobody wants. Then it is tried again when it has paid off once more.
            self.spent.store(0, Relaxed);
            let tiles = std::slice::from_ref(&self.tiles);
            self.disk.read_many(tiles, self.readers, &mut all).ok()?;
            self.all.set(all).ok();
        }
        self.all()
    }

    /// Read ranges that are merged already.
    pub fn read(&self, ranges: &[Range<u64>], bytes: &mut Bytes) -> Result<()> {
        if ranges.len() > 1 && self.gap_now() < self.gap {
            // So far the page cache had everything. If it does not have the first range, there are too many of them.
            self.disk.read_many(&ranges[..1], 1, bytes)?;
            if self.gap_now() == self.gap {
                return self
                    .disk
                    .read_many(&merge(ranges.to_vec(), self.gap), self.readers, bytes);
            }
        }
        self.disk.read_many(ranges, self.readers, bytes)
    }

    /// The header of the image, or anything else that is not a tile.
    pub fn disk(&self) -> &Disk {
        &self.disk
    }
}

/// Put ranges into the order of the file, and make one of those that are closer than `gap` bytes.
pub fn merge(mut ranges: Vec<Range<u64>>, gap: u64) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|next, range| {
        let close = next.start <= range.end.saturating_add(gap);
        if close {
            range.end = range.end.max(next.end);
        }
        close
    });
    ranges
}

/// Do all jobs on up to `threads` threads. The calling one is among them, and with fewer than two it is the only one.
pub fn in_parallel<T: Send>(threads: usize, jobs: Vec<T>, work: impl Fn(T) -> Result<()> + Sync) -> Result<()> {
    let helpers = 1..threads.min(jobs.len());
    let jobs = Mutex::new(jobs.into_iter());
    let next = || jobs.lock().unwrap().next();
    let run = || {
        while let Some(job) = next() {
            work(job)?;
        }
        Ok(())
    };
    thread::scope(|scope| {
        // When the system refuses another thread, the ones that are there do all the work.
        let helpers: Vec<_> = helpers
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, run).ok())
            .collect();
        helpers
            .into_iter()
            .fold(run(), |result, helper| result.and(helper.join().unwrap()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read a byte again and again, and count how often that needs the file.
    fn reads_until_bought(keep: bool, gap: u64) -> usize {
        let path = std::env::temp_dir().join(format!("bolide-store-{}-{keep}-{gap}", std::process::id()));
        std::fs::write(&path, [7; 1000]).unwrap();
        let store = Store::new(Disk::open(&path).unwrap(), 100..900, keep, 1, gap);
        std::fs::remove_file(&path).unwrap();
        let range = 100..101;
        let count = (0..5000)
            .take_while(|_| store.pay(std::iter::once(&range)).is_none())
            .count();
        assert_eq!(store.all().is_some(), count < 5000);
        if let Some(all) = store.all() {
            assert_eq!(all.get(100..900), [7; 800]);
        }
        count
    }

    #[test]
    fn everything_is_bought_when_renting_would_have_cost_as_much() {
        assert_eq!(reads_until_bought(true, 0), 799);
        // Now a read costs as much as 99 more bytes, so all tiles cost 899 and a request costs 100.
        assert_eq!(reads_until_bought(true, 99), 8);
        assert_eq!(reads_until_bought(false, 0), 5000);
    }
}
