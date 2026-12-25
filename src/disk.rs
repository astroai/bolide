//! Bytes of a file. At first every request reads the ranges that it needs, and when that was done often enough, all
//! tiles are read once and stay in memory. Those that the page cache has are not copied, but mapped. How many reads
//! there are at the same time, and how large they are, depends on how fast the storage answers.

use std::fs::File;
use std::ops::{Deref, Range};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use memmap2::{Mmap, MmapOptions};

use crate::kernels::PADDING;
use crate::{Result, file_error};

/// Longer ranges are read in parts of this size, so that all readers have work.
const LONGEST_READ: usize = 1 << 20;
/// [`Disk::read`] takes at least this many bytes at once. Most headers are shorter, and so are most tables.
const SHORTEST_READ: u64 = 1 << 16;
/// It takes this many times less to use the page cache's own copy of some bytes than to make another one.
const MAPPING: u64 = 8;
/// No system has smaller pages.
const PAGE: u64 = 1 << 12;
/// One byte of so many tells whether the page cache has them, but there are never more samples than this.
const SAMPLED: u64 = 1 << 22;
const MOST_SAMPLES: u64 = 8;

/// Where bytes come from, and how they are read best from there.
struct Source {
    /// Reads that take longer than this many microseconds each, and so many nanoseconds for every byte, came from farther
    /// away.
    wait_us: u64,
    byte_ns: u64,
    /// Reads at the same time.
    readers: usize,
    /// One more read costs as much as so many bytes. Ranges that are closer than this are read as one.
    gap: u64,
}

/// The nearest one first.
const SOURCES: [Source; 3] = [
    // The page cache. No disk answers in 25 microseconds.
    Source {
        wait_us: 25,
        byte_ns: 1,
        readers: 1,
        gap: 1 << 12,
    },
    // A disk without moving parts.
    Source {
        wait_us: 1000,
        byte_ns: 10,
        readers: 8,
        gap: 1 << 15,
    },
    // Storage at the other end of a network, which answers slowly, but many reads at once.
    Source {
        wait_us: u64::MAX,
        byte_ns: 0,
        readers: 64,
        gap: 1 << 18,
    },
];

/// What some reads have taken together. One of them alone says little when there are many, because the system can
/// interrupt any of them for longer than a disk needs.
#[derive(Default)]
struct Effort {
    reads: u32,
    bytes: u64,
    time: Duration,
}

impl Effort {
    /// The place in [`SOURCES`] of the one that these reads came from, on average.
    fn source(&self) -> usize {
        let is_near = |source: &Source| {
            let transfer = Duration::from_nanos(source.byte_ns * self.bytes);
            let wait = Duration::from_micros(source.wait_us).saturating_mul(self.reads);
            self.time <= wait.saturating_add(transfer)
        };
        SOURCES.iter().position(is_near).unwrap_or(SOURCES.len() - 1)
    }
}

/// What the caller decides about reads. Everything else depends on the storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    /// The number of reads at the same time, for every thread of a request.
    pub readers: Option<usize>,
    /// Ranges of the file that are closer than this many bytes are read as one.
    pub gap: Option<u64>,
}

pub struct Disk {
    file: File,
    pub size: u64,
    reading: Reading,
    /// What [`Disk::read`] read last, as long as somebody may still need it.
    window: Mutex<Option<Piece>>,
    /// Where the last reads came from.
    source: AtomicUsize,
    /// Whether any read was a round trip through a network.
    was_far: AtomicBool,
}

/// Bytes of a file from `start` on. Pieces of the same read share their memory.
#[derive(Clone)]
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
    pub fn open(path: &Path, reading: Reading) -> Result<Disk> {
        let open = || {
            let start = Instant::now();
            // Opening a pipe would wait for its other end.
            if !std::fs::metadata(path)?.is_file() {
                return Err(std::io::Error::other("not a file"));
            }
            let file = File::open(path)?;
            let (reads, bytes, time) = (1, 0, start.elapsed());
            let disk = Disk {
                size: file.metadata()?.len(),
                file,
                reading,
                window: Mutex::default(),
                source: AtomicUsize::default(),
                was_far: AtomicBool::default(),
            };
            disk.remember(&Effort { reads, bytes, time });
            Ok(disk)
        };
        open().map_err(|error| file_error!("{error}"))
    }

    /// Ranges should be read as one when they are closer than this, because one more read costs as much as so many
    /// bytes.
    pub fn gap(&self) -> u64 {
        self.gap_of(self.source.load(Relaxed))
    }

    fn gap_of(&self, source: usize) -> u64 {
        self.reading.gap.unwrap_or(SOURCES[source].gap)
    }

    fn remember(&self, effort: &Effort) {
        self.source.store(effort.source(), Relaxed);
        self.was_far.fetch_or(self.is_far(), Relaxed);
    }

    /// Whether the page cache seems to have this range. A few bytes of it tell, if it had all of the last ones.
    pub fn is_near(&self, range: &Range<u64>) -> Result<bool> {
        let length = range.end - range.start;
        let samples = length.div_ceil(SAMPLED).min(MOST_SAMPLES);
        for i in 0..samples {
            if self.source.load(Relaxed) == 0 {
                self.read_one(range.start + length / samples * i, &mut [0])?;
            }
        }
        Ok(self.source.load(Relaxed) == 0)
    }

    /// Whether a read is a round trip through a network.
    pub fn is_far(&self) -> bool {
        self.source.load(Relaxed) == SOURCES.len() - 1
    }

    /// Read a range of a header, a table or an index. What follows it is read as well, so that the next call may not
    /// have to: on shared storage, every read is a round trip. To read several ranges in one go, read all of them first.
    pub fn read(&self, range: Range<u64>) -> Result<Piece> {
        self.check(&range)?;
        let mut window = self.window.lock().unwrap();
        if let Some(piece) = window.as_ref().and_then(|window| window.part(&range)) {
            return Ok(piece);
        }
        let least = SHORTEST_READ.max(SOURCES[self.source.load(Relaxed)].gap);
        let end = range.end.max(range.start.saturating_add(least).min(self.size));
        let mut data = vec![0; (end - range.start) as usize];
        self.read_one(range.start, &mut data)?;
        let all = window.insert(Piece {
            part: 0..data.len(),
            data: Arc::new(data),
            start: range.start,
        });
        Ok(all.part(&range).expect("it was just read"))
    }

    /// Do something else. On shared storage, [`Disk::read`] takes the first `n` bytes of the file at the same time.
    pub fn while_reading<T>(&self, n: u64, work: impl FnOnce() -> T) -> T {
        thread::scope(|scope| {
            if self.is_far() {
                // Whatever goes wrong here goes wrong again when somebody needs these bytes.
                let read = || self.read(0..n.min(self.size));
                thread::Builder::new().spawn_scoped(scope, read).ok();
            }
            work()
        })
    }

    /// Read these ranges, and what is between those that are close. They replace what is in `bytes`.
    pub fn read_many(&self, mut ranges: Vec<Range<u64>>, bytes: &mut Bytes) -> Result<()> {
        let window = self.window.lock().unwrap().clone();
        let mut source = self.source.load(Relaxed);
        loop {
            ranges = merge(ranges, self.gap_of(source));
            let jobs = self.jobs(&ranges, window.as_ref(), bytes)?;
            if jobs.is_empty() {
                return Ok(());
            }
            let readers = self.reading.readers.unwrap_or(SOURCES[source].readers);
            let (wanted, effort) = (jobs.len(), Mutex::<Effort>::default());
            in_parallel(readers, jobs, |(at, bytes)| {
                let is_farther = effort.lock().unwrap().source() > source;
                if is_farther {
                    return Ok(());
                }
                self.read_exact(at, bytes, &effort)
            })?;
            let effort = effort.into_inner().unwrap();
            self.remember(&effort);
            if effort.reads as usize == wanted {
                return Ok(());
            }
            // The bytes come from farther away than those before. That takes a new plan, with fewer or more reads.
            // What was read already is in the page cache now.
            source = effort.source();
        }
    }

    /// Whether the page cache's own copy of this range can be used. That needs some bytes behind the range, and storage
    /// that would not take long to read a page again which the cache had to drop.
    fn can_map(&self, range: &Range<u64>) -> bool {
        // The last page of a file is filled up with zeros.
        let end = self.size.next_multiple_of(PAGE);
        range.end + PADDING as u64 <= end && !self.was_far.load(Relaxed)
    }

    #[allow(unsafe_code)]
    fn map(&self, range: &Range<u64>) -> std::io::Result<Bytes> {
        let size = (range.end - range.start) as usize + PADDING;
        // SAFETY: nobody may change the file as long as the image is open, and `Store::all` notices when it got shorter.
        let map = unsafe { MmapOptions::new().offset(range.start).len(size).map(&self.file) }?;
        let range = range.clone();
        Ok(Bytes {
            data: Vec::new(),
            map: Some(map),
            parts: vec![Part { range, at: 0 }],
        })
    }

    /// Make room for these ranges, and list the reads that fill it, unless the window has the bytes.
    fn jobs<'b>(
        &self,
        ranges: &[Range<u64>],
        window: Option<&Piece>,
        bytes: &'b mut Bytes,
    ) -> Result<Vec<(u64, &'b mut [u8])>> {
        bytes.parts.clear();
        let mut size = 0;
        for range in ranges {
            let at = size;
            size += self.check(range)?;
            bytes.parts.push(Part {
                range: range.clone(),
                at,
            });
        }
        if bytes.data.len() < size + PADDING {
            bytes.data = vec![0; size + PADDING];
        }
        let (mut jobs, mut rest) = (Vec::with_capacity(ranges.len()), &mut bytes.data[..size]);
        for range in ranges {
            let (part, after) = rest.split_at_mut((range.end - range.start) as usize);
            rest = after;
            match window.and_then(|window| window.part(range)) {
                Some(piece) => part.copy_from_slice(&piece),
                None => jobs.extend((range.start..).step_by(LONGEST_READ).zip(part.chunks_mut(LONGEST_READ))),
            }
        }
        Ok(jobs)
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

    /// Fill `bytes`, and remember where they came from.
    fn read_one(&self, at: u64, bytes: &mut [u8]) -> Result<()> {
        let effort = Mutex::default();
        self.read_exact(at, bytes, &effort)?;
        self.remember(&effort.into_inner().unwrap());
        Ok(())
    }

    /// Fill `bytes`, and count what it took.
    fn read_exact(&self, at: u64, bytes: &mut [u8], effort: &Mutex<Effort>) -> Result<()> {
        let start = Instant::now();
        let read = self.file.read_exact_at(bytes, at);
        let time = start.elapsed();
        read.map_err(|error| file_error!("reading byte {at}: {error}"))?;
        let mut effort = effort.lock().unwrap();
        effort.reads += 1;
        effort.bytes += bytes.len() as u64;
        effort.time += time;
        Ok(())
    }
}

/// Parts of a file in memory. At least [`PADDING`] more bytes follow each of them.
#[derive(Default)]
pub struct Bytes {
    data: Vec<u8>,
    /// Takes the place of `data` when the page cache has the bytes.
    map: Option<Mmap>,
    parts: Vec<Part>,
}

/// A range of the file, and where its bytes are.
struct Part {
    range: Range<u64>,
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
        let Part { range, at } = &self.parts[self.parts.partition_point(|part| part.range.end <= start)];
        let at = at + (start - range.start) as usize;
        let data = self.map.as_deref().unwrap_or(&self.data);
        &data[at..at + (range.end.min(end) - start) as usize + PADDING]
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
/// once. Tiles that the page cache has are mapped instead, which costs less and takes no memory.
pub struct Store {
    disk: Disk,
    /// From the first tile to the last.
    tiles: Range<u64>,
    /// Whether to buy at all.
    keep: bool,
    /// What the requests so far have cost.
    spent: AtomicU64,
    all: OnceLock<Bytes>,
    buying: Mutex<()>,
}

impl Store {
    pub fn new(disk: Disk, tiles: Range<u64>, keep: bool) -> Store {
        let (spent, all, buying) = Default::default();
        Store {
            disk,
            tiles,
            keep,
            spent,
            all,
            buying,
        }
    }

    /// All tiles, if they are in memory. `span` is about what the caller needs. When the tiles are mapped, and the page
    /// cache does not have it any more, reading it is faster than waiting for one page after the other.
    pub fn all(&self, span: &Range<u64>) -> Result<Option<&Bytes>> {
        let all = self.all.get();
        if all.is_none_or(|all| all.map.is_none()) {
            return Ok(all);
        }
        let size = self.disk.file.metadata().map(|now| now.len());
        if size.ok() != Some(self.disk.size) {
            return Err(file_error!("its size has changed since it was opened"));
        }
        Ok(if self.disk.is_near(span)? { all } else { None })
    }

    /// Pay for reading these ranges, which are merged already. When it is time to buy, this returns all tiles instead.
    pub fn pay<'r>(&self, span: &Range<u64>, ranges: impl Iterator<Item = &'r Range<u64>>) -> Result<Option<&Bytes>> {
        if self.all.get().is_some() || !self.keep {
            return self.all(span);
        }
        let gap = self.disk.gap();
        let cost = |range: &Range<u64>| (range.end - range.start).saturating_add(gap);
        let costs = ranges.map(cost).fold(0, u64::saturating_add);
        let spent = self.spent.fetch_add(costs, Relaxed).saturating_add(costs);
        let price = cost(&self.tiles);
        let is_mapped = spent >= price / MAPPING && self.disk.can_map(&self.tiles) && self.disk.is_near(span)?;
        if spent < price && !is_mapped {
            return Ok(None);
        }
        // While one thread buys, the others go on renting.
        let Ok(_buying) = self.buying.try_lock() else {
            return Ok(None);
        };
        if self.all.get().is_none() {
            self.spent.store(0, Relaxed);
            let Some(all) = self.buy(is_mapped) else {
                return Ok(None);
            };
            self.all.set(all).ok();
        }
        Ok(self.all.get())
    }

    /// This can fail because of tiles that nobody wants. Then it is tried again when it has paid off once more.
    fn buy(&self, is_mapped: bool) -> Option<Bytes> {
        if is_mapped && let Ok(map) = self.disk.map(&self.tiles) {
            return Some(map);
        }
        let mut all = Bytes::default();
        self.disk.read_many(vec![self.tiles.clone()], &mut all).ok()?;
        Some(all)
    }

    /// Read ranges, which replace what is in `bytes`.
    pub fn read(&self, ranges: Vec<Range<u64>>, bytes: &mut Bytes) -> Result<()> {
        self.disk.read_many(ranges, bytes)?;
        // Header and table are hardly ever needed again.
        self.disk.window.lock().unwrap().take();
        Ok(())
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
        let reading = Reading {
            readers: None,
            gap: Some(gap),
        };
        let store = Store::new(Disk::open(&path, reading).unwrap(), 100..900, keep);
        // As if it came through a network.
        store.disk.was_far.store(true, Relaxed);
        std::fs::remove_file(&path).unwrap();
        let range = 100..101;
        let count = (0..5000)
            .take_while(|_| store.pay(&range, std::iter::once(&range)).unwrap().is_none())
            .count();
        let all = store.all(&range).unwrap();
        assert_eq!(all.is_some(), count < 5000);
        if let Some(all) = all {
            assert_eq!(all.get(100..900), [7; 800]);
        }
        count
    }

    #[test]
    fn one_slow_read_among_many_says_nothing() {
        let source = |reads: u32, each_us: u64, slowest_ms: u64| {
            let time = Duration::from_micros(each_us) * reads + Duration::from_millis(slowest_ms);
            let bytes = u64::from(reads) * 200;
            Effort { reads, bytes, time }.source()
        };
        assert_eq!([source(1, 5, 0), source(1, 80, 0), source(1, 0, 30)], [0, 1, 2]);
        assert_eq!([source(1000, 1, 4), source(1000, 80, 0), source(10, 1, 30)], [0, 1, 2]);
    }

    #[test]
    fn everything_is_bought_when_renting_would_have_cost_as_much() {
        assert_eq!(reads_until_bought(true, 0), 799);
        // Now a read costs as much as 99 more bytes, so all tiles cost 899 and a request costs 100.
        assert_eq!(reads_until_bought(true, 99), 8);
        assert_eq!(reads_until_bought(false, 0), 5000);
    }
}
