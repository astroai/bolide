//! Bytes of a file. At first every request reads the ranges that it needs, and when that was done often enough, all
//! tiles are read once and stay in memory. Those that the page cache has are not copied, but mapped, and a file that
//! the caller has in memory is used where it is. How many reads there are at the same time, and how large they are,
//! depends on how fast the storage answers.
//!
//! [`ahead`] is for requests with many parts: it reads the next ones while others are decoded.

mod ahead;

use std::fs::File;
use std::hint::black_box;
use std::ops::{Deref, Range};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use bolide_base::file::will_need;
use bolide_base::pool;
use bolide_map::Map;

use crate::kernels::PADDING;
use crate::{Result, file_error};

/// Longer ranges are read in parts of this size, so that all readers have work.
const LONGEST_READ: usize = 1 << 20;
/// These parts are smaller when something else happens to the bytes, which should still be in the processor's cache.
const LONGEST_TURN: usize = 1 << 19;
/// [`Disk::read`] takes at least this many bytes at once. Most headers are shorter, and so are most tables.
const SHORTEST_READ: u64 = 1 << 16;
/// It takes this many times less to use the page cache's own copy of some bytes than to make another one.
const MAPPING: u64 = 8;
/// A read through a network counts as much as so many from memory, and all of them count no more than this together.
const FAR: u32 = 2;
const MOST_FAR: u32 = 4 * FAR;
/// The system knows about so many of the bytes that come next, if they come from a disk.
const KNOWN: u64 = 4 << 20;
/// When fewer than one of so many reads had to wait, the page cache has nearly everything.
const FEW_WAIT: u32 = 8;
/// No system has smaller pages.
const PAGE: u64 = 1 << 12;
/// One byte of so many tells whether the page cache has them, but there are never more samples than this.
const SAMPLED: u64 = 1 << 22;
const MOST_SAMPLES: u64 = 8;

/// Where bytes come from, and how they are read best from there.
struct Source {
    /// Reads that take longer than this many microseconds each, and so many nanoseconds for every byte, came from farther
    /// away. For the page cache, that only counts where the system does not say whether a thread had to wait.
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
#[derive(Clone, Copy, Default)]
struct Effort {
    reads: u32,
    bytes: u64,
    time: Duration,
    /// So many of them had to wait for something, if the system tells.
    waited: Option<u32>,
}

impl Effort {
    /// Measure one read of `bytes` bytes, or anything else that takes some from the file.
    fn of<T>(bytes: usize, read: impl FnOnce() -> T) -> (T, Effort) {
        let (start, before) = (Instant::now(), pool::waits());
        let result = read();
        let time = start.elapsed();
        let waited = before
            .zip(pool::waits())
            .map(|(before, after)| u32::from(after > before));
        let (reads, bytes) = (1, bytes as u64);
        let effort = Effort {
            reads,
            bytes,
            time,
            waited,
        };
        (result, effort)
    }

    fn add(&mut self, other: Effort) {
        self.waited = if self.reads == 0 {
            other.waited
        } else {
            self.waited.zip(other.waited).map(|(some, more)| some + more)
        };
        self.reads += other.reads;
        self.bytes += other.bytes;
        self.time += other.time;
    }

    /// The place in [`SOURCES`] of the one that these reads came from, on average.
    fn source(&self) -> usize {
        let is_near = |source: &Source| {
            let transfer = Duration::from_nanos(source.byte_ns * self.bytes);
            let wait = Duration::from_micros(source.wait_us).saturating_mul(self.reads);
            self.time <= wait.saturating_add(transfer)
        };
        let nearest = match self.waited {
            // On a busy machine, a copy can take longer than a disk.
            Some(waited) if waited <= self.reads / FEW_WAIT => return 0,
            Some(_) => 1,
            None => 0,
        };
        let place = SOURCES[nearest..].iter().position(is_near);
        place.map_or(SOURCES.len() - 1, |place| nearest + place)
    }
}

/// What the caller decides about reads. Everything else depends on the storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    /// The number of reads at the same time.
    pub readers: Option<usize>,
    /// Ranges of the file that are closer than this many bytes are read as one.
    pub gap: Option<u64>,
    /// Whether the caller makes sure before each request that the file has not changed.
    pub is_checked: bool,
}

/// Which copy of the compressed image stays, once that has paid off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// None. Every request reads from the file.
    Nothing,
    /// The one that the page cache has, if the image is not compressed. Otherwise decoding takes so much longer than a
    /// copy that every request reads from the file.
    Mapped,
    /// The one that the page cache has, or else one in memory.
    Copied,
}

/// The bytes of a whole file, which somebody has in memory.
pub type Shared = Arc<dyn AsRef<[u8]> + Send + Sync>;

enum Origin {
    File(Arc<File>),
    Memory(Shared),
}

pub struct Disk {
    origin: Origin,
    pub size: u64,
    reading: Reading,
    /// What [`Disk::read`] read last, as long as somebody may still need it.
    window: Mutex<Option<Piece>>,
    /// Where the last reads came from.
    source: AtomicUsize,
    /// How sure it is that reads are round trips through a network.
    far: AtomicU32,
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
            // Opening a pipe would wait for its other end.
            if !std::fs::metadata(path)?.is_file() {
                return Err(std::io::Error::other("not a file"));
            }
            File::open(path)
        };
        let (file, effort) = Effort::of(0, open);
        let file = file.map_err(|error| file_error!("{error}"))?;
        let disk = Disk::from_file(Arc::new(file), reading)?;
        disk.remember(&effort);
        Ok(disk)
    }

    /// Read from a file that is open already, and that others may read as well.
    pub fn from_file(file: Arc<File>, reading: Reading) -> Result<Disk> {
        let about = file.metadata().map_err(|error| file_error!("{error}"))?;
        if !about.is_file() {
            return Err(file_error!("not a file"));
        }
        Ok(Disk::new(Origin::File(file), about.len(), reading))
    }

    /// Use the bytes of a file that is in memory.
    pub fn from_memory(bytes: Shared) -> Disk {
        let size = (*bytes).as_ref().len() as u64;
        Disk::new(Origin::Memory(bytes), size, Reading::default())
    }

    fn new(origin: Origin, size: u64, reading: Reading) -> Disk {
        let (window, source, far) = Default::default();
        Disk {
            origin,
            size,
            reading,
            window,
            source,
            far,
        }
    }

    /// The file, unless its bytes are in the memory of the caller.
    pub fn file(&self) -> Option<&File> {
        match &self.origin {
            Origin::File(file) => Some(file),
            Origin::Memory(_) => None,
        }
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
        // The system can hold up a single read for as long as a network does.
        // If two threads count at once, one of them does not matter.
        let far = self.far.load(Relaxed);
        let far = if self.is_far() {
            MOST_FAR.min(far + FAR)
        } else {
            far.saturating_sub(1)
        };
        self.far.store(far, Relaxed);
    }

    /// Whether the page cache seems to have this range. A few bytes of it tell, if it had all of the last ones.
    pub fn is_near(&self, range: &Range<u64>) -> Result<bool> {
        self.is_near_in(range, |at| self.read_one(at, &mut [0]))
    }

    /// The same, when `look` takes a byte of the file from somewhere and remembers how long that took.
    fn is_near_in(&self, range: &Range<u64>, look: impl Fn(u64) -> Result<()>) -> Result<bool> {
        let length = range.end - range.start;
        let samples = length.div_ceil(SAMPLED).min(MOST_SAMPLES);
        for i in 0..samples {
            if self.seems_near() {
                // The system has often read the beginning already, because it follows what was read last.
                look(range.start + (2 * i + 1) * length / (2 * samples))?;
            }
        }
        Ok(self.seems_near())
    }

    /// The same, as far as the last reads tell.
    pub fn seems_near(&self) -> bool {
        self.source.load(Relaxed) == 0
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
        // A small file can claim to be larger than the memory, when most of it is a hole.
        let (mut data, size) = (Vec::new(), (end - range.start) as usize);
        let no_memory = |_| file_error!("there is no memory for {size} bytes of the file");
        data.try_reserve_exact(size).map_err(no_memory)?;
        data.resize(size, 0);
        let effort = Mutex::default();
        self.read_exact(range.start, &mut data, &effort)?;
        let effort = effort.into_inner().unwrap();
        // The system reads ahead. So when it has what follows the last read, that says nothing about the rest.
        let follows = |last: &Piece| (last.start..=last.start + last.data.len() as u64).contains(&range.start);
        if effort.source() > 0 || !window.as_ref().is_some_and(follows) {
            self.remember(&effort);
        }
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
        loop {
            let source = self.source.load(Relaxed);
            ranges = merge(ranges, self.gap_of(source));
            let jobs = self.jobs(&ranges, window.as_ref(), bytes)?;
            if self.do_reads(source, 1, jobs, |_| ())? {
                return Ok(());
            }
        }
    }

    /// Read these ranges straight to where their bytes belong, and hand them to `turn` in parts. There are at least so
    /// many `threads`, as long as they have something to do.
    pub fn read_into(
        &self,
        mut wanted: Vec<(Range<u64>, &mut [u8])>,
        threads: usize,
        turn: impl Fn(&mut [u8]) + Sync,
    ) -> Result<()> {
        let window = self.window.lock().unwrap().take();
        loop {
            let (source, mut jobs) = (self.source.load(Relaxed), Vec::new());
            for (range, out) in &mut wanted {
                self.check(range)?;
                if let Some(piece) = window.as_ref().and_then(|window| window.part(range)) {
                    out.copy_from_slice(&piece);
                    turn(out);
                } else {
                    jobs.extend((range.start..).step_by(LONGEST_TURN).zip(out.chunks_mut(LONGEST_TURN)));
                }
            }
            if self.do_reads(source, threads, jobs, &turn)? {
                return Ok(());
            }
        }
    }

    /// Do these reads, and something with the bytes of each. When they come from farther away than `source`, some reads
    /// are left out, and the result is false. The next attempt has a new plan, with fewer or more reads. What was read
    /// already is in the page cache then.
    fn do_reads(
        &self,
        source: usize,
        threads: usize,
        jobs: Vec<(u64, &mut [u8])>,
        finish: impl Fn(&mut [u8]) + Sync,
    ) -> Result<bool> {
        let (wanted, effort) = (jobs.len(), Mutex::<Effort>::default());
        if wanted == 0 {
            return Ok(true);
        }
        // While this thread waits for the first bytes, and copies them, a disk reads those that come next.
        let place = |(at, bytes): &(u64, &mut [u8])| *at..*at + bytes.len() as u64;
        let (is_disk, places) = (source == 1, jobs.iter().map(place).collect::<Vec<_>>());
        let hinted = AtomicUsize::new(0);
        let hint = |job: usize| {
            let end = wanted.min(job + 1 + (KNOWN as usize / LONGEST_TURN));
            let first = hinted.fetch_max(end, Relaxed);
            places[first.min(end)..end].iter().for_each(|range| self.hint(range));
        };
        let read = |(job, (at, bytes)): (usize, (u64, &mut [u8]))| {
            let is_farther = effort.lock().unwrap().source() > source;
            if is_farther {
                return Ok(());
            }
            if is_disk {
                hint(job);
            }
            self.read_exact(at, bytes, &effort)?;
            finish(bytes);
            Ok(())
        };
        let jobs = jobs.into_iter().enumerate().collect();
        let readers = self.reading.readers.unwrap_or_else(|| match source {
            // The hints do more than other threads, which would only take the processor from this one.
            1 => pool::cores().min(threads + 1),
            source => SOURCES[source].readers,
        });
        if readers > threads {
            with_more_threads(readers, jobs, read)?;
        } else {
            in_parallel(threads, jobs, read)?;
        }
        let effort = effort.into_inner().unwrap();
        self.remember(&effort);
        Ok(effort.reads as usize == wanted)
    }

    /// Whether the copy of this range can be used that the page cache or the caller has. That needs some bytes behind
    /// the range, and storage that would not take long to read a page again which the cache had to drop.
    fn can_map(&self, range: &Range<u64>) -> bool {
        let end = match self.origin {
            // The last page of a file is filled up with zeros.
            Origin::File(_) => self.size.next_multiple_of(PAGE),
            Origin::Memory(_) => self.size,
        };
        range.end + PADDING as u64 <= end && self.far.load(Relaxed) <= FAR
    }

    #[allow(unsafe_code)]
    fn map(&self, range: &Range<u64>) -> std::io::Result<Bytes> {
        let (memory, at) = match &self.origin {
            Origin::File(file) => {
                let size = (range.end - range.start) as usize + PADDING;
                // SAFETY: the numbers of an image become other numbers, and decoders check every place that they find in
                // their streams.
                let map = unsafe { Map::new(file.clone(), range.start..range.start + size as u64) }?;
                (Memory::Map(map), 0)
            }
            Origin::Memory(bytes) => (Memory::Shared(bytes.clone()), range.start as usize),
        };
        let range = range.clone();
        Ok(Bytes {
            memory,
            parts: vec![Part { range, at }],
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
        if bytes.room() < size + PADDING {
            bytes.memory = Memory::Own(vec![0; size + PADDING]);
        }
        let Memory::Own(data) = &mut bytes.memory else {
            unreachable!("nobody writes into bytes of others");
        };
        let (mut jobs, mut rest) = (Vec::with_capacity(ranges.len()), &mut data[..size]);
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

    /// Tell the system that this range is needed soon.
    fn hint(&self, range: &Range<u64>) {
        if let Origin::File(file) = &self.origin {
            will_need(file, range.clone());
        }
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
        let (read, this) = Effort::of(bytes.len(), || match &self.origin {
            Origin::File(file) => file.read_exact_at(bytes, at),
            Origin::Memory(all) => {
                bytes.copy_from_slice(&(**all).as_ref()[at as usize..][..bytes.len()]);
                Ok(())
            }
        });
        read.map_err(|error| file_error!("reading byte {at}: {error}"))?;
        effort.lock().unwrap().add(this);
        Ok(())
    }
}

/// Parts of a file in memory. At least [`PADDING`] more bytes follow each of them.
#[derive(Default)]
pub struct Bytes {
    memory: Memory,
    parts: Vec<Part>,
}

enum Memory {
    Own(Vec<u8>),
    /// Every part has its own. In place of a position in all of the bytes, it has the number of these.
    Each(Vec<Vec<u8>>),
    /// The page cache has the bytes.
    Map(Map),
    /// The caller has them.
    Shared(Shared),
}

impl Default for Memory {
    fn default() -> Memory {
        Memory::Own(Vec::new())
    }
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
        let (range, data) = self.part(start);
        let at = (start - range.start) as usize;
        &data[at..at + (range.end.min(end) - start) as usize + PADDING]
    }

    /// The part that has byte `at` of the file, as a range of it and as bytes, which are followed by the padding.
    pub fn part(&self, at: u64) -> (Range<u64>, &[u8]) {
        let part = &self.parts[self.parts.partition_point(|part| part.range.end <= at)];
        let data = match &self.memory {
            Memory::Own(data) => &data[part.at..],
            Memory::Each(data) => &data[part.at],
            Memory::Map(map) => &map.bytes()[part.at..],
            Memory::Shared(data) => &(**data).as_ref()[part.at..],
        };
        let size = (part.range.end - part.range.start) as usize + PADDING;
        (part.range.clone(), &data[..size])
    }

    /// An error if somebody saw zeros instead of bytes that the file does not have any more, or that nobody could read.
    pub fn check(&self) -> Result<()> {
        match &self.memory {
            Memory::Map(map) if !map.is_whole() => Err(file_error!("a part of the file is gone since it was opened")),
            _ => Ok(()),
        }
    }

    /// Room for this many bytes is set aside.
    pub fn room(&self) -> usize {
        match &self.memory {
            Memory::Own(data) => data.len(),
            _ => 0,
        }
    }
}

/// What the first request for an image does. Often it is also the last one, and then a copy would only take memory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum First {
    /// It does what every later one would do.
    Buys,
    /// It makes no copy when it needs everything, because it reads everything only once anyway.
    RentsAll,
    /// It puts the bytes where they belong. Mapping the file would take longer, but the next request gains from that.
    Rents,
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
    keep: Keep,
    /// What the requests so far have cost.
    spent: AtomicU64,
    all: OnceLock<Bytes>,
    buying: Mutex<()>,
}

impl Store {
    pub fn new(disk: Disk, tiles: Range<u64>, keep: Keep) -> Store {
        let (spent, mut all, buying) = Default::default();
        if matches!(disk.origin, Origin::Memory(_)) && disk.can_map(&tiles) {
            all = disk.map(&tiles).map_or_else(|_| OnceLock::new(), OnceLock::from);
        }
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
        let (Origin::File(file), Some(Memory::Map(map))) = (&self.disk.origin, all.map(|all| &all.memory)) else {
            return Ok(all);
        };
        map.prepare();
        let has_changed = || file.metadata().map(|now| now.len()).ok() != Some(self.disk.size);
        if !self.disk.reading.is_checked && has_changed() {
            return Err(file_error!("its size has changed since it was opened"));
        }
        let look = |at: u64| {
            // A small cutout takes about as long as a question to the system whether this had to wait.
            let start = Instant::now();
            black_box(map.bytes()[(at - self.tiles.start) as usize]);
            self.disk.remember(&Effort {
                reads: 1,
                bytes: 1,
                time: start.elapsed(),
                waited: None,
            });
            Ok(())
        };
        Ok(if self.disk.is_near_in(span, look)? { all } else { None })
    }

    /// Pay for reading these ranges, which are merged already. When it is time to buy, this returns all tiles instead.
    pub fn pay(&self, span: &Range<u64>, ranges: &[Range<u64>], first: First) -> Result<Option<&Bytes>> {
        if self.all.get().is_some() || self.keep == Keep::Nothing {
            return self.all(span);
        }
        let length = |range: &Range<u64>| range.end - range.start;
        let bytes = ranges.iter().map(length).fold(0, u64::saturating_add);
        let gap = self.disk.gap();
        let costs = gap.saturating_mul(ranges.len() as u64).saturating_add(bytes);
        let before = self.spent.fetch_add(costs, Relaxed);
        let first = if before == 0 { first } else { First::Buys };
        let (spent, price) = (before.saturating_add(costs), length(&self.tiles).saturating_add(gap));
        // Only the pages that a request touches have a price, and one more read stands for the mapping itself.
        let of_pages = (length(span) / MAPPING).saturating_add(gap).min(price / MAPPING);
        let can_be_mapped = first != First::Rents && spent >= of_pages && self.disk.can_map(&self.tiles);
        let is_mapped = can_be_mapped && self.disk.is_near(span)?;
        let rents = first == First::Rents || first == First::RentsAll && bytes >= length(&self.tiles);
        if (spent < price || rents || self.keep == Keep::Mapped) && !is_mapped {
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
        if self.keep == Keep::Mapped {
            return None;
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

    /// Bytes that the copy of the tiles takes, if there is one in memory.
    pub fn copied(&self) -> usize {
        self.all.get().map_or(0, Bytes::room)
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
    if threads.min(jobs.len()) < 2 {
        return jobs.into_iter().try_for_each(work);
    }
    pool::run_each(jobs, threads, work)
}

/// The same for jobs that wait most of the time, on more threads than there are processors.
pub fn with_more_threads<T: Send>(threads: usize, jobs: Vec<T>, work: impl Fn(T) -> Result<()> + Sync) -> Result<()> {
    let helpers = 1..threads.min(jobs.len());
    if helpers.is_empty() {
        return jobs.into_iter().try_for_each(work);
    }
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
    fn reads_until_bought(keep: Keep, gap: u64) -> usize {
        let path = std::env::temp_dir().join(format!("bolide-store-{}-{keep:?}-{gap}", std::process::id()));
        std::fs::write(&path, [7; 1000]).unwrap();
        let reading = Reading {
            gap: Some(gap),
            ..Reading::default()
        };
        let store = Store::new(Disk::open(&path, reading).unwrap(), 100..900, keep);
        // As if it came through a network.
        store.disk.far.store(MOST_FAR, Relaxed);
        std::fs::remove_file(&path).unwrap();
        let range = 100..101;
        let count = (0..5000)
            .take_while(|_| {
                store
                    .pay(&range, std::slice::from_ref(&range), First::Buys)
                    .unwrap()
                    .is_none()
            })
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
            let waited = None;
            Effort {
                reads,
                bytes,
                time,
                waited,
            }
            .source()
        };
        assert_eq!([source(1, 5, 0), source(1, 80, 0), source(1, 0, 30)], [0, 1, 2]);
        assert_eq!([source(1000, 1, 4), source(1000, 80, 0), source(10, 1, 30)], [0, 1, 2]);
    }

    #[test]
    fn reads_that_did_not_wait_came_from_the_page_cache() {
        let source = |reads: u32, waited: u32, each_us: u64| {
            let effort = Effort {
                reads,
                bytes: u64::from(reads) << 20,
                time: Duration::from_micros(each_us) * reads,
                waited: Some(waited),
            };
            effort.source()
        };
        // However long they took, because other programs can take their turn as well.
        assert_eq!(
            [source(1, 0, 90), source(1, 0, 90_000), source(80, 10, 9000)],
            [0, 0, 0]
        );
        // Even if they were quick.
        assert_eq!([source(1, 1, 90), source(80, 11, 90), source(1, 1, 90_000)], [1, 1, 2]);
    }

    #[test]
    fn everything_is_bought_when_renting_would_have_cost_as_much() {
        assert_eq!(reads_until_bought(Keep::Copied, 0), 799);
        // Now a read costs as much as 99 more bytes, so all tiles cost 899 and a request costs 100.
        assert_eq!(reads_until_bought(Keep::Copied, 99), 8);
        // Nothing here can be mapped.
        assert_eq!(reads_until_bought(Keep::Mapped, 0), 5000);
        assert_eq!(reads_until_bought(Keep::Nothing, 0), 5000);
    }
}
