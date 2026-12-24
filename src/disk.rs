//! Bytes of a file. Either the part that matters is in memory, or every request reads the ranges that it needs.

use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::thread;

use crate::kernels::PADDING;
use crate::{Result, file_error};

/// Longer ranges are read in parts of this size, so that all readers have work.
const LONGEST_READ: usize = 1 << 20;

pub struct Disk {
    file: File,
    pub size: u64,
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
            })
        };
        open().map_err(|error| file_error!("{error}"))
    }

    /// Read a range. It is compared with the size of the file before any memory is set aside.
    pub fn read(&self, range: Range<u64>) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.check(&range)?];
        self.read_exact(range.start, &mut bytes)?;
        Ok(bytes)
    }

    /// Read ranges that do not overlap and are in the order of the file, with up to `readers` reads at the same time.
    pub fn read_many(&self, ranges: &[Range<u64>], readers: usize) -> Result<Bytes> {
        let mut parts = Vec::with_capacity(ranges.len());
        let mut size = 0;
        for range in ranges {
            parts.push(Part {
                start: range.start,
                end: range.end,
                at: size,
            });
            size += self.check(range)?;
        }
        let mut data = vec![0; size + PADDING];
        let (mut jobs, mut rest) = (Vec::new(), &mut data[..size]);
        for range in ranges {
            let (part, after) = rest.split_at_mut((range.end - range.start) as usize);
            jobs.extend((range.start..).step_by(LONGEST_READ).zip(part.chunks_mut(LONGEST_READ)));
            rest = after;
        }
        in_parallel(readers, jobs, |(at, bytes)| self.read_exact(at, bytes))?;
        Ok(Bytes { data, parts })
    }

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
        self.file
            .read_exact_at(bytes, at)
            .map_err(|error| file_error!("reading byte {at}: {error}"))
    }
}

/// Parts of a file in memory. [`PADDING`] more bytes follow each of them.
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
}

/// Where an image gets its bytes from.
pub enum Source {
    Memory(Bytes),
    /// Every request reads what it needs, with up to `readers` reads at the same time. Shared storage answers each
    /// small read slowly, but many at once.
    Disk {
        disk: Disk,
        readers: usize,
    },
}

impl Source {
    /// Give `work` the bytes of some ranges. `ranges` is only called when they have to be read, and returns them in
    /// the order of the file.
    pub fn with<T>(
        &self,
        ranges: impl FnOnce() -> Result<Vec<Range<u64>>>,
        work: impl FnOnce(&Bytes) -> Result<T>,
    ) -> Result<T> {
        match self {
            Source::Memory(bytes) => work(bytes),
            Source::Disk { disk, readers } => work(&disk.read_many(&ranges()?, *readers)?),
        }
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
