//! Long reads and writes that go past the page cache.
//!
//! What a file has that is not in memory normally comes in two steps: the system reads it into its page cache, and
//! copies it from there. The first step alone takes a processor longer than a good disk needs for the same bytes, on some
//! machines several times as long. Here a disk writes straight to where the bytes are wanted. Many such reads are on their
//! way at the same time, and the threads of the caller work with those that have arrived.
//!
//! But then nothing stays in memory, and whoever reads the same again, also with another process, needs the disk again. So
//! this way is for two cases:
//! - What would not stay there: something very large, and what a process reads once it has gone through more than the
//!   memory can hold, such as a training with a large set of files.
//! - Disks that keep up with the threads. The best ones give a byte in less time than a processor needs to bring it to the
//!   page cache and to copy it. And if threads unpack what comes, they can have so much to do that they do not wait for
//!   any disk.
//!
//! A process does not know a disk before it has seen it, and others may use it at the same time. So the first bytes of its
//! first request come through the page cache, which shows for how long they keep a processor busy. The next ones come past
//! it, unless the thread had to wait for the disk already, and the request measures what they cost. If that is more, it
//! leaves the rest to the page cache, and so do the next requests for a while.
//!
//! Most files are read once. Of those that come again and again, a copy from the page cache takes less time than any disk.
//! So a request that has come often goes there: once the disk has cost as much more as it takes to bring the bytes there.
//!
//! [`write_new`] does the same for new parts of files.

use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bolide_map::Map;

use crate::memory::ALIGNED;
use crate::{Error, Result, file};

#[path = "direct/pace.rs"]
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "all reads go through the page cache there")
)]
mod pace;
#[path = "direct/pieces.rs"]
mod pieces;
#[cfg(target_os = "linux")]
#[path = "direct/linux.rs"]
mod system;
#[cfg(not(target_os = "linux"))]
#[path = "direct/other.rs"]
mod system;
#[cfg(test)]
mod tests;

use pace::{Counts, Disk, is_huge, will_stay};
pub use pace::{forget, read_through_everything};
pub use pieces::{write_new, write_new_bytes};
pub use system::{Loaded, is_cached, read_if_cached};

/// Disks read whole blocks, into memory that begins where a page does. No disk has larger blocks than this.
pub const PAGE: usize = 1 << 12;
/// Requests for fewer bytes than this go through the page cache.
pub const LEAST: u64 = 1 << 20;
/// Those for ranges that have fewer bytes on average as well, unless each read is a round trip through a network.
const SHORT: u64 = 32 << 10;
/// Ranges that are closer than this are read as one, because one more read costs as much as so many bytes. If each read is
/// a round trip, that is more.
const GAP: u64 = 64 << 10;
const FAR_GAP: u64 = 512 << 10;
/// If that makes the reads so many times larger, it is not the best way. The page cache takes only the pages with
/// something that is wanted, unless each read is a round trip.
const MOST_MORE: u64 = 3;
const FAR_MOST_MORE: u64 = 64;
/// So many places in a range tell whether the page cache has it.
const SAMPLES: u64 = 4;
/// So many bytes tell how quickly the system shows them.
const SHOWN_FIRST: u64 = 1 << 20;

/// Reads of one thing in a file, such as an image or a table, that can go past the page cache.
#[derive(Default)]
pub struct Direct {
    /// Everything that belongs to it.
    whole: Range<u64>,
    /// The file, opened once more, if the system has a way past the page cache for it.
    file: OnceLock<Option<File>>,
}

/// The way past the page cache for a request. It takes the bytes through the page cache even so when that turns out to be
/// better.
#[cfg_attr(not(target_os = "linux"), expect(dead_code, reason = "nobody has one there"))]
pub struct Way<'a> {
    file: &'a File,
    direct: &'a File,
    disk: &'static Disk,
    is_far: bool,
    is_huge: bool,
    /// If the page cache would still have the bytes when somebody wants them again, how often somebody has already.
    stays: Option<u32>,
}

/// Whether the page cache has all of these ranges, as far as a few pages of them tell. The result is None where the
/// system does not say.
pub fn seems_cached(file: &File, ranges: &[Range<u64>]) -> Option<bool> {
    let length = |range: &Range<u64>| range.end - range.start;
    let all: u64 = ranges.iter().map(length).sum();
    let (mut before, mut rest) = (0, ranges.iter());
    let (mut range, mut here) = (rest.next()?, 0);
    for i in 0..SAMPLES {
        // Each time another place in each part, because a look at a page can bring it there.
        let place = (i * all + somewhere(all)) / SAMPLES;
        while place - before >= length(range) {
            before += length(range);
            range = rest.next()?;
        }
        here += u64::from(is_cached(file, range.start + (place - before))?);
    }
    Some(here > SAMPLES / 2)
}

/// Whether the system shows these bytes of a file on this disk in less time than it takes to copy them to a thread. Newer
/// systems show many pages at once, and older ones show each alone, and hold up other threads of the process meanwhile.
/// If this process has not seen that lately, a look at some of these bytes tells, unless the page cache does not have
/// them.
pub fn shows_quickly(file: &Arc<File>, device: u64, range: &Range<u64>) -> bool {
    let disk = Disk::on(device);
    disk.shows_quickly().unwrap_or_else(|| {
        let sample = range.start..range.end.min(range.start.saturating_add(SHOWN_FIRST));
        if sample.is_empty() || is_cached(file, sample.start) != Some(true) {
            return false;
        }
        let show = || {
            // SAFETY: nobody takes anything from these bytes.
            let map = unsafe { Map::new(file.clone(), sample.clone()) }.ok()?;
            let start = Instant::now();
            map.show(0..map.bytes().len()).then(|| start.elapsed())
        };
        // The first time shows how far away the system had what it knows about these pages.
        let took = show().and_then(|_| show()).unwrap_or(Duration::MAX);
        disk.note_shown(sample.end - sample.start, took)
    })
}

/// A number below `end`, another one each time.
fn somewhere(end: u64) -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    // Multiples of the golden ratio lie evenly between two whole numbers.
    let next = LAST.fetch_add(0x9E37_79B9_7F4A_7C15, Relaxed);
    ((u128::from(next) * u128::from(end)) >> 64) as u64
}

/// Whether each read of this file is a round trip through a network, as far as the size of its blocks tells.
pub fn is_far(file: &File) -> bool {
    file.metadata().is_ok_and(|about| file::is_far(&about))
}

impl Direct {
    /// For whoever reads from these bytes of a file.
    pub fn new(whole: Range<u64>) -> Direct {
        Direct {
            whole,
            ..Direct::default()
        }
    }

    /// The way past the page cache for [`Way::read_each`], if it can be the best one for these ranges, which are in the
    /// order of the file and do not overlap. The caller has to read them all then.
    pub fn way<'a>(&'a self, file: &'a File, ranges: &[Range<u64>]) -> Option<Way<'a>> {
        self.way_that(Counts::Waits, file, ranges)
    }

    /// The same for [`Way::read_into`].
    pub fn way_into<'a>(&'a self, file: &'a File, range: &Range<u64>) -> Option<Way<'a>> {
        self.way_that(Counts::All, file, slice::from_ref(range))
    }

    fn way_that<'a>(&'a self, counts: Counts, file: &'a File, ranges: &[Range<u64>]) -> Option<Way<'a>> {
        let (first, last) = (ranges.first()?, ranges.last()?);
        if last.end - first.start < LEAST {
            return None;
        }
        let about = file.metadata().ok()?;
        let (is_far, is_huge) = (file::is_far(&about), is_huge(self.whole.end - self.whole.start));
        if is_far && !is_huge {
            return None;
        }
        let (gap, most_more) = if is_far {
            (FAR_GAP, FAR_MOST_MORE)
        } else {
            (GAP, MOST_MORE)
        };
        // What the reads take, and what is in the pages that have something for the caller.
        let (mut reads, mut bytes, mut pages, mut end) = (0, 0, 0, None);
        for range in ranges {
            let page = PAGE as u64;
            let (start, next) = (range.start / page * page, range.end.next_multiple_of(page));
            pages += next - start.max(end.map_or(0, |end: u64| end.next_multiple_of(page)).min(next));
            match end {
                Some(end) if range.start - end <= gap => bytes += range.end - end,
                _ => (reads, bytes) = (reads + 1, bytes + (range.end - range.start)),
            }
            end = Some(range.end);
        }
        let is_worth_it = bytes >= LEAST && bytes <= pages * most_more && (is_far || bytes / reads >= SHORT);
        if !is_worth_it || seems_cached(file, ranges)? {
            return None;
        }
        let direct = self.file.get_or_init(|| system::open(file)).as_ref()?;
        let stays = will_stay([about.dev(), about.ino()], &(first.start..last.end)).filter(|_| !is_huge);
        let disk = Disk::on(about.dev());
        let limit = disk.limit(stays.is_some(), counts, 1);
        if !is_huge && disk.past(counts).is_some_and(|past| past > limit) {
            return None;
        }
        Some(Way {
            file,
            direct,
            disk,
            is_far,
            is_huge,
            stays,
        })
    }

    /// Whether bytes from this place of a file can go straight to this place in memory.
    /// [`Array::for_bytes_at`](crate::Array::for_bytes_at) makes such places.
    pub fn fits(at: u64, out: &[u8]) -> bool {
        (out.as_ptr().addr() as u64)
            .wrapping_sub(at)
            .is_multiple_of(PAGE as u64)
            && at.is_multiple_of(ALIGNED as u64)
    }
}

impl Way<'_> {
    /// Fill `out` with the bytes from `at` on, and give each part of them to `work` as soon as it is there, on up to
    /// `threads` threads. The parts have a multiple of 64 bytes, apart from the last one. If they do not
    /// [fit](Direct::fits), it takes another copy.
    pub fn read_into(&self, at: u64, out: &mut [u8], threads: usize, work: impl Fn(&mut [u8]) + Sync) -> Result<()> {
        system::read_into(self, at, out, threads, work)
    }

    /// Read some ranges of the file for each job, and give them to `work` as soon as all of them are there, on up to
    /// `threads` threads. The jobs should be in the order of the file.
    pub fn read_each<T: Send, E: From<Error> + Send>(
        &self,
        jobs: Vec<(T, Vec<Range<u64>>)>,
        threads: usize,
        work: impl Fn(T, Vec<Loaded>) -> Result<(), E> + Sync,
    ) -> Result<(), E> {
        system::read_each(self, jobs, threads, work)
    }

    /// Whether the bytes would stay in the page cache until somebody wants them again. Whoever could work with them there
    /// in much less time than any disk takes should leave this way then.
    pub fn stays(&self) -> bool {
        self.stays.is_some()
    }

    /// Ranges of a job that are closer than this should be one, because one more read costs as much as so many bytes.
    pub fn gap(&self) -> u64 {
        if self.is_far { FAR_GAP } else { GAP }
    }
}
