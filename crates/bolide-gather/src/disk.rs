//! Files on a disk: what is done when another program writes to one during a read, and the way past the page cache, for
//! whoever reads much that is not in memory. [`bolide_base::direct`] knows when that is the best one.

use std::hash::Hash;
use std::iter;
use std::ops::Range;
use std::path::PathBuf;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use bolide_base::array::Shared;
use bolide_base::direct::{Direct, LEAST, Loaded, Way, seems_cached};
use bolide_base::file::{Bytes, Look, check};
use bolide_base::lock::Latest;
use bolide_base::slow::Timed;
use bolide_base::{Error, File, Result, Source, Version, steady};

use crate::{Block, Encoding, Placed, SHOWN, is_close, scatter};

/// Bytes that can have a way past the page cache. [`Disk`] is one for a file, [`Bytes`] for what is in memory, and
/// [`Timed`] makes one of every other [`Source`], such as a file on a server.
pub trait Origin: Source {
    /// Read bytes without a look whether they are right. Whoever does this calls [`check`](Origin::check) after the
    /// last of them.
    fn read_once(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.read_at(out, at)
    }

    /// Tell [`steady`] if another program has written to the file since it was opened. Everything that comes from the
    /// file has to be read by then, and must not go anywhere before.
    fn check(&self) -> Result<()> {
        Ok(())
    }

    /// That way, if it can be the best one for these ranges. They are in order and do not overlap.
    fn way(&self, _ranges: &[Range<u64>]) -> Option<Way<'_>> {
        None
    }

    /// The file where the system shows it, if this range is in memory. It [may not be worth it](Origin::pays_to_look).
    fn look(&self, _range: Range<u64>) -> Option<Look<'_>> {
        None
    }

    /// Whether that is quicker than to read pieces of this range. To read them takes as long as so many `reads` of a
    /// few bytes, and they lie in no more than so many `parts` of 64 KB.
    fn pays_to_look(&self, _range: &Range<u64>, _reads: u64, _parts: u64) -> bool {
        true
    }

    /// Whether it is of no use for these ranges, because memory has them already, as far as a few places tell.
    fn is_ready(&self, _ranges: &[Range<u64>]) -> bool {
        true
    }
}

impl Origin for Bytes {}
impl<S: Source> Origin for Timed<S> {}

/// The system shows a file to a program in parts of 64 KB, each when the program first looks there. That takes as long
/// as this many short reads, 4 to 7 µs if the page cache has the file in single pages. From then on, a piece takes a
/// third of the time of a read.
const PRICE: u64 = 10;

/// An open file.
///
/// Each read tells [`steady`] if another program has written to the file since it was opened. So whoever reads does
/// that within `steady`, and opens the file again for the next try, as [`Kept`] does. If a program cuts a file off
/// during a read and writes the bytes again at once, the system can bring zeros for them, and only the times of the
/// file tell.
pub struct Disk {
    file: Timed<Arc<File>>,
    direct: Direct,
    /// All of them, if the file is short.
    bytes: Option<Vec<u8>>,
    /// So many times has something been read that the system could have shown.
    reads: AtomicU64,
}

impl Disk {
    /// Open the version of a file that its path leads to now.
    pub fn open(path: impl Into<PathBuf>) -> Result<Disk> {
        // This waits for a write that is under way.
        Ok(Disk::from(File::open(path)?))
    }

    /// Read a short file now, because many small pieces of it are needed. That takes less time than to ask the system
    /// for each of them.
    pub fn with_bytes(mut self) -> Result<Disk> {
        const SHORT: u64 = 1 << 15;
        if self.size() <= SHORT {
            self.bytes = Some(self.read_range(0..self.size())?);
        }
        Ok(self)
    }

    /// The file itself.
    pub fn file(&self) -> &Arc<File> {
        &self.file.0
    }

    /// The file as it is now.
    fn again(&self) -> Result<Disk> {
        let disk = match File::open(self.file().path()) {
            // It is still there for whoever has it open.
            Err(Error::Missing(_)) => Disk::from(self.file().again()?),
            now => Disk::from(now?),
        };
        if self.bytes.is_some() {
            disk.with_bytes()
        } else {
            Ok(disk)
        }
    }
}

impl From<File> for Disk {
    fn from(file: File) -> Disk {
        Disk::from(Arc::new(file))
    }
}

/// For one that others have open as well, as [`files::open`](bolide_base::files::open) gives it.
impl From<Arc<File>> for Disk {
    fn from(file: Arc<File>) -> Disk {
        Disk {
            direct: Direct::new(0..file.size()),
            file: Timed(file),
            bytes: None,
            reads: AtomicU64::new(0),
        }
    }
}

impl Source for Disk {
    fn size(&self) -> u64 {
        self.file.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        let read = self.read_once(out, at);
        // An error can come from a change too.
        self.check()?;
        read
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.file.view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        if self.bytes.is_none() {
            self.file.prepare(range);
        }
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        if self.bytes.is_none() {
            self.file.begin(ranges);
        }
    }

    fn version(&self) -> Option<Version> {
        self.file.version()
    }

    fn is_far(&self) -> bool {
        self.file.is_far()
    }

    fn whole(&self) -> Option<Shared> {
        self.file.whole()
    }
}

impl Origin for Disk {
    fn read_once(&self, out: &mut [u8], at: u64) -> Result<()> {
        let Some(bytes) = &self.bytes else {
            return self.file.read_at(out, at);
        };
        let range = at..at.saturating_add(out.len() as u64);
        check(&range, self.size())?;
        out.copy_from_slice(&bytes[range.start as usize..range.end as usize]);
        Ok(())
    }

    fn check(&self) -> Result<()> {
        self.file().check()
    }

    fn way(&self, ranges: &[Range<u64>]) -> Option<Way<'_>> {
        self.direct.way(self.file().file(), ranges)
    }

    fn look(&self, range: Range<u64>) -> Option<Look<'_>> {
        let file = self.file();
        let is_here = !file.is_far() && file.is_unchanged() && seems_cached(file.file(), &[range]) == Some(true);
        let look = is_here.then(|| file.look()).flatten()?;
        // Once a page was gone, it is never shown again.
        look.check().is_ok().then_some(look)
    }

    /// To look at a file that stays open is quicker, but nobody knows whether this one does. So the pieces are read until
    /// that has taken as long as to be shown all of the file, and nobody waits for more than twice of what is best. If
    /// so much of a part is read that it takes longer than to be shown it, that pays at once.
    fn pays_to_look(&self, range: &Range<u64>, reads: u64, parts: u64) -> bool {
        let price = |bytes: u64| bytes.div_ceil(SHOWN).saturating_mul(PRICE);
        let here = price(range.end.saturating_sub(range.start));
        reads >= here.min(parts.saturating_mul(PRICE)) || self.reads.fetch_add(reads, Relaxed) >= price(self.size())
    }

    fn is_ready(&self, ranges: &[Range<u64>]) -> bool {
        seems_cached(self.file().file(), ranges).unwrap_or(true)
    }
}

/// A file that stays open for many reads, and is opened again when another program has changed it.
pub struct Kept(Latest<Disk>);

impl Kept {
    /// Keep this file.
    pub fn new(disk: Disk) -> Kept {
        Kept(Latest::new(Arc::new(disk)))
    }

    /// Make something of the file, and make it again if another program writes to the file meanwhile.
    /// [`steady`](steady::steady) says when it is right. The last thing that `work` does with the file is to
    /// [`check`](Origin::check) it, and [`Gather`](crate::Gather) does that by itself.
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use bolide_gather::{Block, Disk, Encoding, Gather, Goal, Kept, Origin};
    ///
    /// # let path = std::env::temp_dir().join(format!("gather-kept-{}", std::process::id()));
    /// # std::fs::write(&path, [1, 2, 3, 4]).unwrap();
    /// let kept = Kept::new(Disk::open(&path)?);
    /// let found = kept.steady(|disk| {
    ///     let (file, mut out) = (disk.clone() as Arc<dyn Origin>, vec![0; 2]);
    ///     let plain = Encoding::Plain { size: 1, swapped: None };
    ///     let mut gather = Gather::new(&file, plain, Goal::Read(&mut out));
    ///     gather.add(Block::run(0, 1, 0, 2))?;
    ///     gather.finish()?;
    ///     Ok(out)
    /// })?;
    /// assert_eq!(found, [2, 3]);
    /// # std::fs::remove_file(path).unwrap();
    /// # Ok::<_, bolide_base::Error>(())
    /// ```
    pub fn steady<T: Hash>(&self, mut work: impl FnMut(&Arc<Disk>) -> Result<T>) -> Result<T> {
        let mut last: Option<Arc<Disk>> = None;
        steady::steady(|| {
            let mut disk = self.0.get();
            // Otherwise another thread has opened it again already.
            let has_changed = last.as_ref().is_some_and(|last| Arc::ptr_eq(last, &disk));
            // Another program can have changed a fresh one since the last request without a trace.
            if has_changed || disk.file().is_fresh() {
                disk = Arc::new(disk.again()?);
                self.0.replace(disk.clone());
            }
            last = Some(disk.clone());
            work(&disk)
        })
    }
}

/// What to do with blocks of a file.
pub enum Goal<'a> {
    /// Read them into this memory.
    Read(&'a mut [u8]),
    /// The same past the processor's caches, for a part of a large result.
    Past(&'a mut [u8]),
    /// Ask the system to get them ready.
    Ask,
    /// Only note them. Their values go into some memory from this byte on.
    Plan(&'a mut Plan, usize),
}

impl<'a> Goal<'a> {
    /// The same for this part of the memory.
    pub fn part(&mut self, bytes: Range<usize>) -> Goal<'_> {
        match self {
            Goal::Read(out) => Goal::Read(&mut out[bytes]),
            Goal::Past(out) => Goal::Past(&mut out[bytes]),
            Goal::Ask => Goal::Ask,
            Goal::Plan(plan, start) => Goal::Plan(plan, *start + bytes.start),
        }
    }

    /// The memory to read into, for whoever cannot say before what they need.
    pub fn memory(self) -> Option<&'a mut [u8]> {
        match self {
            Goal::Read(out) | Goal::Past(out) => Some(out),
            Goal::Ask => None,
            Goal::Plan(plan, _) => {
                plan.is_complete = false;
                None
            }
        }
    }
}

/// Blocks that one read brings, and where their values go.
pub(crate) struct Together {
    pub range: Range<u64>,
    pub encoding: Encoding,
    /// The byte from which on the memory is that of the blocks.
    pub start: usize,
    pub blocks: Vec<Block>,
}

/// All that somebody needs from one file.
pub struct Plan {
    source: Option<Arc<dyn Origin>>,
    pub(crate) reads: Vec<Together>,
    /// Whether nothing is missing here.
    is_complete: bool,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            source: None,
            reads: Vec::new(),
            is_complete: true,
        }
    }
}

impl Plan {
    /// Note blocks, which are in order. `start` is where the memory begins that they are about.
    pub(crate) fn add(&mut self, source: &Arc<dyn Origin>, encoding: Encoding, start: usize, blocks: Vec<Placed>) {
        let known = self.source.get_or_insert_with(|| source.clone());
        self.is_complete &= Arc::ptr_eq(known, source);
        let mut rest = blocks.into_iter().peekable();
        while let Some((from, end, block)) = rest.next() {
            let (mut range, mut blocks) = (from..end, vec![block]);
            while let Some((_, end, block)) = rest.next_if(|(from, end, _)| is_close(&range, *from, *end)) {
                range.end = range.end.max(end);
                blocks.push(block);
            }
            self.is_complete &= check(&range, source.size()).is_ok();
            self.reads.push(Together {
                range,
                encoding,
                start,
                blocks,
            });
        }
    }
}

/// Fill `out` past the page cache, if that is the best way. Otherwise the result is false, and nothing has happened.
///
/// Each part of `out` has so many bytes, apart from the last one, and is filled by one of the threads. `plan` says what
/// the part with a number needs.
pub fn past_the_cache(
    out: &mut [u8],
    part_bytes: usize,
    threads: usize,
    plan: impl Fn(usize, Goal) -> Result<()>,
) -> Result<bool> {
    if (out.len() as u64) < LEAST {
        return Ok(false);
    }
    let plan = |i: usize| {
        let mut all = Plan::default();
        // What fails here fails again when somebody reads it in the usual way.
        plan(i, Goal::Plan(&mut all, 0)).ok()?;
        all.is_complete.then_some(all)
    };
    // The first part mostly tells whether the page cache has everything, and it takes no time to plan it. Only the
    // request for all parts asks for the way, because that counts how often somebody wants the same.
    let first = plan(0);
    let Some((first, source)) = first.and_then(|first| first.source.clone().map(|source| (first, source))) else {
        return Ok(false);
    };
    let ranges = ranges(slice::from_ref(&first));
    let is_long = ranges.last().map_or(0, |last| last.end - ranges[0].start) >= LEAST;
    if is_long && source.is_ready(&ranges) {
        return Ok(false);
    }
    let count = out.len().div_ceil(part_bytes);
    let plans: Option<Vec<_>> = iter::once(Some(first)).chain((1..count).map(plan)).collect();
    let is_same = |plan: &Plan| plan.source.as_ref().is_none_or(|other| Arc::ptr_eq(other, &source));
    let Some(plans) = plans.filter(|plans| plans.iter().all(is_same)) else {
        return Ok(false);
    };
    let Some(way) = source.way(&self::ranges(&plans)) else {
        return Ok(false);
    };
    let jobs = plans.iter().zip(out.chunks_mut(part_bytes)).map(|(plan, out)| {
        let ranges = plan.reads.iter().map(|read| read.range.clone()).collect();
        ((&*plan.reads, out), ranges)
    });
    let read = way.read_each(
        jobs.collect(),
        threads,
        |(reads, out): (&[Together], &mut [u8]), loaded| fill(reads, loaded.iter().map(Loaded::bytes), out),
    );
    source.check()?;
    read.map(|()| true)
}

/// Put values where they belong, from the bytes that these reads have brought.
pub(crate) fn fill<'a>(reads: &[Together], bytes: impl Iterator<Item = &'a [u8]>, out: &mut [u8]) -> Result<()> {
    for (read, bytes) in reads.iter().zip(bytes) {
        for block in &read.blocks {
            scatter(bytes, read.range.start, block, read.encoding, &mut out[read.start..])?;
        }
    }
    Ok(())
}

fn ranges(plans: &[Plan]) -> Vec<Range<u64>> {
    let all = plans.iter().flat_map(|plan| &plan.reads);
    in_order(all.map(|read| read.range.clone()).collect())
}

/// The same ranges in order, and without overlaps.
pub fn in_order(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|next, range| {
        let is_one = next.start <= range.end;
        if is_one {
            range.end = range.end.max(next.end);
        }
        is_one
    });
    ranges
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::io::{Seek, SeekFrom, Write};
    use std::time::Duration;
    use std::{fs, thread};

    use bolide_base::file::Bytes;

    use super::*;

    const BYTES: [u8; 10_000] = [7; 10_000];

    fn temporary(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("gather-{name}-{}", std::process::id()))
    }

    /// A file, and the same one for another program that writes to it.
    fn file(name: &str) -> (Kept, fs::File) {
        let path = temporary(name);
        fs::write(&path, BYTES).unwrap();
        let other = fs::File::options().write(true).open(&path).unwrap();
        // Nobody looks out for somebody who changes a file in the moment in which it was made.
        thread::sleep(Duration::from_millis(20));
        (Kept::new(Disk::open(path).unwrap()), other)
    }

    fn write(mut file: &fs::File, bytes: &[u8], at: u64) {
        file.seek(SeekFrom::Start(at)).unwrap();
        file.write_all(bytes).unwrap();
    }

    /// Read everything while something happens in each try, and count them.
    fn read(file: &Kept, during: impl Fn(usize)) -> (Result<Vec<u8>>, usize) {
        let mut tries = 0;
        let done = file.steady(|file| {
            tries += 1;
            let mut out = vec![0; BYTES.len()];
            let done = file.read_once(&mut out, 0);
            during(tries);
            file.check()?;
            done.map(|()| out)
        });
        (done, tries)
    }

    #[test]
    fn whatever_was_read_during_a_change_is_read_again() {
        let (file, other) = file("again");
        let cut = || other.set_len(100).unwrap();
        let restore = || write(&other, &BYTES[100..], 100);
        for _ in 0..5 {
            // The size is the same as before, and so may be the time if the last change was just now.
            let (found, tries) = read(&file, |i| {
                if i == 1 {
                    cut();
                    restore();
                }
            });
            assert_eq!(found.unwrap(), BYTES);
            assert!((2..=12).contains(&tries), "{tries}");
        }
        // What is gone is an error, and the rest is still there.
        cut();
        assert!(read(&file, |_| ()).0.is_err());
        let start = file.steady(|file| {
            let mut start = [0; 100];
            file.read_at(&mut start, 0).map(|()| start)
        });
        assert_eq!(start.unwrap(), BYTES[..100]);
        restore();
        assert_eq!(read(&file, |_| ()).0.unwrap(), BYTES);
        // After a while, nobody can have missed anything, and whoever has seen the change has opened the file again.
        thread::sleep(Duration::from_millis(30));
        read(&file, |_| ()).0.unwrap();
        assert_eq!(read(&file, |_| ()).1, 1);
        fs::remove_file(file.0.get().file().path()).unwrap();
    }

    #[test]
    fn a_disk_says_the_same_as_its_file() {
        let path = temporary("same");
        fs::write(&path, vec![7; 1 << 15]).unwrap();
        let disk = Disk::open(&path).unwrap();
        assert_eq!(disk.version(), Some(disk.file().opened()));
        assert_eq!(disk.is_far(), disk.file().is_far());
        assert!(disk.view(0..1).is_none() && disk.whole().is_none());
        // Up to this length, all of it comes at once.
        assert_eq!(disk.with_bytes().unwrap().bytes.map(|bytes| bytes.len()), Some(1 << 15));
        fs::write(&path, vec![7; (1 << 15) + 1]).unwrap();
        assert!(Disk::open(&path).unwrap().with_bytes().unwrap().bytes.is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn only_what_is_in_memory_and_as_it_was_is_shown() {
        let (file, other) = file("shown");
        let disk = file.0.get();
        let all = 0..BYTES.len() as u64;
        if disk.is_far() || seems_cached(disk.file().file(), slice::from_ref(&all)) != Some(true) {
            return;
        }
        assert!(disk.is_ready(slice::from_ref(&all)));
        assert_eq!(disk.look(all.clone()).unwrap().bytes(), BYTES);
        write(&other, &[1], 0);
        assert!(disk.look(all).is_none());
        fs::remove_file(disk.file().path()).unwrap();
    }

    #[test]
    fn a_file_is_shown_once_it_has_been_read_for_as_long_as_that_takes() {
        let (path, all) = (temporary("rent"), 0..100 * SHOWN);
        fs::File::create(&path).unwrap().set_len(all.end).unwrap();
        let new = || Disk::open(&path).unwrap();

        // 100 parts, each for the price of ten reads. The reads before count.
        let disk = new();
        assert!((0..10).all(|_| !disk.pays_to_look(&all, 100, 100)));
        assert!(disk.pays_to_look(&all, 1, 1));
        // Somebody who reads as much as that takes does not wait for others.
        assert!(!new().pays_to_look(&all, 999, 100));
        assert!(new().pays_to_look(&all, 1000, 100));
        // It is enough to be shown the parts that somebody needs, or the range if there are more pieces than parts.
        assert!(!new().pays_to_look(&all, 29, 3));
        assert!(new().pays_to_look(&all, 30, 3));
        assert!(!new().pays_to_look(&(SHOWN..2 * SHOWN + 1), 19, 50));
        assert!(new().pays_to_look(&(SHOWN..2 * SHOWN + 1), 20, 50));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_plan_knows_where_its_values_go_and_whether_something_is_missing() {
        let mut memory = vec![0; 100];
        assert_eq!(
            Goal::Read(&mut memory).part(10..30).memory().map(|out| out.len()),
            Some(20)
        );
        assert_eq!(Goal::Past(&mut memory).memory().map(|out| out.len()), Some(100));
        assert!(Goal::Ask.memory().is_none());

        let source = |size: usize| Arc::new(Bytes(Arc::new(vec![0; size]))) as Arc<dyn Origin>;
        let (one, other) = (source(100), source(100));
        let plain = Encoding::Plain { size: 1, swapped: None };
        // The first block at 40 and the second one behind it, for the memory from byte 5 + 7 on.
        let plan = |sources: [&Arc<dyn Origin>; 2], second: u64| {
            let mut plan = Plan::default();
            let mut goal = Goal::Plan(&mut plan, 5);
            for (source, at) in sources.into_iter().zip([40, second]) {
                let mut gather = crate::Gather::new(source, plain, goal.part(7..20));
                gather.add(Block::run(0, at, 0, 10)).unwrap();
                gather.finish().unwrap();
            }
            plan
        };
        let good = plan([&one, &one], 90);
        assert!(good.is_complete);
        assert_eq!(good.reads.iter().map(|read| read.start).collect::<Vec<_>>(), [12, 12]);
        assert_eq!(ranges(&[good]), [40..50, 90..100]);
        // From another file, and past the end.
        assert!(!plan([&one, &other], 90).is_complete);
        assert!(!plan([&other, &one], 90).is_complete);
        let mut plan = Plan::default();
        assert!(Goal::Plan(&mut plan, 0).memory().is_none() && !plan.is_complete);
    }

    /// On many systems, the clock for the times of files goes on every few milliseconds.
    #[test]
    fn a_change_between_two_requests_is_seen_though_the_file_is_new() {
        let path = temporary("new");
        for i in 1..=50 {
            fs::write(&path, BYTES).unwrap();
            let other = fs::File::options().write(true).open(&path).unwrap();
            // What it has in memory is only good for as long as nobody writes to the file.
            let file = Kept::new(Disk::open(&path).unwrap().with_bytes().unwrap());
            for byte in [i, i + 100] {
                write(&other, &[byte; 10], 0);
                assert_eq!(read(&file, |_| ()).0.unwrap()[..11], [&[byte; 10][..], &[7]].concat());
            }
            fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn a_file_that_changes_all_the_time_is_an_error_unless_the_same_stays_there() {
        let (file, other) = file("always");
        let (found, _) = read(&file, |i| write(&other, &[i as u8], 0));
        assert!(found.unwrap_err().to_string().contains("all the time"));
        write(&other, &[7], 0);
        // Another program makes it longer.
        let end = Cell::new(BYTES.len() as u64);
        let (found, tries) = read(&file, |_| {
            write(&other, &[8; 50], end.replace(end.get() + 50));
        });
        assert!(found.unwrap() == BYTES && tries >= 3);
        fs::remove_file(file.0.get().file().path()).unwrap();
    }

    /// Each part is right on its own, but all of them have to be from the same version. Windows only gives a file its new
    /// times when somebody who writes to it closes it, so nobody notices this there.
    #[cfg(unix)]
    #[test]
    fn parts_that_several_threads_read_belong_together() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use std::time::Instant;

        use bolide_base::pool;

        const SIZE: usize = 1 << 25;
        let path = std::env::temp_dir().join(format!("gather-long-{}", std::process::id()));
        fs::write(&path, vec![0; SIZE]).unwrap();
        let other = fs::File::options().write(true).open(&path).unwrap();
        let file = Kept::new(Disk::open(&path).unwrap());
        let (is_done, mut count, mut mixed) = (AtomicBool::new(false), 0, 0);
        thread::scope(|scope| {
            scope.spawn(|| {
                for i in (1..=250).cycle() {
                    if is_done.load(Relaxed) {
                        break;
                    }
                    write(&other, &vec![i; SIZE], 0);
                    thread::sleep(Duration::from_millis(60));
                }
            });
            let (start, mut out) = (Instant::now(), vec![0; SIZE]);
            while start.elapsed() < Duration::from_secs(1) {
                let read = file.steady(|file| {
                    let parts = out.chunks_mut(SIZE / 64).enumerate().collect();
                    pool::run_each(parts, 4, |(i, out)| file.read_at(out, (i * SIZE / 64) as u64))?;
                    Ok(steady::filled(&out))
                });
                if read.is_ok() {
                    // Whoever panics here never says that it is done, and the other thread goes on for ever.
                    mixed += usize::from(out.iter().any(|&byte| byte != out[0]));
                    count += 1;
                }
            }
            is_done.store(true, Relaxed);
        });
        fs::remove_file(path).unwrap();
        assert!(count > 3 && mixed == 0, "{mixed} of {count}");
    }
}
