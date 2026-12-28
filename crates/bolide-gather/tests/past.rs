//! Long requests that come past the page cache. A process learns how quick a disk is, so this is a process of its own.
#![cfg(target_os = "linux")]
#![allow(unsafe_code)]

use std::fs::File;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;
use std::time::Duration;

use bolide_base::direct::{Direct, LEAST, Way, seems_cached};
use bolide_base::{Error, Result, Source};
use bolide_gather::{Block, Disk, Encoding, Gather, Goal, Kept, Origin, past_the_cache};

const PLAIN: Encoding = Encoding::Plain { size: 1, swapped: None };
/// Rows of so many bytes, one in each page.
const ROW: usize = 3000;
const PAGE: usize = 4096;

/// A file with other bytes in each page.
struct Sample {
    path: PathBuf,
    bytes: Vec<u8>,
}

impl Sample {
    fn new(name: &str, size: usize) -> Sample {
        let path = std::env::temp_dir().join(format!("gather-past-{name}-{}", std::process::id()));
        let bytes: Vec<u8> = (0..size as u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        // Nobody looks out for somebody who changes a file in the moment in which it was made.
        thread::sleep(Duration::from_millis(20));
        Sample { path, bytes }
    }

    /// Let the system forget what it has of the file in memory.
    fn forget(&self) {
        let file = File::open(&self.path).unwrap();
        file.sync_all().unwrap();
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }

    /// The bytes of so many rows, the first of which begins at `at`.
    fn rows(&self, at: usize, count: usize) -> Vec<u8> {
        let row = |i: usize| &self.bytes[at + i * PAGE..][..ROW];
        (0..count).flat_map(row).copied().collect()
    }
}

impl Drop for Sample {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
    }
}

/// A file that remembers whether there was a way past the page cache.
struct Asked {
    disk: Arc<Disk>,
    asked: AtomicUsize,
    given: AtomicUsize,
}

impl Asked {
    fn new(disk: Arc<Disk>) -> Arc<Asked> {
        let (asked, given) = (AtomicUsize::new(0), AtomicUsize::new(0));
        Arc::new(Asked { disk, asked, given })
    }
}

impl Source for Asked {
    fn size(&self) -> u64 {
        self.disk.size()
    }
    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.disk.read_at(out, at)
    }
}

impl Origin for Asked {
    fn check(&self) -> Result<()> {
        self.disk.check()
    }
    fn way(&self, ranges: &[Range<u64>]) -> Option<Way<'_>> {
        self.asked.fetch_add(1, Relaxed);
        let way = self.disk.way(ranges);
        self.given.fetch_add(usize::from(way.is_some()), Relaxed);
        way
    }
    fn is_ready(&self, ranges: &[Range<u64>]) -> bool {
        self.disk.is_ready(ranges)
    }
}

/// Read rows into `out`, so many for each part, and count the plans.
fn read(source: &Arc<dyn Origin>, at: usize, out: &mut [u8], rows: usize) -> (Result<bool>, usize) {
    let (count, plans) = (out.len() / ROW, AtomicUsize::new(0));
    let done = past_the_cache(out, rows * ROW, 3, |i, goal| {
        plans.fetch_add(1, Relaxed);
        let first = i * rows;
        let mut block = Block::run(0, (at + first * PAGE) as u64, 0, ROW);
        block.repeat(rows.min(count - first), PAGE as u64, ROW);
        let mut gather = Gather::new(source, PLAIN, goal);
        gather.add(block)?;
        gather.finish()
    });
    (done, plans.into_inner())
}

/// There is one test for all of this, because each part changes what the process knows about the disk.
#[test]
fn long_requests_come_past_the_page_cache_if_it_does_not_have_them() {
    let sample = Sample::new("rows", 16 << 20);
    let kept = Kept::new(Disk::open(&sample.path).unwrap());
    let has_way = {
        sample.forget();
        let (file, all) = (File::open(&sample.path).unwrap(), 0..sample.bytes.len() as u64);
        let direct = Direct::new(all.clone());
        seems_cached(&file, std::slice::from_ref(&all)) == Some(false)
            && direct.way(&file, std::slice::from_ref(&all)).is_some()
    };
    let mut came_past = 0;
    // Where the first row is, how many there are, and how many each part has. The first part is longer than a megabyte
    // in the file, and then shorter than that, at the start of the file and further on.
    for (at, count, rows) in [
        (0, 1000_usize, 300),
        (10, 700, 350),
        (5 << 20, 2500, 1),
        (5 << 20, 900, 400),
        (0, 4096, 255),
    ] {
        for is_cached in [false, true] {
            let (parts, mut out) = (count.div_ceil(rows), vec![0; count * ROW]);
            let what = format!("{count} rows from {at} on, {rows} for each part, cached: {is_cached}");
            if is_cached {
                std::fs::read(&sample.path).unwrap();
            } else {
                sample.forget();
            }
            let disk = kept.steady(|disk| Ok(Same(disk.clone()))).unwrap().0;
            let asked = Asked::new(disk);
            let source: Arc<dyn Origin> = asked.clone();
            let all = at as u64..sample.bytes.len() as u64;
            let is_here = seems_cached(asked.disk.file().file(), std::slice::from_ref(&all)) != Some(false);
            let (done, plans) = read(&source, at, &mut out, rows);
            let is_done = done.unwrap();
            assert_eq!(is_done, asked.given.load(Relaxed) == 1, "{what}");
            if is_done {
                assert!(out == sample.rows(at, count), "{what}");
                came_past += 1;
            } else {
                assert!(out.iter().all(|&byte| byte == 0), "{what}");
            }
            // One long part tells that everything is there already.
            let is_first_enough = rows * PAGE > LEAST as usize && is_here;
            assert_eq!(plans, if is_first_enough { 1 } else { parts }, "{what}");
            assert_eq!(asked.asked.load(Relaxed), usize::from(!is_first_enough), "{what}");
        }
    }
    assert!(came_past > 0 || !has_way);

    // Whatever is short comes in the usual way, and nobody makes a plan for it.
    let disk = Arc::new(Disk::open(&sample.path).unwrap());
    let source: Arc<dyn Origin> = disk.clone();
    let mut out = vec![0; LEAST as usize - 1];
    let done = past_the_cache(&mut out, 1 << 18, 3, |_, _| panic!("a plan"));
    assert!(!done.unwrap());
    let mut out = vec![0; LEAST as usize];
    let plans = AtomicUsize::new(0);
    sample.forget();
    let plan = |i: usize, goal: Goal| {
        plans.fetch_add(1, Relaxed);
        let mut gather = Gather::new(&source, PLAIN, goal);
        gather.add(Block::run(0, (i << 18) as u64, 0, 1 << 18))?;
        gather.finish()
    };
    if past_the_cache(&mut out, 1 << 18, 3, plan).unwrap() {
        assert!(out == sample.bytes[..out.len()]);
    }
    assert_eq!(plans.into_inner(), 4);

    // Nothing happens if a part needs something from another file, does not know what it needs, or fails.
    let other: Arc<dyn Origin> = Arc::new(Disk::open(&sample.path).unwrap());
    for i_wrong in 0..4 {
        for wrong in 0..3 {
            sample.forget();
            let mut out = vec![0; 1 << 20];
            let done = past_the_cache(&mut out, 1 << 18, 3, |i, goal| {
                let is_wrong = i == i_wrong;
                let source = if is_wrong && wrong == 0 { &other } else { &source };
                let mut goal = goal;
                if is_wrong && wrong == 1 {
                    assert!(goal.part(0..1).memory().is_none());
                }
                if is_wrong && wrong == 2 {
                    return Err(Error::File("no".into()));
                }
                let mut gather = Gather::new(source, PLAIN, goal);
                gather.add(Block::run(0, (i << 18) as u64, 0, 1 << 18))?;
                gather.finish()
            });
            assert!(!done.unwrap() && out.iter().all(|&byte| byte == 0), "{i_wrong} {wrong}");
        }
    }

    // Another program writes to the file between the plan and the end.
    sample.forget();
    let writer = File::options().write(true).open(&sample.path).unwrap();
    let tries = AtomicUsize::new(0);
    let found = kept.steady(|disk| {
        let (source, mut out) = (disk.clone() as Arc<dyn Origin>, vec![0; 1 << 21]);
        let try_ = tries.fetch_add(1, Relaxed);
        let is_done = past_the_cache(&mut out, 1 << 20, 3, |i, goal| {
            if i == 1 && try_ == 0 {
                writer.write_all_at(&vec![9; 1 << 21], 0).unwrap();
            }
            let mut gather = Gather::new(&source, PLAIN, goal);
            gather.add(Block::run(0, (i << 20) as u64, 0, 1 << 20))?;
            gather.finish()
        })?;
        if !is_done {
            disk.read_at(&mut out, 0)?;
        }
        Ok(out)
    });
    assert!(found.unwrap().iter().all(|&byte| byte == 9));
    assert!(tries.into_inner() > 1);
}

/// A file, for a function that wants to compare what it gets.
struct Same(Arc<Disk>);

impl std::hash::Hash for Same {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}
