// A list with a single range is what it looks like here.
#![allow(clippy::single_range_in_vec_init)]

use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::pace::{Writes, read_through_everything};
use super::pieces::{Pieces, Ready};
use super::*;
use crate::{Array, DType, Error};

/// A file with other bytes in each page.
struct Sample {
    path: PathBuf,
    bytes: Vec<u8>,
    file: File,
}

impl Sample {
    fn new(name: &str, size: usize) -> Sample {
        let path = std::env::temp_dir().join(format!("bolide-direct-{}-{name}", std::process::id()));
        let bytes: Vec<u8> = (0..size as u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        file.sync_all().unwrap();
        Sample { path, bytes, file }
    }

    /// Where it is known whether the disk is quick, or not yet.
    fn way<'a>(&'a self, direct: &'a File, is_quick: Option<bool>) -> Way<'a> {
        Way {
            file: &self.file,
            direct,
            disk: Disk::known(is_quick),
            is_far: false,
            is_huge: false,
        }
    }

    fn forget(&self) {
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
}

impl Drop for Sample {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
    }
}

const ALL: [Option<bool>; 3] = [None, Some(false), Some(true)];

#[test]
fn bytes_are_those_of_the_file() {
    let sample = Sample::new("bytes", (9 << 20) + 1234);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let all = sample.bytes.len() as u64;
    for (threads, is_quick) in [1, 3].into_iter().flat_map(|n| ALL.map(|is_quick| (n, is_quick))) {
        for (start, end) in [
            (0, all),
            (2880, all),
            (5760, 5760 + 64),
            (4096, 8192),
            (4032, 4160),
            (2880, 2880 + (5 << 20)),
            (1 << 20, 3 << 20),
            (all / 64 * 64, all),
            (2881, (3 << 20) + 5),
            (64, all),
        ] {
            let size = (end - start) as usize;
            let mut array = Array::for_bytes_at(start, DType::UInt8, &[size]).unwrap();
            let out = array.bytes_mut();
            assert!(out.as_ptr().addr().is_multiple_of(64));
            assert!(Direct::fits(start, out) || size < 1 << 20 || !start.is_multiple_of(64));
            let seen = AtomicUsize::new(0);
            let work = |part: &mut [u8]| {
                seen.fetch_add(part.len(), Ordering::Relaxed);
                part.iter_mut().for_each(|byte| *byte ^= 1);
            };
            let way = sample.way(&direct, is_quick);
            way.read_into(start, out, threads, work).unwrap();
            assert_eq!(seen.into_inner(), size);
            let expected = &sample.bytes[start as usize..end as usize];
            assert!(
                out.iter().zip(expected).all(|(got, byte)| *got == byte ^ 1),
                "{start} to {end}"
            );
        }
        let ranges = |i: u64| {
            let start = i * 77_777;
            vec![
                start..start + 50_001,
                start + 60_000..start + 60_000,
                (start + 65_536)..(start + 70_000),
            ]
        };
        let jobs: Vec<_> = (0..117).map(|i| (i, ranges(i))).collect();
        let done = AtomicUsize::new(0);
        let work = |i: u64, loaded: Vec<Loaded>| {
            assert_eq!(loaded.len(), 3);
            for (loaded, range) in loaded.iter().zip(ranges(i)) {
                assert_eq!(*loaded.range(), range);
                assert_eq!(loaded.bytes(), &sample.bytes[range.start as usize..range.end as usize]);
                assert!(loaded.and_more().len() >= loaded.bytes().len() + PAGE);
            }
            done.fetch_add(1, Ordering::Relaxed);
            Ok::<_, Error>(())
        };
        let way = sample.way(&direct, is_quick);
        way.read_each(jobs, threads, work).unwrap();
        assert_eq!(done.into_inner(), 117);
    }
}

#[test]
fn errors_and_panics_leave_nothing_behind() {
    let sample = Sample::new("errors", 6 << 20);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let jobs = |end: u64| (0..end).map(|i| (i, vec![i << 16..(i + 1) << 16])).collect::<Vec<_>>();
    for (threads, is_quick) in [1, 4].into_iter().flat_map(|n| ALL.map(|is_quick| (n, is_quick))) {
        let way = sample.way(&direct, is_quick);
        let failed: Result<()> = way.read_each(jobs(96), threads, |i, _| match i {
            5.. => Err(Error::Argument(format!("{i}"))),
            _ => Ok(()),
        });
        assert_eq!(failed, Err(Error::Argument("5".into())));
        // Behind the end of the file.
        let failed: Result<()> = way.read_each(jobs(98), threads, |_, _| Ok(()));
        assert!(failed.unwrap_err().text().contains("reading byte 6291456"));
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            way.read_each(jobs(96), threads, |i, _| {
                if i == 3 {
                    panic!("on purpose")
                } else {
                    Ok::<_, Error>(())
                }
            })
        }));
        assert!(panic.is_err());
        way.read_each(jobs(96), threads, |_, _| Ok::<_, Error>(())).unwrap();
    }
}

#[test]
fn a_job_can_have_more_reads_than_the_queue() {
    let sample = Sample::new("many", 6 << 20);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    for threads in [1, 4] {
        let ranges = |job: u64| {
            (0..500)
                .map(|i| ((3 * i + job) << 12) + 5..((3 * i + job) << 12) + 100)
                .collect()
        };
        let jobs: Vec<(u64, Vec<Range<u64>>)> = (0..3).map(|job| (job, ranges(job))).collect();
        let done = AtomicUsize::new(0);
        let work = |job, loaded: Vec<Loaded>| {
            for (loaded, range) in loaded.iter().zip(ranges(job)) {
                assert_eq!(loaded.bytes(), &sample.bytes[range.start as usize..range.end as usize]);
                done.fetch_add(1, Ordering::Relaxed);
            }
            Ok::<_, Error>(())
        };
        let way = sample.way(&direct, Some(true));
        way.read_each(jobs, threads, work).unwrap();
        assert_eq!(done.into_inner(), 1500);
    }
}

/// Whether the page cache gives its pages back, and says so.
fn can_forget(sample: &Sample) -> bool {
    sample.forget();
    let all = 0..sample.bytes.len() as u64;
    system::open(&sample.file).is_some() && seems_cached(&sample.file, &[all]) == Some(false)
}

#[test]
fn only_cold_ranges_of_quick_disks_have_a_way() {
    let sample = Sample::new("cached", 8 << 20);
    let direct = Direct::new(0..8 << 20);
    let has_way_again = |ranges: &[Range<u64>]| direct.way(&sample.file, ranges).is_some();
    let has_way = |ranges: &[Range<u64>]| {
        forget();
        read_through_everything();
        has_way_again(ranges)
    };
    let (all, ms) = ([0..8 << 20], std::time::Duration::from_millis);
    // It was just written.
    assert_ne!(seems_cached(&sample.file, &all), Some(false));
    assert!(!has_way(&all));
    if !can_forget(&sample) {
        return;
    }
    // The page cache would keep it.
    forget();
    assert!(!has_way_again(&all));
    // Nobody knows the disk yet.
    assert!(has_way(&all));
    let disk = Disk::on(sample.file.metadata().unwrap().dev());
    disk.note_first(8 << 20, ms(20));
    assert!(!has_way(&all));
    disk.note_first(8 << 20, ms(2));
    assert!(has_way(&all) && has_way(&[LEAST..2 * LEAST]));
    // Such a read leaves nothing in the page cache. So the next one goes through it.
    let mut out = Array::for_bytes_at(0, DType::UInt8, &[8 << 20]).unwrap();
    forget();
    read_through_everything();
    let way = direct.way(&sample.file, &all).unwrap();
    way.read_into(0, out.bytes_mut(), 1, |_| ()).unwrap();
    assert!(out.bytes() == sample.bytes);
    assert_eq!(seems_cached(&sample.file, &all), Some(false));
    disk.note_first(8 << 20, ms(2));
    assert!(!has_way_again(&all) && !has_way_again(&[LEAST..2 * LEAST]));
    // Not for little, or if only a little is wanted of what the disk would read.
    assert!(!has_way(&[0..LEAST - 1]));
    let rows = |size: u64| (0..100).map(|i| i * 40_000..i * 40_000 + size).collect::<Vec<_>>();
    assert!(!has_way(&rows(100)) && has_way(&rows(30_000)));
    let mut bytes = vec![0; 8 << 20];
    sample.file.read_exact_at(&mut bytes, 0).unwrap();
    assert_eq!(seems_cached(&sample.file, &all), Some(true));
    assert!(!has_way(&all));
}

#[test]
fn samples_are_in_the_ranges() {
    let sample = Sample::new("samples", 4 << 20);
    if !can_forget(&sample) {
        return;
    }
    let mut bytes = [0; 4096];
    let ranges: Vec<Range<u64>> = (0..16).map(|i| i << 18..(i << 18) + 4096).collect();
    for range in &ranges {
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(sample.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        sample.file.read_exact_at(&mut bytes, range.start).unwrap();
    }
    for _ in 0..100 {
        assert_eq!(seems_cached(&sample.file, &ranges), Some(true));
        assert_eq!(seems_cached(&sample.file, &[0..4 << 20]), Some(false));
    }
    assert_eq!(seems_cached(&sample.file, &[]), None);
}

#[test]
fn new_bytes_are_written_once_and_nothing_else() {
    let bytes = |from: u64, count: usize| {
        (from..)
            .take(count)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u8)
    };
    let writes = |is_quick| Writes { is_quick, cost: 0.5 };
    // The last disk is too slow for a page cache that takes no time.
    let impatient = Writes {
        is_quick: true,
        cost: 0.0,
    };
    let known = [None, Some(writes(true)), Some(writes(false)), Some(impatient)];
    for (i, writes) in known.into_iter().enumerate() {
        for (threads, at, length, piece) in [
            (1, 0, 9 << 20, 1 << 19),
            (3, 2880, (9 << 20) + 77, 1237 * 420),
            (2, 5760, 12 << 20, 100),
            (4, 4096, 8 << 20, 9 << 20),
            (2, 2880, 30_000, 4097),
        ] {
            if piece == 100 && i > 0 {
                continue;
            }
            let sample = Sample::new(&format!("new-{i}-{threads}"), at as usize);
            let file = File::options().read(true).write(true).open(&sample.path).unwrap();
            let disk = Disk::known(None);
            if let Some(writes) = writes {
                disk.note_writes(writes);
            }
            let calls = AtomicUsize::new(0);
            let make = |from: usize, out: &mut [u8]| {
                assert!(from.is_multiple_of(piece) && out.len() == piece.min(length - from));
                calls.fetch_add(1, Ordering::Relaxed);
                let new = bytes(at + from as u64, out.len());
                out.iter_mut().zip(new).for_each(|(to, byte)| *to = byte);
            };
            pieces::write_to(disk, Pieces::new(&file, at, length, piece, make), threads).unwrap();
            assert_eq!(calls.into_inner(), length.div_ceil(piece));
            let check = || {
                let written = std::fs::read(&sample.path).unwrap();
                assert_eq!(written.len(), at as usize + length);
                assert!(written[..at as usize] == sample.bytes);
                assert!(written.into_iter().eq(bytes(0, at as usize + length)));
            };
            check();
            // The same from memory.
            file.set_len(at).unwrap();
            let ready: Vec<u8> = bytes(at, length).collect();
            pieces::write_to(disk, Pieces::new(&file, at, length, piece, Ready(&ready)), threads).unwrap();
            check();
        }
    }
}

#[test]
fn writes_that_fail_say_so() {
    let sample = Sample::new("read-only", 0);
    for threads in [1, 4] {
        let failed = write_new(&sample.file, 0, 9 << 20, 1 << 19, threads, |_, _| ());
        assert!(failed.is_err());
        assert!(write_new_bytes(&sample.file, 0, &vec![1; 9 << 20], threads).is_err());
    }
    let file = File::options().write(true).open(&sample.path).unwrap();
    let disk = Disk::known(None);
    disk.note_writes(Writes {
        is_quick: true,
        cost: 0.5,
    });
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let make = |from, _: &mut [u8]| assert!(from < 4 << 20, "on purpose");
        pieces::write_to(disk, Pieces::new(&file, 0, 9 << 20, 1 << 19, make), 2)
    }));
    assert!(panic.is_err());
}
