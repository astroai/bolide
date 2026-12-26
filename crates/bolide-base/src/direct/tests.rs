// A list with a single range is what it looks like here.
#![allow(clippy::single_range_in_vec_init)]

use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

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

    fn way<'a>(&'a self, direct: &'a File) -> Way<'a> {
        Way {
            file: &self.file,
            direct,
            is_far: false,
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

#[test]
fn bytes_are_those_of_the_file() {
    let sample = Sample::new("bytes", (9 << 20) + 1234);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let way = &sample.way(&direct);
    let all = sample.bytes.len() as u64;
    for threads in [1, 3] {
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
    let way = &sample.way(&direct);
    let jobs = |end: u64| (0..end).map(|i| (i, vec![i << 16..(i + 1) << 16])).collect::<Vec<_>>();
    for threads in [1, 4] {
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
        sample.way(&direct).read_each(jobs, threads, work).unwrap();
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
fn what_is_read_twice_comes_from_the_page_cache() {
    let sample = Sample::new("cached", 8 << 20);
    let all = 2880..(8 << 20);
    let has_way = |direct: &Direct| direct.way(&sample.file, std::slice::from_ref(&all)).is_some();
    // It was just written.
    assert_ne!(seems_cached(&sample.file, std::slice::from_ref(&all)), Some(false));
    assert!(!has_way(&Direct::new(all.clone())));
    if !can_forget(&sample) {
        return;
    }
    let direct = Direct::new(all.clone());
    assert!(has_way(&direct));
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(seems_cached(&sample.file, std::slice::from_ref(&all)), Some(false));
    // Neither for the one who has read it, nor for others.
    assert!(!has_way(&direct) && !has_way(&Direct::new(all.clone())));
    let mut bytes = vec![0; 8 << 20];
    sample.file.read_exact_at(&mut bytes, 0).unwrap();
    assert_eq!(seems_cached(&sample.file, std::slice::from_ref(&all)), Some(true));
}

#[test]
fn parts_go_past_the_page_cache_until_they_were_as_much_as_all() {
    let sample = Sample::new("parts", 8 << 20);
    if !can_forget(&sample) {
        return;
    }
    let direct = Direct::new(0..8 << 20);
    let has_way = |direct: &Direct, part: Range<u64>| direct.way(&sample.file, &[part]).is_some();
    assert!(!has_way(&direct, 0..LEAST - 1));
    for i in 0..4 {
        assert!(has_way(&direct, i << 21..(i + 1) << 21));
    }
    assert!(!has_way(&direct, 0..2 << 20));
    // Not if only a little is wanted of what the disk would read.
    let rows = |size: u64| (0..100).map(|i| i * 40_000..i * 40_000 + size).collect::<Vec<_>>();
    let direct = Direct::new(1 << 20..8 << 20);
    assert!(direct.way(&sample.file, &rows(100)).is_none());
    // Somebody else sees that there was one.
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(!has_way(&Direct::new(0..8 << 20), 0..2 << 20));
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
