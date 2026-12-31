// A list with a single range is what it looks like here.
#![allow(clippy::single_range_in_vec_init)]

use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::pace::{
    Counts::{All, Waits},
    Reading, Writes, read_through_everything,
};
use super::pieces::{Pieces, Ready};
use super::*;
use crate::lock::{Lock, tests::holds_in_a_child};
use crate::memory::tests::{ALONE, leave_only};
use crate::{Array, DType, Error, memory};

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

    fn way<'a>(&'a self, direct: &'a File, known: Known) -> Way<'a> {
        Way {
            file: &self.file,
            direct,
            disk: Disk::known(known.0, known.1),
            is_far: is_far(&self.file),
            is_sure: false,
            is_usual: false,
            stays: Some(0),
        }
    }

    fn file_to_write(&self) -> File {
        File::options().write(true).open(&self.path).unwrap()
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

/// How many nanoseconds a byte takes that comes through the page cache, and what one costs that comes past it.
type Known = (Option<f64>, Option<f64>);

/// A disk that keeps up.
const QUICK: Known = (Some(f64::INFINITY), Some(0.0));
/// The others are unknown, slow, and one that is tried, but nobody may wait for it.
const ALL: [Known; 4] = [QUICK, (None, None), (Some(1.0), Some(f64::INFINITY)), (Some(0.0), None)];

#[test]
fn bytes_are_those_of_the_file() {
    let _alone = ALONE.lock();
    let sample = Sample::new("bytes", (9 << 20) + 1234);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let all = sample.bytes.len() as u64;
    for (threads, known) in [0, 1, 3].into_iter().flat_map(|n| ALL.map(|known| (n, known))) {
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
            let way = sample.way(&direct, known);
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
        let way = sample.way(&direct, known);
        way.read_each(jobs, threads, work).unwrap();
        assert_eq!(done.into_inner(), 117);
    }
}

/// `BOLIDE_FUZZ=1000 cargo test --release` tries more files than usual.
#[test]
fn any_ranges_are_those_of_the_file() {
    let _alone = ALONE.lock();
    let files = std::env::var("BOLIDE_FUZZ").map_or(3, |count| count.parse().unwrap());
    let mut state = 1_u64;
    let mut below = move |end: u64| {
        state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        (state >> 33) % end.max(1)
    };
    for case in 0..files * 10 {
        let sample = Sample::new("any", 100_000 + below(4_000_000) as usize);
        let Some(direct) = system::open(&sample.file) else {
            return;
        };
        let size = sample.bytes.len() as u64;
        let (gap, long) = (1 << below(20), 1 << below(21));
        let (mut jobs, mut at) = (Vec::new(), below(size));
        while at < size && jobs.len() < 40 {
            let count = below(6);
            let mut range = || {
                let start = size.min(at + below(gap));
                at = size.min(start + below(long));
                start..at
            };
            let ranges: Vec<_> = (0..count).map(|_| range()).collect();
            jobs.push((jobs.len(), ranges));
        }
        // Some of the files are shorter than they were.
        let end = if case % 4 == 3 { below(size) } else { size };
        sample.file_to_write().set_len(end).unwrap();
        let way = Way {
            is_far: case % 3 == 0 || is_far(&sample.file),
            ..sample.way(&direct, ALL[case % ALL.len()])
        };
        let (all, seen) = (jobs.clone(), AtomicUsize::new(0));
        let done = way.read_each(jobs, below(5) as usize, |i, loaded| {
            seen.fetch_add(1, Ordering::Relaxed);
            assert_eq!(loaded.len(), all[i].1.len());
            for (loaded, range) in loaded.iter().zip(&all[i].1) {
                assert_eq!(loaded.range(), range);
                assert!(loaded.bytes() == &sample.bytes[range.start as usize..range.end as usize]);
            }
            Ok::<_, Error>(())
        });
        let mut cut = all
            .iter()
            .flat_map(|(_, ranges)| ranges)
            .filter(|range| range.end > end);
        match done {
            Ok(()) => assert!(
                cut.all(Range::is_empty) && seen.into_inner() == all.len(),
                "case {case}"
            ),
            Err(error) => assert!(cut.next().is_some(), "case {case}: {error}"),
        }
    }
}

#[test]
fn memory_for_reads_waits_as_long_as_all_other() {
    let _alone = ALONE.lock();
    let sample = Sample::new("rooms", 3 << 20);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let read = || {
        let mut out = vec![0; 3 << 20];
        let way = sample.way(&direct, QUICK);
        way.read_into(0, &mut out, 1, |_| ()).unwrap();
        assert!(out == sample.bytes);
    };
    read();
    assert!(!has_no_rooms());
    memory::clear();
    // Other tests can read meanwhile, but nothing waits after this.
    memory::keep(0);
    read();
    assert!(has_no_rooms());
    memory::keep(256 << 20);
}

#[test]
fn a_child_does_not_read_into_memory_of_its_parent() {
    let _alone = ALONE.lock();
    let sample = Sample::new("inherited", 3 << 20);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let way = sample.way(&direct, QUICK);
    let read = || {
        let loaded = Lock::new(Vec::new());
        let work = |(), new| {
            *loaded.lock() = new;
            Ok::<_, Error>(())
        };
        way.read_each(vec![((), vec![5..(1 << 20) + 5])], 1, work).unwrap();
        std::mem::take(&mut *loaded.lock())
    };
    let loaded = read();
    assert!(holds_in_a_child(|| {
        drop(loaded);
        read()[0].bytes() == &sample.bytes[5..(1 << 20) + 5]
    }));
}

/// Such a range at the beginning of a page needs no byte of the file, and once nobody ever said that it is there.
#[test]
fn a_range_without_bytes_is_there_at_once() {
    let sample = Sample::new("nothing", 8 << 20);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    for (threads, known) in [1, 3].into_iter().flat_map(|n| ALL.map(|known| (n, known))) {
        let ranges = [
            0..0,
            0..2 << 20,
            4 << 20..4 << 20,
            (6 << 20) + 5..(6 << 20) + 5,
            8 << 20..8 << 20,
        ];
        let jobs = ranges.into_iter().map(|range| (range.clone(), vec![range])).collect();
        let done = AtomicUsize::new(0);
        let work = |range: Range<u64>, loaded: Vec<Loaded>| {
            assert_eq!(
                loaded[0].bytes(),
                &sample.bytes[range.start as usize..range.end as usize]
            );
            done.fetch_add(1, Ordering::Relaxed);
            Ok::<_, Error>(())
        };
        sample.way(&direct, known).read_each(jobs, threads, work).unwrap();
        assert_eq!(done.into_inner(), 5);
    }
}

#[test]
fn errors_and_panics_leave_nothing_behind() {
    let sample = Sample::new("errors", 6 << 20);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let jobs = |end: u64| (0..end).map(|i| (i, vec![i << 16..(i + 1) << 16])).collect::<Vec<_>>();
    for (threads, known) in [1, 4].into_iter().flat_map(|n| ALL.map(|known| (n, known))) {
        let way = sample.way(&direct, known);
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

/// CephFS gives them for a read past the page cache, and says that it has read everything.
#[test]
fn zeros_behind_the_end_of_a_file_are_not_from_there() {
    let (sample, longer) = (Sample::new("short", 3 << 20), Sample::new("longer", 6 << 20));
    let Some(direct) = system::open(&longer.file) else {
        return;
    };
    for threads in [1, 3] {
        let way = Way {
            is_far: true,
            is_sure: true,
            ..sample.way(&direct, QUICK)
        };
        let mut out = Array::for_bytes_at(0, DType::UInt8, &[6 << 20]).unwrap();
        let errors = [
            way.read_into(0, out.bytes_mut(), threads, |_| ()),
            way.read_each(vec![((), vec![5..6 << 20])], threads, |(), _| Ok(())),
        ];
        for error in errors {
            // Which one of the reads behind the end comes back first is up to the disk.
            let text = error.unwrap_err().text().to_string();
            let byte = text.split_once("reading byte ").unwrap().1;
            let byte: u64 = byte
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap()
                .parse()
                .unwrap();
            assert!((3 << 20..6 << 20).contains(&byte), "{text}");
        }
        way.read_into(0, &mut out.bytes_mut()[..3 << 20], threads, |_| ())
            .unwrap();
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
        let way = sample.way(&direct, QUICK);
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
fn only_cold_ranges_have_a_way_and_only_if_the_disk_keeps_up() {
    let _alone = ALONE.lock();
    const MANY: u64 = 1_000_000_000;
    let sample = Sample::new("cached", 8 << 20);
    let direct = Direct::new(0..8 << 20);
    let has_way_again = |ranges: &[Range<u64>]| direct.way(&sample.file, ranges).is_some();
    let has_way = |ranges: &[Range<u64>]| {
        forget();
        has_way_again(ranges)
    };
    let all = [0..8 << 20];
    // It was just written.
    assert_ne!(seems_cached(&sample.file, &all), Some(false));
    assert!(!has_way(&all));
    if !can_forget(&sample) || is_far(&sample.file) {
        return;
    }
    // Nobody knows the disk yet.
    assert!(has_way(&all));
    let disk = Disk::on(sample.file.metadata().unwrap().dev());
    let is_like = |usual: f64, past: [f64; 2]| {
        disk.forget();
        let took = Duration::from_nanos((usual * MANY as f64) as u64);
        disk.note_usual(MANY, took, took, Duration::ZERO);
        for (counts, past) in [All, Waits].into_iter().zip(past) {
            disk.note_past(counts, MANY, past * MANY as f64, 1.0);
        }
    };
    let is_usual_into = |range: &Range<u64>| {
        forget();
        direct.way_into(&sample.file, range).map(|way| way.is_usual())
    };
    let has_way_into = |range: &Range<u64>| is_usual_into(range) == Some(false);
    is_like(0.4, [0.29, 0.29]);
    assert!(!has_way(&all) && !has_way_into(&all[0]));
    // A long range has a way of its own through the page cache.
    assert_eq!([&all[0], &(1..8 << 20)].map(is_usual_into), [Some(true), None]);
    is_like(0.4, [0.29, 0.27]);
    assert!(has_way(&all) && !has_way_into(&all[0]));
    is_like(0.4, [0.27, 0.27]);
    assert!(has_way(&all) && has_way_into(&all[0]) && has_way(&[LEAST..2 * LEAST]));
    // Each time that somebody comes again counts.
    assert!(has_way(&all));
    let stays = || direct.way(&sample.file, &all).and_then(|way| way.stays);
    assert_eq!([stays(), stays()], [Some(1), Some(2)]);
    // Not for little, or if only a little is wanted of what the disk would read.
    let rows = |size: u64| (0..100).map(|i| i * 40_000..i * 40_000 + size).collect::<Vec<_>>();
    assert!(!has_way(&[0..LEAST - 1]) && !has_way(&rows(100)));
    assert!(!has_way(&rows(5_000)) && has_way(&rows(12_000)));
    // What does not stay there anyway may take a little longer.
    let is_new = |ranges: &[Range<u64>]| {
        forget();
        read_through_everything();
        has_way_again(ranges)
    };
    is_like(0.4, [0.49, 0.49]);
    assert!(!has_way(&all));
    assert!(is_new(&rows(12_000)) && is_new(&[LEAST..3 * LEAST]));
    // But the same again can stay.
    assert!(!has_way_again(&[LEAST..3 * LEAST]));
    // Such a read leaves nothing in the page cache.
    forget();
    read_through_everything();
    let mut out = Array::for_bytes_at(0, DType::UInt8, &[8 << 20]).unwrap();
    let way = direct.way(&sample.file, &all).unwrap();
    way.read_into(0, out.bytes_mut(), 1, |_| ()).unwrap();
    assert!(out.bytes() == sample.bytes);
    assert_eq!(seems_cached(&sample.file, &all), Some(false));
    is_like(0.4, [0.51, 0.51]);
    assert!(!is_new(&all));
    is_like(0.4, [0.0, 0.0]);
    let mut bytes = vec![0; 8 << 20];
    sample.file.read_exact_at(&mut bytes, 0).unwrap();
    assert_eq!(seems_cached(&sample.file, &all), Some(true));
    assert!(!has_way(&all));
    forget();
}

#[test]
fn pages_are_found_in_any_way() {
    let _alone = ALONE.lock();
    let sample = Sample::new("resident", 4 << 20);
    if !can_forget(&sample) {
        return;
    }
    let ways = |at| [is_cached(&sample.file, at), system::is_resident(&sample.file, at)];
    assert_eq!(ways(3 << 20), [Some(false); 2]);
    // SAFETY: this only gives advice about a file that is open.
    unsafe { libc::posix_fadvise(sample.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
    sample.file.read_exact_at(&mut [0; 9], (3 << 20) + 5000).unwrap();
    assert_eq!(ways((3 << 20) + 8191), [Some(true); 2]);
    assert_eq!(ways((3 << 20) + 8192 + 4096), [Some(false); 2]);
}

#[test]
fn from_afar_only_the_first_one_comes_past_the_page_cache() {
    let _alone = ALONE.lock();
    let sample = Sample::new("afar", (10 << 20) + 77);
    if !can_forget(&sample) {
        return;
    }
    let (direct, all) = (Direct::new(0..10 << 20), [2880..sample.bytes.len() as u64]);
    let id = sample.file.metadata().unwrap().ino();
    let way = || direct.way_from([1, id], true, All, &sample.file, &all);
    // Only for very long ranges from servers that have shown what they can do.
    let long = LONG_FROM_AFAR;
    let is_better = [
        (Kind::Ceph, All, long),
        (Kind::Ceph, All, long - 1),
        (Kind::Ceph, Waits, long),
        (Kind::Other, All, long),
    ];
    let is_better = is_better.map(|(kind, counts, bytes)| is_better_from_afar(kind, counts, bytes));
    assert_eq!(is_better, [true, false, false, false]);
    forget();
    let mut out = Array::for_bytes_at(2880, DType::UInt8, &[sample.bytes.len() - 2880]).unwrap();
    let mut read = |way: Way, threads| {
        assert!(way.is_far && way.is_sure && !way.stays());
        out.bytes_mut().fill(0);
        way.read_into(2880, out.bytes_mut(), threads, |_| ()).unwrap();
        assert!(out.bytes() == &sample.bytes[2880..]);
    };
    // However slow the disk is, the first one comes past the page cache, and the same process comes through it later.
    Disk::on(1).note_past(All, 1 << 30, 1e12, 0.0);
    read(way().unwrap(), 1);
    assert!([0, 1].iter().all(|_| way().is_none()));
    // Another process sees what the first one has left there.
    forget();
    if !is_far(&sample.file) {
        // A real server gives much more for a page.
        assert_eq!(seems_cached(&sample.file, &all), Some(false));
    }
    assert!(way().is_none());
    // Whoever has read more than the memory can hold does not look for it.
    read_through_everything();
    read(way().unwrap(), 3);
    // Without that page, somebody is the first one again.
    forget();
    sample.forget();
    read(way().unwrap(), 2);
    forget();
}

#[test]
fn a_long_range_can_come_with_hints_or_without() {
    let _alone = ALONE.lock();
    let sample = Sample::new("alone", (26 << 20) + 1234);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let size = sample.bytes.len();
    let mut room = vec![0; size + 64];
    for (start, threads) in [(0, 1), (2880, 3), (4096 + 512, 2)] {
        for reading in [Reading::WithHints, Reading::Alone, Reading::Try] {
            sample.forget();
            let mut way = sample.way(&direct, (Some(1.0), Some(f64::INFINITY)));
            // This is for the disks of this machine.
            (way.is_usual, way.is_far) = (true, false);
            let shown = || Some([1.0, 0.5]);
            match reading {
                Reading::WithHints => way.disk.note_alone(false, shown),
                Reading::Alone => way.disk.note_alone(true, shown),
                Reading::Try => (),
            }
            assert_eq!(way.disk.reading(LONG), reading);
            // The memory does not have to fit, and every part comes once.
            let out = &mut room[start % 7..][..size - start];
            out.fill(0);
            let turn = |part: &mut [u8]| part.iter_mut().for_each(|byte| *byte = !*byte);
            way.read_into(start as u64, out, threads, turn).unwrap();
            assert!(out.iter().zip(&sample.bytes[start..]).all(|(out, byte)| *out == !byte));
            assert!(way.disk.has_tried());
            assert_ne!(seems_cached(&sample.file, &[0..size as u64]), Some(false));
            // The same for pieces that need room.
            let piece = 4 << 20;
            let jobs = (start..size)
                .step_by(piece)
                .map(|at| (at, vec![at as u64..size.min(at + piece) as u64]));
            let count = AtomicUsize::new(0);
            let look = |at: usize, loaded: Vec<Loaded>| {
                assert!(loaded[0].bytes() == &sample.bytes[at..size.min(at + piece)]);
                count.fetch_add(1, Ordering::Relaxed);
                Ok::<_, Error>(())
            };
            way.read_each(jobs.collect(), threads, look).unwrap();
            assert_eq!(count.into_inner(), (size - start).div_ceil(piece));
        }
    }
    let end = size as u64;
    let mut way = sample.way(&direct, (Some(1.0), Some(f64::INFINITY)));
    way.is_usual = true;
    assert!(
        way.read_into(end - (20 << 20), &mut room[..21 << 20], 2, |_| ())
            .is_err()
    );
}

#[test]
fn no_part_begins_or_ends_within_a_number() {
    let _alone = ALONE.lock();
    let sample = Sample::new("numbers", (9 << 20) + 1234);
    let Some(direct) = system::open(&sample.file) else {
        return;
    };
    let mut room = vec![0; sample.bytes.len() + 8];
    // Files of other formats have their numbers anywhere, and no number has more than 64 bytes.
    for (start, is_usual) in [1, 100, 2049, 2880, 4096, (1 << 20) - 8]
        .into_iter()
        .flat_map(|at| [(at, false), (at, true)])
    {
        for reading in [Reading::WithHints, Reading::Alone] {
            let mut way = sample.way(&direct, QUICK);
            way.is_usual = is_usual;
            way.disk.note_alone(reading == Reading::Alone, || Some([1.0, 0.5]));
            let size = (sample.bytes.len() - start) / 8 * 8;
            let out = &mut room[..size];
            let first = out.as_ptr().addr();
            let turn = |part: &mut [u8]| {
                let place = part.as_ptr().addr() - first;
                assert!(place.is_multiple_of(ALIGNED), "a part begins at {place}");
                part.as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .for_each(|number| number.reverse());
            };
            way.read_into(start as u64, out, 2, turn).unwrap();
            let numbers = sample.bytes[start..][..size].as_chunks::<8>().0;
            let wrong = out
                .as_chunks::<8>()
                .0
                .iter()
                .zip(numbers)
                .filter(|(new, old)| !new.iter().eq(old.iter().rev()));
            assert_eq!(wrong.count(), 0, "from {start}, {is_usual} {reading:?}");
        }
    }
}

#[test]
fn what_comes_often_goes_through_the_page_cache() {
    let _alone = ALONE.lock();
    let sample = Sample::new("often", 12 << 20);
    let Some(direct) = system::open(&sample.file).filter(|_| can_forget(&sample)) else {
        return;
    };
    let all = [0..12 << 20];
    let mut out = Array::for_bytes_at(0, DType::UInt8, &[12 << 20]).unwrap();
    // Three of them together lose nearly as much time as it takes to bring the bytes to the page cache.
    for (times, is_there) in [(3, false), (4, true)] {
        let mut way = sample.way(&direct, (Some(1e9), Some(3e8)));
        way.is_sure = true;
        way.stays = Some(times);
        way.read_into(0, out.bytes_mut(), 1, |_| ()).unwrap();
        assert!(out.bytes() == sample.bytes);
        assert_eq!(seems_cached(&sample.file, &all), Some(is_there), "{times}");
    }
}

#[test]
fn only_what_comes_from_a_disk_shows_how_quick_it_is() {
    let _alone = ALONE.lock();
    let sample = Sample::new("left", 14 << 20);
    let Some(direct) = system::open(&sample.file).filter(|_| can_forget(&sample)) else {
        return;
    };
    // Another process has left this in the page cache. Some systems bring many megabytes more than somebody reads,
    // unless they know that nobody wants them.
    let other = File::open(&sample.path).unwrap();
    for file in [&other, &sample.file] {
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
    }
    other.read_exact_at(&mut vec![0; 4 << 20], 0).unwrap();
    let mut out = Array::for_bytes_at(0, DType::UInt8, &[14 << 20]).unwrap();
    let mut way = sample.way(&direct, (None, None));
    way.is_sure = true;
    way.read_into(0, out.bytes_mut(), 1, |_| ()).unwrap();
    assert!(out.bytes() == sample.bytes && way.disk.usual().is_some());
    // So the next bytes came through it as well, and all others past it.
    assert_eq!(
        [7, 12].map(|at| is_cached(&sample.file, at << 20)),
        [true, false].map(Some)
    );
}

#[test]
fn what_was_tried_is_in_memory_afterwards() {
    let _alone = ALONE.lock();
    let sample = Sample::new("tried", 12 << 20);
    let Some(direct) = system::open(&sample.file).filter(|_| can_forget(&sample)) else {
        return;
    };
    // This is too little to know the first disk, and a byte of the other one may cost nothing.
    for (usual, size) in [(f64::INFINITY, 6 << 20), (0.0, 12 << 20)] {
        sample.forget();
        let mut out = Array::for_bytes_at(0, DType::UInt8, &[size]).unwrap();
        let way = sample.way(&direct, (Some(usual), None));
        way.read_into(0, out.bytes_mut(), 2, |_| ()).unwrap();
        assert!(out.bytes() == &sample.bytes[..size]);
        let start = Instant::now();
        while seems_cached(&sample.file, &[0..size as u64]) != Some(true) {
            let is_missing = |at: &usize| is_cached(&sample.file, *at as u64) != Some(true);
            let missing = || (0..size).step_by(PAGE).filter(is_missing).count();
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "{} pages are missing",
                missing()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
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
            (3, 0, 9 << 20, 1 << 63),
            (2, 2880, 30_000, 4097),
        ] {
            if piece == 100 && i > 0 {
                continue;
            }
            let sample = Sample::new(&format!("new-{i}-{threads}"), at as usize);
            let file = File::options().read(true).write(true).open(&sample.path).unwrap();
            let disk = Disk::known(None, None);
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

/// The way past the page cache needs memory of its own, and the ordinary one does not.
#[test]
fn a_write_without_memory_goes_the_ordinary_way() {
    let _alone = ALONE.lock();
    memory::clear();
    let sample = Sample::new("no-room", 0);
    let file = sample.file_to_write();
    let bytes: Vec<u8> = (0..9 << 20).map(|i: u32| (i >> 7) as u8).collect();
    for writes in [
        None,
        Some(Writes {
            is_quick: true,
            cost: 0.5,
        }),
    ] {
        assert!(holds_in_a_child(|| {
            let disk = Disk::known(None, None);
            if let Some(writes) = writes {
                disk.note_writes(writes);
            }
            let pieces = Pieces::new(&file, 0, bytes.len(), 1 << 20, Ready(&bytes));
            leave_only(1 << 20) && pieces::write_to(disk, pieces, 1).is_ok()
        }));
        assert!(std::fs::read(&sample.path).unwrap() == bytes);
        file.set_len(0).unwrap();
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
    let disk = Disk::known(None, None);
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
