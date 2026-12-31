//! Files that another program writes with one long call. This is a process of its own, because another test sets the
//! clock.
//!
//! macOS does not tell that such a call is under way. It gives a file its new times when the call ends, and until then
//! nobody notices anything there.
#![cfg(any(target_os = "linux", windows))]
#![allow(unsafe_code)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};
use std::{fs, thread};

use bolide_base::steady::{steady, watch};
use bolide_base::system::FileExt;
use bolide_base::{File, Result, Source};

const SIZE: usize = 1 << 25;

/// A file of some bytes that nobody has just made, and a second one that can write to it.
fn file_of(name: &str, bytes: &[u8]) -> (PathBuf, fs::File) {
    let path = std::env::temp_dir().join(format!("bolide-{name}-{}", std::process::id()));
    fs::write(&path, bytes).unwrap();
    thread::sleep(Duration::from_millis(60) + Duration::from_nanos(10) * bytes.len() as u32);
    let other = fs::File::options().write(true).open(&path).unwrap();
    (path, other)
}

/// The first and the last byte.
fn ends_of(file: &File) -> Result<[u8; 2]> {
    let (mut first, mut last) = ([0], [0]);
    file.read_at(&mut first, 0)?;
    file.read_at(&mut last, file.size() - 1)?;
    Ok([first[0], last[0]])
}

fn ends(file: &File) -> Result<[u8; 2]> {
    let ends = ends_of(file)?;
    file.check().map(|()| ends)
}

/// Whoever looks at the first and the last bytes of a file twice while a long write is between them, gets the same
/// wrong result twice.
#[test]
fn a_long_write_between_two_reads_is_noticed() {
    let (path, other) = file_of("many-long-writes", &vec![0; SIZE]);
    let open = File::open(&path).unwrap();
    let (is_done, mut answers, mut wrong) = (AtomicBool::new(false), 0, 0);
    thread::scope(|scope| {
        scope.spawn(|| {
            for i in (1..=250).cycle() {
                if is_done.load(Relaxed) {
                    break;
                }
                other.write_all_at(&vec![i; SIZE], 0).unwrap();
                thread::sleep(Duration::from_millis(30));
            }
        });
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(if answers > 5 { 700 } else { 30_000 }) {
            // One of them opens the file each time, and the other one has a file that stays open.
            let made = [
                steady(|| ends(&File::open(&path)?)),
                steady(|| watch(&[open.file()], || ends_of(&open))),
            ];
            for [first, last] in made.into_iter().flatten() {
                (answers, wrong) = (answers + 1, wrong + usize::from(first != last));
            }
        }
        is_done.store(true, Relaxed);
    });
    fs::remove_file(path).unwrap();
    assert!(answers > 5 && wrong == 0, "{wrong} of {answers}");
}

/// If one write follows the other, they and the reads of somebody else wait for each other. Then many tries in a row
/// can see the same half of a write, and nothing but a moment of rest tells what is right.
#[test]
fn writes_without_a_pause_give_nothing_mixed() {
    const SMALL: usize = 400_000;
    let (path, other) = file_of("writes-without-a-pause", &vec![0; SMALL]);
    let open = File::open(&path).unwrap();
    let parts_of = |file: &File| -> Result<Vec<u8>> {
        let mut parts = vec![0; 16];
        for (i, part) in parts.chunks_mut(1).enumerate() {
            file.read_at(part, (i * (SMALL / 16)) as u64)?;
        }
        Ok(parts)
    };
    let (is_done, mut answers, mut mixed) = (AtomicBool::new(false), 0, 0);
    thread::scope(|scope| {
        scope.spawn(|| {
            let versions = [vec![1; SMALL], vec![2; SMALL]];
            while !is_done.load(Relaxed) {
                let start = Instant::now();
                while start.elapsed() < Duration::from_millis(60) {
                    versions
                        .iter()
                        .for_each(|version| other.write_all_at(version, 0).unwrap());
                }
                thread::sleep(Duration::from_millis(5));
            }
        });
        // On a server, one answer can take a second.
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(if answers > 5 { 2 } else { 30 }) {
            let opened = steady(|| {
                let file = File::open(&path)?;
                let parts = parts_of(&file)?;
                file.check().map(|()| parts)
            });
            let watched = steady(|| watch(&[open.file()], || parts_of(&open)));
            for parts in [opened, watched].into_iter().flatten() {
                (answers, mixed) = (
                    answers + 1,
                    mixed + usize::from(parts.iter().any(|&part| part != parts[0])),
                );
            }
        }
        is_done.store(true, Relaxed);
    });
    // Where the file is on a server, a pause of 5 ms can be shorter than one read. Then it is right to give up.
    let least = if open.is_far() { 0 } else { 6 };
    fs::remove_file(path).unwrap();
    assert!(answers >= least && mixed == 0, "{mixed} of {answers}");
}

/// Memory whose last page comes when somebody says so. Until then, the system waits for it in a call that writes from
/// there, as it would for a slow disk.
#[cfg(target_os = "linux")]
mod slow {
    use std::ffi::c_void;
    use std::io;
    use std::ptr::null_mut;

    #[repr(C)]
    struct Api {
        api: u64,
        features: u64,
        calls: u64,
    }

    #[repr(C)]
    struct Register {
        start: u64,
        length: u64,
        mode: u64,
        calls: u64,
    }

    #[repr(C)]
    struct Copy {
        to: u64,
        from: u64,
        length: u64,
        mode: u64,
        done: i64,
    }

    const API: u64 = 0xaa;
    const MISSING: u64 = 1;
    const SET_API: u64 = 0xc018_aa3f;
    const REGISTER: u64 = 0xc020_aa00;
    const COPY: u64 = 0xc028_aa03;

    pub struct Memory {
        start: *mut u8,
        size: usize,
        page: usize,
        faults: i32,
    }

    // SAFETY: all threads can use the memory and the file.
    unsafe impl Sync for Memory {}

    /// Ask something of the file for missing pages.
    fn ask<T>(faults: i32, question: u64, about: &mut T) -> io::Result<()> {
        // SAFETY: each question comes with the struct that belongs to it.
        let failed = unsafe { libc::ioctl(faults, question as _, (about as *mut T).cast::<c_void>()) } != 0;
        if failed {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    impl Memory {
        /// So many bytes with this value, or an error if this process has no right to do this.
        pub fn new(size: usize, value: u8) -> io::Result<Memory> {
            // SAFETY: this makes a file and changes nothing else.
            let (faults, page) = unsafe {
                let faults = libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC);
                (faults as i32, libc::sysconf(libc::_SC_PAGESIZE) as usize)
            };
            if faults < 0 {
                return Err(io::Error::last_os_error());
            }
            let (features, calls) = (0, 0);
            ask(
                faults,
                SET_API,
                &mut Api {
                    api: API,
                    features,
                    calls,
                },
            )?;
            let (access, kind) = (
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            );
            // SAFETY: the new memory belongs to nobody else, and this fills all but its last page.
            let start = unsafe {
                let start = libc::mmap(null_mut(), size, access, kind, -1, 0);
                assert_ne!(start, libc::MAP_FAILED);
                libc::madvise(start, size, libc::MADV_NOHUGEPAGE);
                start.cast::<u8>().write_bytes(value, size - page);
                start.cast::<u8>()
            };
            let mut last = Register {
                start: (start as usize + size - page) as u64,
                length: page as u64,
                mode: MISSING,
                calls,
            };
            ask(faults, REGISTER, &mut last)?;
            Ok(Memory {
                start,
                size,
                page,
                faults,
            })
        }

        pub fn bytes(&self) -> &[u8] {
            // SAFETY: all of it is there, or comes when somebody reads it.
            unsafe { std::slice::from_raw_parts(self.start, self.size) }
        }

        /// Let the last page come.
        pub fn finish(&self) {
            let last = vec![self.bytes()[0]; self.page];
            let mut copy = Copy {
                to: (self.start as usize + self.size - self.page) as u64,
                from: last.as_ptr() as u64,
                length: self.page as u64,
                mode: 0,
                done: 0,
            };
            ask(self.faults, COPY, &mut copy).unwrap();
        }
    }

    impl Drop for Memory {
        fn drop(&mut self) {
            // SAFETY: nobody can have the memory or the file any more.
            unsafe {
                libc::munmap(self.start.cast(), self.size);
                libc::close(self.faults);
            }
        }
    }
}

/// The disk is so slow that the last change of the file is long ago when somebody opens it. The write is not complete
/// even so, and whoever opens the file waits for it.
#[cfg(target_os = "linux")]
#[test]
fn a_write_that_is_held_up_is_complete_before_somebody_reads() {
    if bolide_base::file::is_folder_far(&std::env::temp_dir()) {
        return; // Each read of a file from a server waits itself for such a write.
    }
    let size = SIZE / 4;
    let memory = match slow::Memory::new(size, 9) {
        Ok(memory) => memory,
        Err(error) => return eprintln!("this system does not wait for such memory: {error}"),
    };
    let (path, other) = file_of("slow-write", &vec![4; size]);
    let open = File::open(&path).unwrap();
    assert_eq!(ends(&open).unwrap(), [4, 4]);
    thread::scope(|scope| {
        let writer = scope.spawn(|| other.write_all_at(memory.bytes(), 0));
        // The write is under way as soon as the file begins with other bytes.
        let start = Instant::now();
        while open.read_range(0..1).unwrap() == [4] {
            assert!(start.elapsed() < Duration::from_secs(20));
            thread::sleep(Duration::from_millis(1));
        }
        thread::sleep(Duration::from_millis(100));
        assert_eq!(open.read_range(size as u64 - 1..size as u64).unwrap(), [4]);
        let readers = [
            scope.spawn(|| steady(|| ends(&File::open(&path)?))),
            scope.spawn(|| steady(|| watch(&[open.file()], || ends_of(&open)))),
        ];
        thread::sleep(Duration::from_millis(100));
        let has_waited = !writer.is_finished() && readers.iter().all(|reader| !reader.is_finished());
        memory.finish();
        writer.join().unwrap().unwrap();
        for reader in readers {
            assert_eq!(reader.join().unwrap().unwrap(), [9, 9]);
        }
        assert!(has_waited);
    });
    fs::remove_file(path).unwrap();
}
