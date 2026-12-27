//! Whether the times of a file say everything about its changes.

use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;

use crate::lock::Lock;
use crate::{Version, files};

/// How old the last change has to be. File systems count time in steps, some of them of 2 s, and a second change
/// within one step looks like none.
const SETTLED_NS: i64 = 3_000_000_000;
/// The clock went back if it lost more than this. To adjust it slowly takes far less.
const LOST_NS: i64 = 1_000_000_000;

/// The clock for the times of files goes on in steps, and these are not longer. Some file systems only have whole seconds.
const STEP_NS: i64 = 10_000_000;
const SECOND_NS: i64 = 1_000_000_000;
/// One call can write so many bytes, and that takes about a nanosecond for each.
const MOST_AT_ONCE: u64 = 1 << 31;
/// To make a file takes no longer than this, and so much more for each byte.
const NEW_NS: i128 = 50_000_000;
const NEW_NS_EACH: i128 = 10;

/// What a test adds to the time.
#[cfg(test)]
pub(crate) static SKEW: AtomicI64 = AtomicI64::new(0);

/// What a clock of the system says, in ns.
fn read(clock: libc::clockid_t) -> Option<i64> {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the struct is there to be filled.
    let failed = unsafe { libc::clock_gettime(clock, &mut time) } != 0;
    (!failed).then_some(time.tv_sec * 1_000_000_000 + time.tv_nsec)
}

/// For how long processors have worked for this thread. Without such a clock, it always seems to wait.
pub(crate) fn busy() -> Duration {
    Duration::from_nanos(read(libc::CLOCK_THREAD_CPUTIME_ID).unwrap_or(0) as u64)
}

/// The time in ns since 1970, or None from the moment on when the clock of the system was seen to go back. Then a
/// second change could have an earlier time than the first one.
pub(crate) fn now() -> Option<i64> {
    static AHEAD: AtomicI64 = AtomicI64::new(i64::MIN);
    static WENT_BACK: AtomicBool = AtomicBool::new(false);
    // Nobody can set the second clock. On Linux, only this one goes on while a machine sleeps.
    #[cfg(target_os = "linux")]
    const STEADY: libc::clockid_t = libc::CLOCK_BOOTTIME;
    #[cfg(not(target_os = "linux"))]
    const STEADY: libc::clockid_t = libc::CLOCK_MONOTONIC;
    let (time, steady) = (read(libc::CLOCK_REALTIME)?, read(STEADY)?);
    let ahead = time - steady;
    let before = AHEAD.fetch_max(ahead, Ordering::Relaxed);
    if before != i64::MIN && ahead < before - LOST_NS {
        WENT_BACK.store(true, Ordering::Relaxed);
    }
    #[cfg(test)]
    let time = time + SKEW.load(Ordering::Relaxed);
    (!WENT_BACK.load(Ordering::Relaxed)).then_some(time)
}

/// Whether every change after `now` will give the file another version than this one.
pub(crate) fn is_settled(version: &Version, now: Option<i64>, file: &File) -> bool {
    static DEVICES: Lock<Vec<(u64, bool)>> = Lock::new(Vec::new());
    let last = version.changed_ns.max(version.modified_ns);
    if now.is_none_or(|now| now.saturating_sub(last) < SETTLED_NS) {
        return false;
    }
    let known = DEVICES
        .lock()
        .iter()
        .find(|(device, _)| *device == version.device)
        .copied();
    if let Some((_, is_exact)) = known {
        return is_exact;
    }
    // Once for each device, because a cluster can take long to answer.
    let is_exact = has_exact_times(file);
    DEVICES.lock().push((version.device, is_exact));
    is_exact
}

/// Whether another program could still be at work on the file, because its last change came just before somebody has opened
/// it. A program can write much of a file with one call, and the file gets the time when that begins. Another change in the
/// same step of the clock has the same time, too. `now` is from the moment before the file was opened.
///
/// This is about the clock of this machine, and so not about files on others. For nearly all files, it takes no time.
pub(crate) fn is_young(version: &Version, now: Option<i64>, file: &File) -> bool {
    let last = version.changed_ns;
    let step = if last % SECOND_NS == 0 { SECOND_NS } else { STEP_NS };
    let writing = version.size.min(MOST_AT_ONCE) as i64;
    let is_close = |now: i64| (-STEP_NS..=step + writing).contains(&now.saturating_sub(last));
    now.is_some_and(is_close) && !files::is_ours(version) && !is_new(version, file)
}

/// Whether somebody has made this file just before its last change. Then it has most likely been written once and from the
/// beginning to the end, and to see that before the end, its size is enough.
fn is_new(version: &Version, file: &File) -> bool {
    let made = file.metadata().and_then(|about| about.created()).ok();
    let made = made.and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok());
    made.is_some_and(|made| {
        let took = i128::from(version.changed_ns) - made.as_nanos() as i128;
        took < NEW_NS + NEW_NS_EACH * i128::from(version.size)
    })
}

/// Programs that serve files with FUSE may not know the time of the last change, and FAT has none.
fn has_exact_times(file: &File) -> bool {
    use std::os::fd::AsRawFd;
    // SAFETY: zeros are a valid value of this struct.
    let mut about: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: the file is open, and the struct is there to be filled.
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut about) } != 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        const FUSE: i64 = 0x6573_5546;
        const FAT: i64 = 0x4d44;
        const EXFAT: i64 = 0x2011_bab0;
        ![FUSE, FAT, EXFAT].contains(&(about.f_type as i64))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let name: Vec<u8> = about
            .f_fstypename
            .iter()
            .map(|&c| c as u8)
            .take_while(|&c| c != 0)
            .collect();
        let name = String::from_utf8_lossy(&name);
        !(name.contains("fuse") || name == "msdos" || name == "exfat")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::FileExt;

    #[test]
    fn a_file_is_young_after_a_change_of_another_program() {
        let path = std::env::temp_dir().join(format!("bolide-young-{}", std::process::id()));
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.write_all_at(b"some", 0).unwrap();
        let version = || Version::now(&file).unwrap();
        let is_young = || is_young(&version(), read(libc::CLOCK_REALTIME), &file);
        // It is new, so nobody has changed it.
        assert!(!is_young());
        std::thread::sleep(Duration::from_millis(70));
        assert!(!is_young());
        file.write_all_at(b"more", 0).unwrap();
        assert!(is_young());
        files::changed(&path);
        assert!(!is_young(), "it was this process");
        file.write_all_at(b"some", 0).unwrap();
        assert!(is_young());
        std::thread::sleep(Duration::from_millis(20));
        assert!(!is_young());

        // It takes longer to write a long file, and some times are in seconds.
        let at = |changed_ns: i64, size: u64| Version {
            changed_ns,
            size,
            ..version()
        };
        let time = version().changed_ns / SECOND_NS * SECOND_NS + 100 * SECOND_NS + 1;
        let is_young = |version: Version, now: i64| super::is_young(&version, Some(now), &file);
        assert!(is_young(at(time, 0), time - 1000) && !is_young(at(time, 0), time - SECOND_NS));
        assert!(!is_young(at(time, 1000), time + 50_000_000));
        assert!(is_young(at(time, 100_000_000), time + 50_000_000));
        assert!(!is_young(at(time, u64::MAX), time + 3 * SECOND_NS));
        assert!(is_young(at(time - 1, 0), time + SECOND_NS / 2));
        assert!(!is_young(at(time - 1, 0), time + 2 * SECOND_NS));
        std::fs::remove_file(path).unwrap();
    }
}
