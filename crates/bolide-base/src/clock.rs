//! Whether the times of a file say everything about its changes.

use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;

use crate::Version;
use crate::lock::Lock;

/// How old the last change has to be. File systems count time in steps, some of them of 2 s, and a second change
/// within one step looks like none.
const SETTLED_NS: i64 = 3_000_000_000;
/// The clock went back if it lost more than this. To adjust it slowly takes far less.
const LOST_NS: i64 = 1_000_000_000;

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
