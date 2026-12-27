//! Whether the times of a file say everything about its changes.

use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;

use crate::lock::Lock;
use crate::mounts::{self, Times};
use crate::{Version, files, steady};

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
/// It takes no longer than this, and so much more for each byte, if the system lets the program wait for a slow disk.
const SLOW_NS: i64 = 10_000_000_000;
const SLOW_NS_EACH: i64 = 100;
/// How often to look at a file to which another program writes all the time.
const LOOKS: usize = 5;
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

/// For how long this thread has waited for a processor, if the system tells. That takes about a microsecond.
pub(crate) fn queued() -> Option<Duration> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let said = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let nanoseconds = said.split_ascii_whitespace().nth(1)?.parse().ok()?;
    Some(Duration::from_nanos(nanoseconds))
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

/// Whether the call that made the last change of a file could still be under way. A program can write much of a file with one
/// call, and the file gets the time when that begins. `now` is from the moment before the file was opened, and this is about
/// the clock of this machine.
pub(crate) fn is_recent(version: &Version, now: Option<i64>) -> bool {
    let writing = SLOW_NS + SLOW_NS_EACH * version.size.min(MOST_AT_ONCE) as i64;
    now.is_none_or(|now| now.saturating_sub(version.changed_ns) < writing)
}

/// Wait until the call is complete with which another program writes to the file now, if there is one. Otherwise this takes
/// less than a microsecond.
pub(crate) fn wait_for_write(file: &File) {
    use std::os::unix::fs::FileExt;
    // Linux does one write to a file after the other. Whoever asks where the next byte is that is no hole has to wait for it
    // as well on ext4, btrfs and tmpfs, and whoever reads on XFS and on file systems that come from other machines. No file
    // has a byte there, so this fails and leaves the position in the file where it is. It can be somebody else's.
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the file is open, and nothing changes.
        unsafe { libc::lseek(file.as_raw_fd(), libc::off_t::MAX, libc::SEEK_DATA) };
    }
    let _ = file.read_at(&mut [0], 0);
}

/// Wait until nobody writes to the file, which had this version. The result is the version that it has then, and whether it is
/// [young](is_young). If it is not, every change from now on gives it another version.
pub(crate) fn after_write(file: &File, version: Version) -> (Version, bool) {
    steady::lose_step(|| at_rest(file, version))
}

fn at_rest(file: &File, mut version: Version) -> (Version, bool) {
    for _ in 0..LOOKS {
        wait_for_write(file);
        // After the look, the clock could already have gone on since a change that nobody has seen.
        let clock = clock_of_files();
        // A write that has begun since the last look could be under way again.
        match Version::now(file) {
            Ok(now) if now != version => version = now,
            Ok(_) => return (version, is_young(&version, clock, file)),
            Err(_) => break,
        }
    }
    (version, true)
}

/// The clock from which Linux takes the times of files.
fn clock_of_files() -> Option<i64> {
    #[cfg(target_os = "linux")]
    const CLOCK: libc::clockid_t = libc::CLOCK_REALTIME_COARSE;
    #[cfg(not(target_os = "linux"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_REALTIME;
    read(CLOCK)
}

/// Whether the next change of a file could have the same time as its last one, because the clock has not gone on since then.
/// For nearly all files, it takes no time to know this.
fn is_young(version: &Version, clock: Option<i64>, file: &File) -> bool {
    let is_close = |now| could_be_the_same(version, now, Times::Unknown);
    let is_so = |now| could_be_the_same(version, now, mounts::times(version.device));
    clock.is_some_and(|now| is_close(now) && is_so(now)) && !files::is_ours(version) && !is_new(version, file)
}

fn could_be_the_same(version: &Version, now: i64, times: Times) -> bool {
    let last = version.changed_ns;
    let is_whole = last % SECOND_NS == 0;
    let most = match times {
        // There, nobody may have waited for a write either.
        Times::Unknown => (if is_whole { SECOND_NS } else { STEP_NS }) + version.size.min(MOST_AT_ONCE) as i64,
        _ if is_whole => SECOND_NS - 1,
        Times::Steps => 0,
        Times::Fine => return false,
    };
    (-STEP_NS..=most).contains(&now.saturating_sub(last))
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
        // It is new, so nobody has changed it. Not every system says when somebody made a file.
        assert!(!is_young(&version(), clock_of_files(), &file) || file.metadata().unwrap().created().is_err());
        std::thread::sleep(Duration::from_millis(70));
        assert!(!is_young(&version(), clock_of_files(), &file));
        // Until the clock goes on, another change could have the same time.
        let answer = (0..100).find_map(|_| {
            file.write_all_at(b"more", 0).unwrap();
            let (more, is_young) = (version(), is_young(&version(), clock_of_files(), &file));
            could_be_the_same(&more, clock_of_files().unwrap(), Times::Steps).then_some(is_young)
        });
        assert_eq!(answer, Some(mounts::times(version().device) != Times::Fine));
        files::changed(&path);
        assert!(!is_young(&version(), clock_of_files(), &file), "it was this process");
        file.write_all_at(b"some", 0).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert!(!is_young(&version(), clock_of_files(), &file));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn whoever_waits_for_a_write_leaves_the_position_of_the_file() {
        use std::io::{Read, Seek, SeekFrom, Write};
        let path = std::env::temp_dir().join(format!("bolide-position-{}", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        // Empty, with a hole at its end, and with bytes there.
        for size in [0, 1_000_000, 2_000_000] {
            for position in [0, 100, 1_500_000, 5_000_000] {
                file.seek(SeekFrom::Start(position)).unwrap();
                wait_for_write(&file);
                let before = Version::now(&file).unwrap();
                assert_eq!(after_write(&file, before).0, before);
                assert_eq!(file.stream_position().unwrap(), position);
            }
            file.set_len(size + 500_000).unwrap();
            file.seek(SeekFrom::Start(size + 500_000)).unwrap();
            file.write_all(&[7; 500_000]).unwrap();
        }
        file.seek(SeekFrom::Start(2_500_000)).unwrap();
        wait_for_write(&file);
        let mut byte = [0];
        file.read_exact(&mut byte).unwrap();
        assert_eq!(byte, [7]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn two_changes_can_have_the_same_time() {
        let version = |changed_ns: i64, size: u64| Version {
            changed_ns,
            size,
            device: 0,
            inode: 0,
            modified_ns: 0,
        };
        let time = 1_800_000_000 * SECOND_NS + 1;
        let same = |last: i64, now: i64, times| could_be_the_same(&version(last, 0), now, times);
        // Linux says exactly when the clock of files goes on.
        assert!(same(time, time, Times::Steps) && same(time, time - 1000, Times::Steps));
        assert!(!same(time, time + 1, Times::Steps) && !same(time, time - SECOND_NS, Times::Steps));
        assert!(!same(time, time, Times::Fine));
        // Some file systems only keep whole seconds of it.
        for times in [Times::Steps, Times::Fine, Times::Unknown] {
            assert!(same(time - 1, time + SECOND_NS / 2, times) && !same(time - 1, time + 2 * SECOND_NS, times));
        }
        // About others nobody knows much, and it takes longer to write a long file.
        assert!(same(time, time + STEP_NS, Times::Unknown) && !same(time, time + 5 * STEP_NS, Times::Unknown));
        let long = |size: u64, now: i64| could_be_the_same(&version(time, size), now, Times::Unknown);
        assert!(long(100_000_000, time + 50_000_000) && !long(1000, time + 50_000_000));
        assert!(!long(u64::MAX, time + 3 * SECOND_NS));

        // A slow disk can hold up a write for some seconds, but not for ever.
        let recent = |size: u64, now: i64| is_recent(&version(time, size), Some(now));
        assert!(recent(0, time - SECOND_NS) && recent(0, time + 9 * SECOND_NS) && !recent(0, time + 11 * SECOND_NS));
        assert!(recent(1 << 30, time + 100 * SECOND_NS) && !recent(u64::MAX, time + 1000 * SECOND_NS));
        assert!(is_recent(&version(time, 0), None));
    }

    #[test]
    fn the_file_system_for_temporary_files_has_these_times() {
        let path = std::env::temp_dir().join(format!("bolide-times-{}", std::process::id()));
        let file = File::create(&path).unwrap();
        let mut versions = vec![Version::now(&file).unwrap()];
        for i in 0..3000 {
            let before = clock_of_files().unwrap();
            file.write_all_at(&[i as u8], 0).unwrap();
            let (now, last) = (Version::now(&file).unwrap(), versions[versions.len() - 1]);
            let times = mounts::times(now.device);
            if !could_be_the_same(&last, before, times) {
                assert_ne!(now, last, "with {times:?}, after {i} changes");
            }
            versions.push(now);
        }
        std::fs::remove_file(path).unwrap();
    }
}
