//! Whether the times of a file say everything about its changes.

use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::thread::sleep;
use std::time::Duration;

use crate::mounts::{self, OfDevices, Times};
#[cfg(any(unix, test))]
use crate::system::FileExt;
use crate::{Version, changing, files, steady};

/// How old the last change has to be. File systems count time in steps, some of them of 2 s, and a second change
/// within one step looks like none.
const SETTLED_NS: i64 = 3_000_000_000;
/// The same if another machine serves the file, whose clock gives the time and can be behind ours. Such clocks are
/// seldom apart by more than some seconds.
#[cfg(unix)]
const SETTLED_FROM_AFAR_NS: i64 = 60_000_000_000;
/// The clock went back if it lost more than this. To adjust it slowly takes far less.
const LOST_NS: i64 = 1_000_000_000;

/// The clock for the times of files goes on in steps, and these are not longer. Some file systems only have whole
/// seconds.
const STEP_NS: i64 = 10_000_000;
const SECOND_NS: i64 = 1_000_000_000;
/// One call can write so many bytes, and that takes about a nanosecond for each.
const MOST_AT_ONCE: u64 = 1 << 31;
/// It takes no longer than this, and so much more for each byte, if the system lets the program wait for a slow disk.
const SLOW_NS: i64 = 10_000_000_000;
const SLOW_NS_EACH: i64 = 100;
/// How often to look at a file to which another program writes all the time.
const LOOKS: usize = 5;
/// How long to wait for somebody who has made a file and is about to write [all of it](crate::publish::write). The
/// first pause is the shortest one, and each is twice as long as the one before.
const PAUSES: [Duration; 2] = [Duration::from_millis(1), Duration::from_millis(32)];
/// To make a file takes no longer than this, and so much more for each byte.
const NEW_NS: i128 = 50_000_000;
const NEW_NS_EACH: i128 = 10;

#[cfg(test)]
thread_local! {
    /// What a test adds to the time in its own thread.
    pub(crate) static SKEW: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

/// What a clock of the system says, in ns.
#[cfg(unix)]
fn read(clock: libc::clockid_t) -> Option<i64> {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the struct is there to be filled.
    let failed = unsafe { libc::clock_gettime(clock, &mut time) } != 0;
    (!failed).then_some(time.tv_sec * 1_000_000_000 + time.tv_nsec)
}

/// For how long processors have worked for this thread. Without such a clock, it always seems to wait.
pub(crate) fn busy() -> Duration {
    #[cfg(windows)]
    return crate::system::busy().unwrap_or_default();
    #[cfg(unix)]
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
    static SEEN: Seen = Seen::new();
    let time = SEEN.time(|| Some((usual_clock()?, steady_clock()?)))?;
    #[cfg(test)]
    let time = time + SKEW.get();
    Some(time)
}

/// The time in ns since 1970, as everybody sees it.
fn usual_clock() -> Option<i64> {
    #[cfg(unix)]
    return read(libc::CLOCK_REALTIME);
    #[cfg(windows)]
    {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        i64::try_from(now.ok()?.as_nanos()).ok()
    }
}

/// A clock that nobody can set. On Linux, only this one goes on while a machine sleeps.
fn steady_clock() -> Option<i64> {
    #[cfg(windows)]
    {
        use std::time::Instant;
        static BEGIN: crate::lock::Once<Instant> = crate::lock::Once::new();
        i64::try_from(BEGIN.get_or_init(Instant::now).elapsed().as_nanos()).ok()
    }
    #[cfg(target_os = "linux")]
    return read(libc::CLOCK_BOOTTIME);
    #[cfg(all(unix, not(target_os = "linux")))]
    read(libc::CLOCK_MONOTONIC)
}

/// What the clock of the system has shown so far.
struct Seen {
    /// How far it was ahead of a steady one at most.
    ahead: AtomicI64,
    went_back: AtomicBool,
}

impl Seen {
    const fn new() -> Seen {
        Seen {
            ahead: AtomicI64::new(i64::MIN),
            went_back: AtomicBool::new(false),
        }
    }

    /// The time, unless the clock has gone back. `look` asks for it, and then the steady clock.
    fn time(&self, look: impl Fn() -> Option<(i64, i64)>) -> Option<i64> {
        let (mut time, mut steady) = look()?;
        let before = self.ahead.fetch_max(time - steady, Ordering::Relaxed);
        let has_lost = |time: i64, steady: i64| time - steady < before.saturating_sub(LOST_NS);
        if has_lost(time, steady) {
            // It looks the same if this thread had to stop for a while between the two questions, and that is rare.
            // This answer counts for as long as the process lives, so ask again.
            (time, steady) = look()?;
            if has_lost(time, steady) {
                self.went_back.store(true, Ordering::Relaxed);
            }
        }
        (!self.went_back.load(Ordering::Relaxed)).then_some(time)
    }
}

/// Another number every few milliseconds on Linux, and every second elsewhere. This takes some nanoseconds.
pub(crate) fn tick() -> i64 {
    let now = clock_of_files().unwrap_or(0);
    if cfg!(target_os = "linux") {
        now
    } else {
        now / SECOND_NS
    }
}

/// Whether somebody may have made the file just now and be about to write [all of it](PAUSES).
pub(crate) fn may_begin(version: &Version, waited: Duration) -> bool {
    version.size == 0 && waited < 2 * PAUSES[1] && is_recent(version, now())
}

/// Whether every change after `now` will give the file another version than this one.
pub(crate) fn is_settled(version: &Version, now: Option<i64>, file: &File) -> bool {
    static AFTER: OfDevices<Option<i64>> = OfDevices::new();
    let last = version.changed_ns.max(version.modified_ns);
    let age = now.map_or(0, |now| now.saturating_sub(last));
    // Once for each device, because a cluster can take long to answer.
    age >= SETTLED_NS
        && AFTER
            .get(version.device, || settles_after(file))
            .is_some_and(|least| age >= least)
}

/// Whether the call that made the last change of a file could still be under way. A program can write much of a file
/// with one call, and the file gets the time when that begins. `now` is from the moment before the file was opened, and
/// this is about the clock of this machine.
pub(crate) fn is_recent(version: &Version, now: Option<i64>) -> bool {
    let writing = SLOW_NS + SLOW_NS_EACH * version.size.min(MOST_AT_ONCE) as i64;
    now.is_none_or(|now| now.saturating_sub(version.changed_ns) < writing)
}

/// Wait until the call is complete with which another program writes to the file now, if there is one. Otherwise this
/// takes less than a microsecond.
pub(crate) fn wait_for_write(file: &File) {
    // Linux does one write to a file after the other. Whoever asks where the next byte is that is no hole has to wait
    // for it as well on ext4, btrfs and tmpfs, and whoever reads on XFS and on file systems that come from other
    // machines. No file has a byte there, so this fails and leaves the position in the file where it is. It can be
    // somebody else's.
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the file is open, and nothing changes.
        unsafe { libc::lseek(file.as_raw_fd(), libc::off_t::MAX, libc::SEEK_DATA) };
    }
    // On Windows, this would change the position, and nobody waits there.
    #[cfg(unix)]
    let _ = file.read_at(&mut [0], 0);
    #[cfg(not(unix))]
    let _ = file;
}

/// Wait until nobody writes to the file, which had this version, and until nobody is [in the middle of a
/// change](changing::Changing). The result is the version that it has then, and whether it is [young](is_young). If it
/// is not, every change from now on gives it another version. It is None if a change takes too long.
///
/// If a server has the file, which `is_far` away, only such changes count, and it is never young.
pub(crate) fn after_change(file: &File, version: Version, is_far: bool) -> Option<(Version, bool)> {
    steady::lose_step(|| at_rest(file, version, is_far))
}

fn at_rest(file: &File, mut version: Version, is_far: bool) -> Option<(Version, bool)> {
    let mut pause = PAUSES[0];
    while version.size == 0 && pause <= PAUSES[1] && !changing::is_under_way(file) {
        sleep(pause);
        pause *= 2;
        version = Version::now(file).unwrap_or(version);
    }
    for _ in 0..LOOKS {
        if !is_far {
            wait_for_write(file);
        }
        if !changing::wait_for_end(file, changing::LONGEST) {
            return None;
        }
        // After the look, the clock could already have gone on since a change that nobody has seen.
        let clock = clock_of_files();
        // A write that has begun since the last look could be under way again.
        match Version::now(file) {
            Ok(now) if now != version => version = now,
            Ok(_) => return Some((version, !is_far && is_young(&version, clock, file))),
            Err(_) => break,
        }
    }
    Some((version, !is_far))
}

/// The clock from which Linux takes the times of files.
fn clock_of_files() -> Option<i64> {
    #[cfg(target_os = "linux")]
    return read(libc::CLOCK_REALTIME_COARSE);
    #[cfg(not(target_os = "linux"))]
    usual_clock()
}

/// Whether the next change of a file could have the same time as its last one, because the clock has not gone on since
/// then. For nearly all files, it takes no time to know this.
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

/// Whether somebody has made this file just before its last change. Then it has most likely been written once and from
/// the beginning to the end, and to see that before the end, its size is enough.
fn is_new(version: &Version, file: &File) -> bool {
    let made = file.metadata().and_then(|about| about.created()).ok();
    let made = made.and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok());
    made.is_some_and(|made| {
        let took = i128::from(version.changed_ns) - made.as_nanos() as i128;
        took < NEW_NS + NEW_NS_EACH * i128::from(version.size)
    })
}

/// Windows only gives a file its times when somebody who writes to it closes it, so a change can go unnoticed until
/// then. And as long as somebody has a file open, others may not be able to put another one in its place. So no file
/// stays open.
#[cfg(windows)]
fn settles_after(_file: &File) -> Option<i64> {
    None
}

/// How old the last change of this file has to be, or None if its file system does not tell when that was.
#[cfg(unix)]
fn settles_after(file: &File) -> Option<i64> {
    use std::os::fd::AsRawFd;
    // SAFETY: zeros are a valid value of this struct.
    let mut about: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: the file is open, and the struct is there to be filled.
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut about) } != 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    return settles_after_on(about.f_type as u32);
    #[cfg(not(target_os = "linux"))]
    {
        let name: Vec<u8> = about
            .f_fstypename
            .iter()
            .map(|&c| c as u8)
            .take_while(|&c| c != 0)
            .collect();
        let name = String::from_utf8_lossy(&name);
        let is_local = about.f_flags as u64 & libc::MNT_LOCAL as u64 != 0;
        let after = if is_local { SETTLED_NS } else { SETTLED_FROM_AFAR_NS };
        (!(name.contains("fuse") || name == "msdos" || name == "exfat")).then_some(after)
    }
}

/// The same for the number that Linux gives to a kind of file systems.
#[cfg(target_os = "linux")]
fn settles_after_on(kind: u32) -> Option<i64> {
    /// Programs that serve files with FUSE may not know the time of the last change, and FAT and exFAT have none.
    const WITHOUT_TIMES: [u32; 3] = [0x6573_5546, 0x4d44, 0x2011_bab0];
    /// Those that take the times from the clock of this machine: ext2 to ext4, XFS, btrfs, tmpfs, ramfs, overlayfs,
    /// ZFS, F2FS, bcachefs, NTFS, SquashFS, EROFS and ISO 9660. Any other one can be a server. If it is not, some files
    /// only begin to stay open a little later.
    const LOCAL: [u32; 13] = [
        0xef53,
        0x5846_5342,
        0x9123_683e,
        0x0102_1994,
        0x8584_58f6,
        0x794c_7630,
        0x2fc1_2fc1,
        0xf2f5_2010,
        0xca45_1a4e,
        0x7366_746e,
        0x7371_7368,
        0xe0f5_e1e2,
        0x9660,
    ];
    match kind {
        _ if WITHOUT_TIMES.contains(&kind) => None,
        _ if LOCAL.contains(&kind) => Some(SETTLED_NS),
        _ => Some(SETTLED_FROM_AFAR_NS),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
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
                assert_eq!(after_change(&file, before, false).unwrap().0, before);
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
    fn a_clock_goes_back_if_it_does_so_twice() {
        let looks = |looks: &[(i64, i64)]| {
            let (seen, next) = (Seen::new(), std::cell::Cell::new(0));
            let look = || {
                Some((
                    looks[next.replace(next.get() + 1)].0 * SECOND_NS,
                    looks[next.get() - 1].1 * SECOND_NS,
                ))
            };
            while next.get() < looks.len() {
                if seen.time(look).is_none() {
                    return Some(next.get());
                }
            }
            None
        };
        assert_eq!(looks(&[(100, 0), (101, 1), (109, 9)]), None);
        // The thread had to stop for two seconds between the two clocks, once or now and then.
        assert_eq!(
            looks(&[(100, 0), (101, 3), (103, 3), (104, 9), (109, 9), (110, 10)]),
            None
        );
        // Somebody has set the clock, forward and back again.
        assert_eq!(looks(&[(100, 0), (500, 1), (102, 2), (102, 2), (103, 3)]), Some(4));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn files_of_other_machines_settle_later() {
        const NFS: u32 = 0x6969;
        const CEPH: u32 = 0x00c3_6400;
        const EXT4: u32 = 0xef53;
        const FUSE: u32 = 0x6573_5546;
        let after = [NFS, CEPH, 0x0102_1997, 0xfe53_4d42, 0x1234, EXT4, FUSE].map(settles_after_on);
        let minute = Some(60 * SECOND_NS);
        assert_eq!(
            after,
            [minute, minute, minute, minute, minute, Some(3 * SECOND_NS), None]
        );
        let path = std::env::temp_dir().join(format!("bolide-settled-{}", std::process::id()));
        let file = File::create(&path).unwrap();
        let version = Version::now(&file).unwrap();
        let settled = |seconds: i64| is_settled(&version, Some(version.changed_ns + seconds * SECOND_NS), &file);
        assert!(!settled(2) && !settled(-100) && !is_settled(&version, None, &file));
        assert_eq!(
            [settled(4), settled(61)],
            [settles_after(&file) == Some(SETTLED_NS), settles_after(&file).is_some()]
        );
        std::fs::remove_file(path).unwrap();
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
