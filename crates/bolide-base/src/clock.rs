//! Whether the times of a file say everything about its changes.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::thread::sleep;
use std::time::Duration;

use crate::mounts::{self, Kind, OfDevices, Times};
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
/// How long to wait for somebody who has made a file and is about to write [all of it](crate::publish::Draft::at_once).
/// The first pause is the shortest one, and each is twice as long as the one before.
const PAUSES: [Duration; 2] = [Duration::from_millis(1), Duration::from_millis(32)];
/// A file is new if its last change came so soon after somebody made it. Whoever has a doubt about another one loses no
/// more time than this.
const NEW_NS: i128 = 5_000_000;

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

/// Until when a file can stay open that somebody has opened at `now`, or None if already the next change could go
/// unnoticed. Where the clock for the times of files is known, that is only so for one step of it. But whoever writes to
/// the memory in which a program has mapped the file does not change its times with each write. So somebody has to open
/// the file once more when it has [settled](is_settled).
pub(crate) fn stays_until(version: &Version, now: Option<i64>, file: &File) -> Option<i64> {
    if is_settled(version, now, file) {
        return Some(i64::MAX);
    }
    let (now, last) = (now?, version.changed_ns);
    let is_known = last % SECOND_NS != 0 && mounts::times(version.device) != Times::Unknown;
    let until = last + SETTLED_NS;
    (is_known && (last + 2 * STEP_NS..until).contains(&now)).then_some(until)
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
    // machines. No file has a byte there. So the question fails and leaves the position in the file where it is, which
    // can be somebody else's, and no disk or server has to bring anything.
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the file is open, and nothing changes.
        unsafe { libc::lseek(file.as_raw_fd(), libc::off_t::MAX, libc::SEEK_DATA) };
    }
    // On Windows, this would change the position, and nobody waits there.
    #[cfg(unix)]
    let _ = file.read_at(&mut [0], i64::MAX as u64 - 1);
    #[cfg(not(unix))]
    let _ = file;
}

/// A file to which nobody writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rest {
    /// The version that it has.
    pub version: Version,
    /// Whether the next change could leave the file with this version, because the clock has not gone on since the last
    /// one. See [`File::is_fresh`](crate::File::is_fresh).
    pub is_fresh: bool,
    /// Whether another program could be about to do that at this moment. See
    /// [`File::is_young`](crate::File::is_young).
    pub is_young: bool,
}

impl Rest {
    /// Every change from now on gives the file another version than this one.
    pub(crate) fn sure(version: Version) -> Rest {
        Rest {
            version,
            is_fresh: false,
            is_young: false,
        }
    }
}

/// Wait until nobody writes to the file, which had this version, and until nobody is [in the middle of a
/// change](changing::Changing). The result is None if that takes too long.
pub(crate) fn after_change(file: &File, version: Version) -> Option<Rest> {
    steady::lose_step(|| at_rest(file, version))
}

fn at_rest(file: &File, mut version: Version) -> Option<Rest> {
    let mut pause = PAUSES[0];
    while version.size == 0 && pause <= PAUSES[1] {
        if !changing::is_under_way(file) {
            sleep(pause);
            pause *= 2;
        } else if !changing::wait_for_end(file, changing::LONGEST) {
            return None;
        }
        // Somebody who wants to change the file waits for its first bytes as well, and has a mark now and then. So an
        // end does not say that they are there.
        version = Version::now(file).unwrap_or(version);
    }
    look(&Open(file), version)
}

/// What somebody asks to know whether a file is at rest. Tests answer for a system of their own.
trait Questions {
    /// The clock from which the file has its times.
    fn clock(&self) -> Option<i64>;
    /// Wait for all writes that have begun, and for the end of a change. False if that takes too long.
    fn wait(&self) -> bool;
    fn version(&self) -> io::Result<Version>;
    /// Whether the next change could leave the file with this version, if the clock says this.
    fn is_fresh(&self, version: &Version, clock: Option<i64>) -> bool;
    /// Whether somebody could be about to do that now.
    fn is_young(&self, version: &Version) -> bool;
}

/// A file that is open here.
struct Open<'a>(&'a File);

impl Questions for Open<'_> {
    fn clock(&self) -> Option<i64> {
        clock_of_files()
    }

    fn wait(&self) -> bool {
        // A server lets each read wait. But the file gets longer during a write, and has another size before the end.
        wait_for_write(self.0);
        changing::wait_for_end(self.0, changing::LONGEST)
    }

    fn version(&self) -> io::Result<Version> {
        Version::now(self.0)
    }

    fn is_fresh(&self, version: &Version, clock: Option<i64>) -> bool {
        is_fresh(version, clock, mounts::kind(version.device) == Kind::Ceph)
    }

    fn is_young(&self, version: &Version) -> bool {
        !files::is_ours(version) && !is_new(version, self.0)
    }
}

/// See [`after_change`]. If nobody writes, this takes three questions.
fn look(system: &impl Questions, mut version: Version) -> Option<Rest> {
    for _ in 0..LOOKS {
        // This is the first one. Whoever has begun to write before it is done after the wait. Whoever begins later gets
        // this time or a later one.
        let clock = system.clock();
        if !system.wait() {
            return None;
        }
        // A write that has begun since the last look could be under way again.
        match system.version() {
            Ok(now) if now != version => version = now,
            Ok(_) if !system.is_fresh(&version, clock) => return Some(Rest::sure(version)),
            // The clock has gone on far enough during the wait, so the next look knows more. A clock that shows each
            // microsecond is always another one, and that alone says nothing.
            Ok(_) if !system.is_fresh(&version, system.clock()) => (),
            Ok(_) => {
                return Some(Rest {
                    version,
                    is_fresh: true,
                    is_young: system.is_young(&version),
                });
            }
            Err(_) => break,
        }
    }
    // One write follows the other, or nobody can tell.
    Some(Rest {
        version,
        is_fresh: true,
        is_young: true,
    })
}

/// The same for a file on a server that does not tell what others do with it. A program on this machine can be writing
/// to it.
pub(crate) fn on_server(file: &File, mut version: Version) -> Rest {
    if is_fresh(&version, clock_of_files(), false) {
        wait_for_write(file);
        version = Version::now(file).unwrap_or(version);
    }
    Rest {
        version,
        is_fresh: is_fresh(&version, clock_of_files(), true),
        is_young: false,
    }
}

/// The clock from which Linux takes the times of files.
fn clock_of_files() -> Option<i64> {
    #[cfg(target_os = "linux")]
    return read(libc::CLOCK_REALTIME_COARSE);
    #[cfg(not(target_os = "linux"))]
    usual_clock()
}

/// Whether the next change of a file could have the same time as its last one, because the clock has not gone on since
/// then. For nearly all files, it takes no time to know this. If a server has the file, this trusts the clock over
/// there, and that the last write `is_over` once somebody has [waited](wait_for_write).
fn is_fresh(version: &Version, clock: Option<i64>, is_over: bool) -> bool {
    // On a local file system that this does not know, nobody may have waited.
    let writing = if is_over {
        0
    } else {
        version.size.min(MOST_AT_ONCE) as i64
    };
    let is_close = |now| could_be_the_same(version, now, Times::Unknown, writing);
    let is_so = |now| could_be_the_same(version, now, mounts::times(version.device), writing);
    clock.is_some_and(|now| is_close(now) && is_so(now))
}

fn could_be_the_same(version: &Version, now: i64, times: Times, writing: i64) -> bool {
    let last = version.changed_ns;
    let is_whole = last % SECOND_NS == 0;
    let most = match times {
        Times::Unknown => (if is_whole { SECOND_NS } else { STEP_NS }) + writing,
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
        took < NEW_NS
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
    use std::cell::Cell;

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
        let rest = || at_rest(&file, version()).unwrap();
        // It is new, so nobody has changed it. Not every system says when somebody made a file.
        assert!(!rest().is_young || file.metadata().unwrap().created().is_err());
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(rest(), Rest::sure(version()));
        // Until the clock goes on, another change could have the same time. Where nobody knows how it does that, this
        // is so for a while.
        let times = mounts::times(version().device);
        let has_steps = times != Times::Fine;
        let steps = if has_steps { times } else { Times::Steps };
        let after = |change: &dyn Fn()| {
            (0..100).find_map(|_| {
                file.write_all_at(b"more", 0).unwrap();
                change();
                let rest = rest();
                let is_same = could_be_the_same(&rest.version, clock_of_files().unwrap(), steps, 0);
                is_same.then_some((rest.is_fresh, rest.is_young))
            })
        };
        assert_eq!(after(&|| {}), Some((has_steps, has_steps)));
        assert_eq!(
            after(&|| files::changed(&path)),
            Some((has_steps, false)),
            "it was this process"
        );
        file.write_all_at(b"some", 0).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(rest(), Rest::sure(version()));
        std::fs::remove_file(path).unwrap();
    }

    fn changed_at(changed_ns: i64, size: u64) -> Version {
        Version {
            changed_ns,
            size,
            device: 0,
            inode: 0,
            modified_ns: 0,
        }
    }

    /// A file with two parts, somebody who writes both of them with one call, again and again, and a clock that goes
    /// on in steps. Before each question, any number of things can happen.
    struct World {
        dice: Cell<u64>,
        now: Cell<i64>,
        changed: Cell<i64>,
        parts: Cell<[u32; 2]>,
        calls: Cell<u32>,
        /// What the writer does next. It begins with a call if this is 0.
        next: Cell<u32>,
    }

    impl World {
        fn new(seed: u64) -> World {
            World {
                dice: Cell::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                now: Cell::new(1_800_000_000 * SECOND_NS + 1),
                changed: Cell::new(0),
                parts: Cell::new([0; 2]),
                calls: Cell::new(0),
                next: Cell::new(0),
            }
        }

        fn is_one_of(&self, count: u64) -> bool {
            let mut dice = self.dice.get();
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            self.dice.set(dice);
            dice.is_multiple_of(count)
        }

        fn go_on(&self) {
            if self.is_one_of(4) {
                self.now.set(self.now.get() + 4_000_000);
                return;
            }
            let [first, second] = self.parts.get();
            match self.next.replace((self.next.get() + 1) % 4) {
                0 => {
                    self.calls.set(self.calls.get() + 1);
                    self.changed.set(self.now.get());
                }
                1 => self.parts.set([self.calls.get(), second]),
                2 => self.parts.set([first, self.calls.get()]),
                _ => (),
            }
        }

        fn go_on_for_a_while(&self) {
            while !self.is_one_of(3) {
                self.go_on();
            }
        }

        fn read(&self, part: usize) -> u32 {
            self.go_on_for_a_while();
            self.parts.get()[part]
        }
    }

    impl Questions for World {
        fn clock(&self) -> Option<i64> {
            self.go_on_for_a_while();
            Some(self.now.get())
        }

        fn wait(&self) -> bool {
            self.go_on_for_a_while();
            while self.next.get() != 0 {
                self.go_on();
            }
            true
        }

        fn version(&self) -> io::Result<Version> {
            self.go_on_for_a_while();
            Ok(changed_at(self.changed.get(), 0))
        }

        fn is_fresh(&self, version: &Version, clock: Option<i64>) -> bool {
            clock.is_none_or(|now| could_be_the_same(version, now, Times::Steps, 0))
        }

        fn is_young(&self, _: &Version) -> bool {
            true
        }
    }

    #[test]
    fn whatever_happens_between_two_questions_shows() {
        let (mut sure, mut fresh) = (0, 0);
        for seed in 1..=if cfg!(miri) { 100 } else { 100_000 } {
            let world = World::new(seed);
            let rest = look(&world, world.version().unwrap()).unwrap();
            let read = [0, 1].map(|part| world.read(part));
            if rest.is_young {
                fresh += 1;
            } else if world.version().unwrap() == rest.version {
                sure += 1;
                assert_eq!(read[0], read[1], "the reader takes this for one version, with {seed}");
            }
        }
        assert!(sure > 100 && fresh > 100, "{sure} {fresh}");
    }

    #[test]
    fn a_clock_that_goes_on_all_the_time_makes_no_file_young() {
        /// A file that this process has just changed, on a system with a clock that shows every microsecond.
        struct Ours(Cell<i64>);
        impl Questions for Ours {
            fn clock(&self) -> Option<i64> {
                self.0.set(self.0.get() + 1000);
                Some(self.0.get())
            }

            fn wait(&self) -> bool {
                true
            }

            fn version(&self) -> io::Result<Version> {
                Ok(changed_at(1, 0))
            }

            fn is_fresh(&self, version: &Version, clock: Option<i64>) -> bool {
                could_be_the_same(version, clock.unwrap(), Times::Unknown, 0)
            }

            fn is_young(&self, _: &Version) -> bool {
                false
            }
        }
        let rest = |now| look(&Ours(Cell::new(now)), changed_at(1, 0)).unwrap();
        assert_eq!((rest(1).is_fresh, rest(1).is_young), (true, false));
        // The next look knows more if the clock has gone on for long enough meanwhile.
        assert_eq!(rest(STEP_NS - 1500), Rest::sure(changed_at(1, 0)));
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
                assert_eq!(after_change(&file, before).unwrap().version, before);
                assert_eq!(on_server(&file, before).version, before);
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
        let time = 1_800_000_000 * SECOND_NS + 1;
        let same = |last: i64, now: i64, times| could_be_the_same(&changed_at(last, 0), now, times, 0);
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
        let long = |size: u64, now: i64, is_over| {
            let version = Version {
                // No mount has this number, so nobody knows how it counts the time.
                device: u64::MAX,
                ..changed_at(time, size)
            };
            is_fresh(&version, Some(now), is_over)
        };
        assert!(long(100_000_000, time + 50_000_000, false) && !long(1000, time + 50_000_000, false));
        assert!(!long(u64::MAX, time + 3 * SECOND_NS, false));
        assert!(long(100_000_000, time + STEP_NS, true) && !long(100_000_000, time + 50_000_000, true));

        // A slow disk can hold up a write for some seconds, but not for ever.
        let recent = |size: u64, now: i64| is_recent(&changed_at(time, size), Some(now));
        assert!(recent(0, time - SECOND_NS) && recent(0, time + 9 * SECOND_NS) && !recent(0, time + 11 * SECOND_NS));
        assert!(recent(1 << 30, time + 100 * SECOND_NS) && !recent(u64::MAX, time + 1000 * SECOND_NS));
        assert!(is_recent(&changed_at(time, 0), None));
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
            if !could_be_the_same(&last, before, times, 0) {
                assert_ne!(now, last, "with {times:?}, after {i} changes");
            }
            versions.push(now);
        }
        std::fs::remove_file(path).unwrap();
    }
}
