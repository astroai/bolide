//! What a change to a file needs before the first of its old bytes becomes another one: nobody else who changes it,
//! room on the disk, and readers who know of it.
//!
//! Between two writes of a change, a file is neither the old nor the new one, and its times say nothing about that. So
//! whoever [opens it for a change](open) says so, and whoever opens a file to read it that somebody has written to just
//! now waits for the end. These are locks on two bytes so far behind that no file has them, and gone when the program
//! is, whatever has happened to it. Only Linux has such locks, and they work on its own file systems and on Ceph.
//! There, each question about them goes to a server, and so one lock says both: that nobody else may change the file,
//! and that readers have to wait. Elsewhere, a lock on the whole file (`flock`) says the first.

use std::cell::Cell;
use std::fs::{File, TryLockError};
use std::io;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::thread::{self, ThreadId, sleep};
use std::time::{Duration, Instant};

use crate::lock::Lock;
use crate::system::{FileExt, patiently, try_lock, unlock};
use crate::{Version, clock, file, lock, mounts};

/// The first pause of somebody who waits for a file, and the longest one. Each is twice as long as the one before.
const PAUSES: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(10));
/// To write so few zeros takes less time than to ask the file system for room.
const FEW: u64 = 16 << 10;
/// So many zeros are written at once.
const PIECE: u64 = 1 << 20;
/// A reader waits so long for the end of a change. The first pause and the longest one are shorter than those for the
/// next change, because most changes take less than a millisecond.
pub(crate) const LONGEST: Duration = Duration::from_secs(10);
const SHORT_PAUSES: (Duration, Duration) = (Duration::from_micros(50), Duration::from_millis(5));

/// Whoever has waited in vain does not wait for the same file again within this time.
const AGAIN: Duration = Duration::from_secs(1);
/// What to say about a file whose change has not come to its end by then.
pub const UNDER_WAY: &str = "another program or thread is in the middle of a change to this file, and has not come to its \
                             end in 10 s";

/// Who changes a file: a process, by its [number](lock::process), and a thread. After a fork, the child has a thread
/// with the same id.
type Who = (u32, ThreadId);

/// The numbers of a file system and of a file there.
type Place = [u64; 2];

/// The files that this process is changing, and who began with each. Nobody else would end that while this one waits.
static OURS: Lock<Vec<(Place, Who)>> = Lock::new(Vec::new());

thread_local! {
    /// The file for which this thread has waited in vain, and when that was.
    static IN_VAIN: Cell<Option<(Place, Instant)>> = const { Cell::new(None) };
}

/// A file that changes, and who hears about it. For somebody who has [opened](open) it, the change has begun, and
/// nobody else begins with one before this is dropped. Whoever [opens](crate::File::open) the file to read it, also in
/// another program, waits as long as it is not whole. Only the thread that says so does not wait, because it may need
/// to read what it changes.
#[derive(Debug)]
pub struct Changing {
    file: File,
    /// None if the file system has no locks.
    lock: Option<Held>,
    /// Whether the file is not whole now.
    is_under_way: AtomicBool,
    /// The process that has begun it. A child of that one has a copy, and leaves the locks to its parent.
    process: u32,
}

/// What a lock belongs to. One of a process is gone as soon as that closes any handle of the file.
#[derive(Clone, Copy, Debug)]
enum Owner {
    Handle,
    Process,
}

/// The lock that a change has.
#[derive(Debug)]
enum Held {
    /// On all bytes of the file here from this one on, which is [`CHANGES`] or [`IS_NOT_WHOLE`].
    From(i64, Place),
    /// On the whole file. Readers only have its times, as with every other program.
    All,
    /// The same within a lock that this process has, and loses as soon as it closes any handle of the file.
    Within,
}

impl Deref for Changing {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file
    }
}

impl Changing {
    fn new(file: File, lock: Option<Held>) -> Changing {
        if let Some(Held::From(_, place)) = lock {
            OURS.lock().push((place, this_one()));
        }
        Changing {
            file,
            lock,
            is_under_way: AtomicBool::new(true),
            process: lock::process(),
        }
    }

    /// A new file, which has its name already, and is not whole before the first [`rest`](Changing::rest). Nobody else
    /// has it yet.
    pub fn of_new(file: File) -> Changing {
        let place = place_with_marks(&file).filter(|_| set_lock(&file, Owner::Handle, IS_NOT_WHOLE, true).is_ok());
        Changing::new(file, place.map(|place| Held::From(IS_NOT_WHOLE, place)))
    }

    /// Say that the file is whole, although more changes can follow. Any thread can do that, and also a child process
    /// that goes on with what its parent has begun.
    pub fn rest(&self) {
        if self.is_under_way.swap(false, Relaxed)
            && let Some(Held::From(_, place)) = self.lock
        {
            // Before anybody else can begin with it.
            forget(place);
            let _ = set_lock(&self.file, Owner::Handle, IS_NOT_WHOLE, false);
        }
    }

    /// Say that the file changes again, before the first write after a [`rest`](Changing::rest). Whoever writes on
    /// several threads calls this before they begin, because only the thread that has called it can read the file by
    /// its name meanwhile.
    pub fn go_on(&self) {
        if !self.is_under_way.swap(true, Relaxed)
            && let Some(Held::From(_, place)) = self.lock
        {
            OURS.lock().push((place, this_one()));
            let _ = set_lock(&self.file, Owner::Handle, IS_NOT_WHOLE, true);
        }
    }

    /// Hear whether everything that was written so far [has a place](file::hand_over). A change that needs new room
    /// asks for this before it writes over the first old byte, and at its end.
    pub fn hand_over(&self) -> io::Result<()> {
        match self.lock {
            // This does not close any handle. It can take long, and hardly anybody has such a lock.
            Some(Held::Within) => self.file.sync_data(),
            _ => file::hand_over(&self.file),
        }
    }
}

/// To close the file is not enough if there is a child process, which has it too.
impl Drop for Changing {
    fn drop(&mut self) {
        if self.process != lock::process() {
            return;
        }
        let is_under_way = *self.is_under_way.get_mut();
        match self.lock {
            Some(Held::From(byte, place)) if is_under_way || byte == CHANGES => {
                if is_under_way {
                    forget(place);
                }
                let _ = set_lock(&self.file, Owner::Handle, byte, false);
            }
            Some(Held::All | Held::Within) => _ = unlock(&self.file),
            _ => {}
        }
    }
}

fn forget(place: Place) {
    OURS.lock().retain(|(our, _)| *our != place);
}

/// Open a file to change it. Whoever else does so here has to wait until this one is dropped, and so does this one if
/// somebody is in the middle of [making the file](Changing::of_new), or has locked all of it for reasons of their own.
/// After so much `patience`, that is an error. Whoever tries another way to change the file after that does not wait
/// for so long again. Nobody waits if the file system has no locks.
///
/// Somebody who makes a file [at once](crate::publish::Draft::at_once) has no lock. So this also waits for a moment if
/// the file is new and has no bytes yet, and as [`File::open`](crate::File::open) does for a write that is under way.
pub fn open(path: &Path, patience: Duration) -> io::Result<Changing> {
    let start = Instant::now();
    let mut pause = PAUSES.0;
    loop {
        let file = patiently(|| File::options().read(true).write(true).open(path))?;
        let (place, is_far) = file::place_of(&file)?;
        let mut patience_left = patience;
        if let Some(change) = begin(file, place, is_far) {
            // The one before may have put another file in the place of this one, whose changes nobody would ever see.
            let there = Version::at_path(path)?;
            let waited = start.elapsed();
            if [there.device, there.inode] == place && (waited >= patience || !clock::may_begin(&there, waited)) {
                if clock::is_recent(&there, clock::now()) {
                    clock::wait_for_write(&change);
                }
                return Ok(change);
            }
        } else {
            patience_left = patience_for(Some(place), patience);
        }
        let is_over = start.elapsed() > patience_left;
        if is_over && !patience_left.is_zero() {
            IN_VAIN.set(Some((place, Instant::now())));
        }
        // This thread cannot end what it began while it waits.
        if is_over || is_ours(place) {
            let why = "somebody else is changing it, or has locked it: another program, or a stream that is still open";
            return Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
        }
        sleep(pause);
        pause = (2 * pause).min(PAUSES.1);
    }
}

/// Keep others from changing a file as long as the result lives, for somebody who makes a new one from it that takes
/// its place. Without this, a change that another program makes meanwhile would be gone with the old file. This is the
/// lock that [`open`] takes, with the same `patience`, but readers do not wait, because this file stays as it is.
pub fn hold(path: &Path, patience: Duration) -> io::Result<Changing> {
    let held = open(path, patience)?;
    held.rest();
    Ok(held)
}

/// Wait until nobody is in the middle of a change to this file, as far as they [say so](Changing). The result is false
/// if that takes more than `patience`. Whoever tries another way to read the file after that does not wait for so long
/// again.
pub(crate) fn wait_for_end(file: &File, patience: Duration) -> bool {
    if !is_under_way(file) {
        return true;
    }
    let (start, place) = (Instant::now(), place_with_marks(file));
    let (patience, mut pause) = (patience_for(place, patience), SHORT_PAUSES.0);
    while is_under_way(file) {
        if start.elapsed() >= patience {
            IN_VAIN.set(place.map(|place| (place, Instant::now())));
            return false;
        }
        sleep(pause);
        pause = (2 * pause).min(SHORT_PAUSES.1);
    }
    true
}

/// None is left for a file for which this thread has just waited in vain.
fn patience_for(place: Option<Place>, patience: Duration) -> Duration {
    if place.is_some_and(was_in_vain) {
        Duration::ZERO
    } else {
        patience
    }
}

/// Whether this thread has just waited in vain for the end of a change to the file at this place. The next look at the
/// file has to ask for the mark again. The wait was so long that the last write is not recent any more, and nobody
/// looks for marks on other files.
pub(crate) fn was_in_vain(place: Place) -> bool {
    IN_VAIN
        .get()
        .is_some_and(|(other, when)| other == place && when.elapsed() < AGAIN)
}

/// Whether another thread or another program is in the middle of a change to this file, as far as they [say
/// so](Changing). This takes less than a microsecond on a disk of this machine.
pub fn is_under_way(file: &File) -> bool {
    is_marked(file) && !place_with_marks(file).is_none_or(is_ours)
}

fn this_one() -> Who {
    (lock::process(), thread::current().id())
}

/// Whether this thread is in the middle of a change to the file at this place.
fn is_ours(place: Place) -> bool {
    OURS.lock().contains(&(place, this_one()))
}

/// Where a file is, if those who change it can tell others about it.
fn place_with_marks(file: &File) -> Option<Place> {
    let (place, is_far) = file::place_of(file).ok()?;
    has_marks(place, is_far).then_some(place)
}

/// Whether a file can have a mark. We do not ask a server that has no such locks, because the answer may take long.
fn has_marks([device, _]: Place, is_far: bool) -> bool {
    !is_far || mounts::kind(device) == mounts::Kind::Ceph
}

/// Whoever changes a file has a lock on all bytes from this one on. No file has them.
const CHANGES: i64 = i64::MAX - 2;
/// Or only from this one on, for somebody who makes a new file. While others can read the file, it does not have it.
const IS_NOT_WHOLE: i64 = i64::MAX - 1;

/// Lock a file for a change. The result is None if somebody else has it.
fn begin(file: File, place: Place, is_far: bool) -> Option<Changing> {
    let held = if !has_marks(place, is_far) {
        lock_all(&file)?
    } else {
        match set_lock(&file, Owner::Handle, CHANGES, true) {
            Ok(()) => Some(Held::From(CHANGES, place)),
            Err(error) if is_busy(&error) => return begin_within(file),
            Err(_) => lock_all(&file)?,
        }
    };
    Some(Changing::new(file, held))
}

/// The same for a file that has a lock already. Two who change a file have to use the same one. But this program itself
/// can have locked all of the file (`fcntl.lockf`), to keep others away while it uses this library. A process may take
/// a lock again that it has, and nobody else can. On a server, only that tells whose it is.
fn begin_within(file: File) -> Option<Changing> {
    let is_on_all = |file: &File| other_lock(file, CHANGES).is_some_and(|from| from < CHANGES);
    if !is_on_all(&file) {
        return None;
    }
    // The threads of this process still need one for each of them.
    let held = lock_all(&file)?.map(|_| Held::Within);
    let change = Changing::new(file, held);
    // Another program can have let its lock go just now, and then this one is new.
    let is_ours = set_lock(&change, Owner::Process, CHANGES, true).is_ok() && is_on_all(&change);
    is_ours.then_some(change)
}

/// Lock the whole file, unless there are no locks at all. The result is None if somebody else has it.
fn lock_all(file: &File) -> Option<Option<Held>> {
    match try_lock(file, false) {
        Ok(()) => Some(Some(Held::All)),
        Err(TryLockError::WouldBlock) => None,
        // It was only a signal, or there are no locks, and everybody goes on without them.
        Err(TryLockError::Error(error)) => (error.kind() != io::ErrorKind::Interrupted).then_some(None),
    }
}

/// Whether the file has the mark of another handle. Somebody can also lock all of a file in this way, for reasons of
/// their own.
fn is_marked(file: &File) -> bool {
    other_lock(file, IS_NOT_WHOLE).is_some_and(|from| from >= CHANGES)
}

/// What a system call needs to know about a lock on all bytes from this one on.
#[cfg(target_os = "linux")]
fn from(byte: libc::off_t, kind: libc::c_int) -> libc::flock {
    // SAFETY: zeros are a valid value of this struct.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = kind as libc::c_short;
    lock.l_whence = libc::SEEK_SET as libc::c_short;
    (lock.l_start, lock.l_len) = (byte, libc::off_t::MAX - byte);
    lock
}

/// Lock all bytes from this one on, or let them go. It is an error if somebody else has one of them, or if there are no
/// such locks.
#[cfg(target_os = "linux")]
fn set_lock(file: &File, owner: Owner, byte: i64, is_new: bool) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let lock = from(byte, if is_new { libc::F_WRLCK } else { libc::F_UNLCK });
    let what = match owner {
        Owner::Handle => libc::F_OFD_SETLK,
        Owner::Process => libc::F_SETLK,
    };
    loop {
        // SAFETY: the file is open, and the struct is what this call needs.
        if unsafe { libc::fcntl(file.as_raw_fd(), what, &lock) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// Whether this error means that somebody else has the lock.
#[cfg(target_os = "linux")]
fn is_busy(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::EAGAIN | libc::EACCES))
}

/// Where the lock begins that another handle or a process has on one of the bytes from this one on.
#[cfg(target_os = "linux")]
fn other_lock(file: &File, byte: i64) -> Option<i64> {
    use std::os::fd::AsRawFd;
    let mut lock = from(byte, libc::F_RDLCK);
    // SAFETY: the file is open, and the struct is there to be filled.
    let is_known = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_GETLK, &mut lock) } == 0;
    (is_known && lock.l_type != libc::F_UNLCK as libc::c_short).then_some(lock.l_start)
}

#[cfg(not(target_os = "linux"))]
fn set_lock(_file: &File, _owner: Owner, _byte: i64, _is_new: bool) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(not(target_os = "linux"))]
fn is_busy(_error: &io::Error) -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
fn other_lock(_file: &File, _byte: i64) -> Option<i64> {
    None
}

/// Take room on the disk for these bytes, which begin where a file ends. They are zero from then on. Unless there is
/// room for all of them, the file ends where it did.
pub fn take_room(file: &File, range: Range<u64>) -> io::Result<()> {
    let done = if range.end.saturating_sub(range.start) < FEW {
        write_zeros(file, range.clone())
    } else {
        ask_for_room(file, range.clone())
    };
    if done.is_err() {
        let _ = file.set_len(range.start);
    }
    done
}

#[cfg(target_os = "linux")]
fn ask_for_room(file: &File, range: Range<u64>) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let number = |bytes: u64| libc::off_t::try_from(bytes).map_err(|_| io::ErrorKind::FileTooLarge);
    let (at, length) = (number(range.start)?, number(range.end - range.start)?);
    // SAFETY: this only changes the file.
    if unsafe { libc::fallocate(file.as_raw_fd(), 0, at, length) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::ENOSPC | libc::EDQUOT | libc::EFBIG) => Err(error),
        // The file system does not know this call, or a signal came in between.
        _ => write_if_there_is_room(file, range),
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn ask_for_room(file: &File, range: Range<u64>) -> io::Result<()> {
    write_if_there_is_room(file, range)
}

/// Windows takes the room when a file becomes longer.
#[cfg(windows)]
fn ask_for_room(file: &File, range: Range<u64>) -> io::Result<()> {
    file.set_len(range.end)?;
    write_zeros(file, range)
}

/// Whoever writes zeros until a disk is full takes the last room from everybody else, and needs hours for that on a
/// large one. A damaged header can ask for as much.
#[cfg(unix)]
fn write_if_there_is_room(file: &File, range: Range<u64>) -> io::Result<()> {
    if free_room(file).is_some_and(|free| range.end - range.start > free) {
        return Err(io::Error::from_raw_os_error(libc::ENOSPC));
    }
    write_zeros(file, range)
}

/// How many bytes nobody uses on the file system of this file, if it says so.
#[cfg(unix)]
#[allow(clippy::unnecessary_cast, reason = "the types of these numbers depend on the system")]
fn free_room(file: &File) -> Option<u64> {
    let mut about = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: the system fills all of it when it returns 0.
    let about = unsafe {
        let number = std::os::fd::AsRawFd::as_raw_fd(file);
        (libc::fstatvfs(number, about.as_mut_ptr()) == 0).then(|| about.assume_init())
    }?;
    // A program that is a file system (FUSE) may not know how large it is.
    (about.f_blocks > 0).then(|| (about.f_bfree as u64).saturating_mul(about.f_frsize as u64))
}

fn write_zeros(file: &File, range: Range<u64>) -> io::Result<()> {
    let zeros = vec![0; range.end.saturating_sub(range.start).min(PIECE) as usize];
    for at in range.clone().step_by(PIECE as usize) {
        file.write_all_at(&zeros[..(range.end - at).min(PIECE) as usize], at)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    fn made(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("bolide-changing-{name}-{}", std::process::id()));
        fs::write(&path, b"old").unwrap();
        path
    }

    fn busy(result: io::Result<Changing>) -> bool {
        result.is_err_and(|error| error.kind() == io::ErrorKind::ResourceBusy)
    }

    #[test]
    fn one_at_a_time_changes_a_file() {
        let path = made("one");
        let first = open(&path, Duration::ZERO).unwrap();
        assert!(busy(open(&path, Duration::from_millis(3))));
        // This thread has waited in vain just now, and does not do so again when it tries another way.
        let (start, patience) = (Instant::now(), Duration::from_secs(5));
        assert!(busy(open(&path, patience)) && start.elapsed() < patience);
        // Nobody who does not ask has to wait.
        assert_eq!(fs::read(&path).unwrap(), b"old");
        // It is still open here, as it would be in a child process.
        let copy = first.try_clone().unwrap();
        drop(first);
        drop((open(&path, Duration::ZERO).unwrap(), copy));

        let inside = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for turn in 0..50 {
                        let change = open(&path, Duration::from_secs(60)).unwrap();
                        assert!(!inside.swap(true, Relaxed));
                        change.write_all_at(&[turn], 0).unwrap();
                        inside.store(false, Relaxed);
                    }
                });
            }
        });
        fs::remove_file(&path).unwrap();
        assert_eq!(open(&path, Duration::ZERO).unwrap_err().kind(), io::ErrorKind::NotFound);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn whoever_opens_a_file_waits_for_the_end_of_a_change() {
        use crate::{Source, clock, steady};
        let path = made("mark");
        let (file, other) = (open(&path, Duration::ZERO).unwrap(), File::open(&path).unwrap());
        let waits = || !wait_for_end(&other, Duration::from_millis(2));
        let read = || crate::File::open(&path).unwrap().read_range(0..3).unwrap();
        for turn in 0..3 {
            std::thread::scope(|scope| {
                if turn > 0 {
                    // Nobody waits because the file can change.
                    assert!(!scope.spawn(waits).join().unwrap());
                    assert_eq!(scope.spawn(read).join().unwrap(), b"new");
                    file.go_on();
                }
                file.write_all_at(b"n", 0).unwrap();
                assert!(scope.spawn(waits).join().unwrap());
                let reader = scope.spawn(read);
                sleep(Duration::from_millis(20));
                assert!(!reader.is_finished());
                // Whoever changes the file would wait for ever.
                assert!(!waits() && read()[0] == b'n');
                file.write_all_at(b"new", 0).unwrap();
                file.rest();
                assert_eq!(reader.join().unwrap(), b"new");
            });
        }

        // Whoever has waited in vain gets the answer at once for a moment, and others wait again.
        let waits = |patience| {
            let start = Instant::now();
            (!wait_for_end(&other, patience)).then(|| start.elapsed())
        };
        let (short, long) = (Duration::from_millis(20), Duration::from_secs(5));
        file.go_on();
        std::thread::scope(|scope| {
            let twice = scope.spawn(|| [waits(short), waits(long)]);
            let [first, second] = twice.join().unwrap().map(Option::unwrap);
            assert!(first >= short && second < long / 5);
            // By then, the last write can be so long ago that nobody else asks whether the file is at rest.
            let later = scope.spawn(|| {
                clock::SKEW.set(60_000_000_000);
                let is_whole = || steady::at_rest(&other).is_some();
                [is_whole(), waits(short).is_none(), is_whole()]
            });
            assert_eq!(later.join().unwrap(), [true, false, false]);
            assert!(scope.spawn(|| waits(short)).join().unwrap() >= Some(short));
            // Without a `rest`, the end is when it is dropped.
            drop(file);
            assert!(scope.spawn(|| waits(short)).join().unwrap().is_none());
        });
        fs::remove_file(&path).unwrap();
    }

    /// A child has a copy of everything, also of the note that its only thread changes the file, and of the change
    /// itself.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_waits_for_the_end_of_a_change_of_its_parent() {
        use lock::tests::holds_in_a_child;
        let path = made("child");
        let (file, other) = (
            Cell::new(Some(open(&path, Duration::ZERO).unwrap())),
            File::open(&path).unwrap(),
        );
        let waits = || !wait_for_end(&other, Duration::from_millis(2));
        assert!(holds_in_a_child(|| {
            drop(file.take());
            true
        }));
        assert!(!waits() && holds_in_a_child(waits));
        let file = file.take().unwrap();
        file.rest();
        assert!(!waits() && holds_in_a_child(|| !waits()));
        assert!(holds_in_a_child(|| busy(open(&path, Duration::ZERO))));
        drop(file);
        assert!(holds_in_a_child(|| open(&path, Duration::ZERO).is_ok()));
        fs::remove_file(&path).unwrap();
    }

    /// Somebody has a lock of the same kind on all of the file, for reasons of their own.
    #[cfg(target_os = "linux")]
    #[test]
    fn who_has_locked_a_file_changes_it_alone() {
        use std::os::fd::AsRawFd;

        use lock::tests::holds_in_a_child;
        let path = made("other");
        let mut all = from(0, libc::F_WRLCK);
        all.l_len = 0;
        let lock = |file: &File, kind| {
            // SAFETY: the file is open, and the struct is what this call needs.
            assert!(unsafe { libc::fcntl(file.as_raw_fd(), kind, &all) } == 0);
        };
        let open = || open(&path, Duration::ZERO);

        let other = File::options().write(true).open(&path).unwrap();
        lock(&other, libc::F_OFD_SETLK);
        assert!(busy(open()));
        // Readers do not know what it is for.
        assert!(!is_marked(&File::open(&path).unwrap()));
        drop(other);

        // The other kind belongs to the process, and it can go on. The system takes it away as soon as the process
        // closes any handle of this file.
        let own = File::options().write(true).open(&path).unwrap();
        lock(&own, libc::F_SETLK);
        assert!(holds_in_a_child(|| busy(open())));
        let first = open().unwrap();
        assert!(matches!(first.lock, Some(Held::Within)));
        // It does not lose that lock before the change is complete.
        first.hand_over().unwrap();
        assert!(holds_in_a_child(|| busy(open())));
        let copy = first.try_clone().unwrap();
        assert!(busy(open()));
        lock(&own, libc::F_SETLK);
        drop(first);
        lock(&own, libc::F_SETLK);
        drop((open().unwrap(), copy, own));
        assert!(matches!(open().unwrap().lock, Some(Held::From(CHANGES, _))));
        fs::remove_file(&path).unwrap();
    }

    /// It is there under its name, but has no other lock than the mark.
    #[cfg(target_os = "linux")]
    #[test]
    fn nobody_changes_a_file_that_somebody_is_making() {
        use crate::publish::Draft;
        let path = std::env::temp_dir().join(format!("bolide-changing-made-{}", std::process::id()));
        let (draft, file) = Draft::with_its_name(&path).unwrap();
        file.write_all_at(b"a part", 0).unwrap();
        let start = Instant::now();
        assert!(busy(open(&path, LONGEST)), "this thread would wait for itself");
        assert!(start.elapsed() < LONGEST / 2);
        std::thread::scope(|scope| {
            let short = scope.spawn(|| open(&path, Duration::from_millis(3)));
            assert!(busy(short.join().unwrap()));
            let next = scope.spawn(|| open(&path, LONGEST));
            sleep(Duration::from_millis(20));
            assert!(!next.is_finished());
            draft.publish(file, false).unwrap();
            next.join().unwrap().unwrap();
        });
        fs::remove_file(&path).unwrap();
    }

    /// Windows may not let anybody take the place of a file that is open.
    #[cfg(unix)]
    #[test]
    fn one_after_the_other_changes_a_file() {
        let (path, new) = (made("old"), made("new"));
        fs::write(&new, b"new").unwrap();
        let first = open(&path, Duration::ZERO).unwrap();
        std::thread::scope(|scope| {
            let next = scope.spawn(|| open(&path, Duration::from_secs(60)).unwrap());
            sleep(Duration::from_millis(3));
            fs::rename(&new, &path).unwrap();
            drop(first);
            let next = next.join().unwrap();
            assert_eq!(io::read_to_string(&*next).unwrap(), "new");
        });
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_file_that_somebody_replaces_does_not_change_meanwhile() {
        let path = made("held");
        let (held, reader) = (hold(&path, Duration::ZERO).unwrap(), File::open(&path).unwrap());
        assert!(!is_under_way(&reader));
        // Neither in its place, nor with another file. A thread that has waited in vain does not wait again.
        for way in [open, hold] {
            assert!(busy(way(&path, Duration::from_millis(3))));
            assert!(!is_under_way(&reader));
        }
        drop(held);
        let change = open(&path, Duration::ZERO).unwrap();
        assert!(busy(hold(&path, Duration::ZERO)));
        drop(change);
        fs::remove_file(&path).unwrap();

        // Everybody adds a byte, some of them to a copy that takes the place of the file.
        #[cfg(unix)]
        {
            let path = made("many");
            std::thread::scope(|scope| {
                for number in 0..4 {
                    let path = &path;
                    scope.spawn(move || {
                        for _ in 0..50 {
                            if number % 2 == 0 {
                                let change = open(path, Duration::from_secs(60)).unwrap();
                                let end = change.metadata().unwrap().len();
                                change.write_all_at(b"+", end).unwrap();
                            } else {
                                let _held = hold(path, Duration::from_secs(60)).unwrap();
                                let copy = path.with_extension(number.to_string());
                                let mut bytes = fs::read(path).unwrap();
                                bytes.push(b'+');
                                fs::write(&copy, bytes).unwrap();
                                fs::rename(&copy, path).unwrap();
                            }
                        }
                    });
                }
            });
            assert_eq!(fs::read(&path).unwrap().len(), 3 + 200);
            fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn room_is_zero_and_nothing_stays_of_too_little() {
        let path = std::env::temp_dir().join(format!("bolide-changing-room-{}", std::process::id()));
        for asks in [true, false] {
            std::fs::write(&path, b"old").unwrap();
            let file = File::options().read(true).write(true).open(&path).unwrap();
            for end in [3, 100, 5 * FEW, 5 * FEW + 2 * PIECE + 1] {
                let range = file.metadata().unwrap().len()..end;
                let done = if asks {
                    take_room(&file, range)
                } else {
                    write_zeros(&file, range)
                };
                done.unwrap();
                let bytes = std::fs::read(&path).unwrap();
                assert!(bytes.len() as u64 == end && bytes.starts_with(b"old"));
                assert!(bytes[3..].iter().all(|&byte| byte == 0));
            }
        }
        // No file can be as long as that.
        let file = File::options().write(true).open(&path).unwrap();
        let size = file.metadata().unwrap().len();
        assert!(take_room(&file, size..u64::MAX).is_err());
        assert!(take_room(&file, size..i64::MAX as u64).is_err());
        #[cfg(unix)]
        {
            // Some file systems cannot say so, and nobody may fill them to find that out.
            let error = write_if_there_is_room(&file, size..i64::MAX as u64).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::StorageFull);
            assert!(free_room(&file).is_some_and(|free| free < 1 << 60));
        }
        assert_eq!(file.metadata().unwrap().len(), size);
        std::fs::remove_file(path).unwrap();
    }
}
