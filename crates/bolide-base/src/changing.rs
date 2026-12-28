//! What a change to a file needs before the first of its old bytes becomes another one: nobody else who changes it, room
//! on the disk, and readers who know of it.
//!
//! Between two writes of a change, a file is neither the old nor the new one, and its times say nothing about that. So
//! whoever changes it [says when that begins](begin), and whoever opens a file that somebody has written to just now waits
//! for the [end]. That is a lock on a byte so far behind that no file has it. It keeps nobody from anything, and is gone
//! when the program is, whatever has happened to it. Only Linux has such locks, and they work on its own file systems and
//! on Ceph.

use std::cell::Cell;
use std::fs::{File, TryLockError};
use std::io;
use std::ops::Range;
use std::path::Path;
use std::thread::{self, ThreadId, sleep};
use std::time::{Duration, Instant};

use crate::lock::Lock;
use crate::system::{FileExt, try_lock, unlock};
use crate::{Version, file, lock, mounts};

/// The first pause of somebody who waits for a file, and the longest one. Each is twice as long as the one before.
const PAUSES: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(10));
/// To write so few zeros takes less time than to ask the file system for room.
const FEW: u64 = 16 << 10;
/// So many zeros are written at once.
const PIECE: u64 = 1 << 20;
/// A reader waits so long for the end of a change. The first pause and the longest one are shorter than those for the next
/// change, because most changes take less than a millisecond.
pub(crate) const LONGEST: Duration = Duration::from_secs(10);
const SHORT_PAUSES: (Duration, Duration) = (Duration::from_micros(50), Duration::from_millis(5));

/// Whoever has waited in vain does not wait for the same file again within this time.
const AGAIN: Duration = Duration::from_secs(1);
/// What to say about a file whose change has not come to its [end] by then.
pub const UNDER_WAY: &str = "another program or thread is in the middle of a change to this file, and has not come to its \
                             end in 10 s";

/// Who changes a file: a process, by its [number](lock::process), and a thread. After a fork, the child has a thread with the
/// same id.
type Who = (u32, ThreadId);

/// The numbers of a file system and of a file there.
type Place = [u64; 2];

/// The files that this process is changing, and who began with each. Nobody else would end that while this one waits.
static OURS: Lock<Vec<(Place, Who)>> = Lock::new(Vec::new());

thread_local! {
    /// The file for which this thread has waited in vain, and when that was.
    static IN_VAIN: Cell<Option<(Place, Instant)>> = const { Cell::new(None) };
}

/// Open a file to change it. Whoever else does so here has to wait until this one is closed, or until [`let_go`], and so
/// does this one if somebody is in the middle of [making the file](crate::publish::Draft::with_its_name). After so much
/// `patience`, that is an error. Nobody who only reads has to wait before the change [begins](begin), and nobody at all if
/// the file system has no locks.
pub fn open(path: &Path, patience: Duration) -> io::Result<File> {
    let begin = Instant::now();
    let mut pause = PAUSES.0;
    loop {
        let file = File::options().read(true).write(true).open(path)?;
        let is_free = match try_lock(&file, false) {
            Ok(()) => true,
            Err(TryLockError::WouldBlock) => false,
            // There are no locks, so everybody goes on without them, unless it was only a signal.
            Err(TryLockError::Error(error)) => error.kind() != io::ErrorKind::Interrupted,
        };
        // Whoever makes a new file has no other lock than the mark.
        let (place, is_far) = file::place_of(&file)?;
        let is_marked = has_marks(place, is_far) && is_marked(&file);
        // The one before may have put another file in the place of this one, whose changes nobody would ever see.
        let is_still_there = || Version::at_path(path).map(|there| place == [there.device, there.inode]);
        if is_free && !is_marked && is_still_there()? {
            return Ok(file);
        }
        // This thread cannot end what it began while it waits.
        if is_marked && is_ours(place) || begin.elapsed() > patience {
            let why = "somebody else is changing it: another program, or a stream that is still open";
            return Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
        }
        sleep(pause);
        pause = (2 * pause).min(PAUSES.1);
    }
}

/// Let the next one change a file. To close it is not enough if there is a child process, which has it too.
pub fn let_go(file: &File) {
    // Without locks, there is nothing to do.
    let _ = unlock(file);
}

/// Say that this file changes from now on, before the first write. Whoever [opens](crate::File::open) it then, also in
/// another program, waits for the [end]. Only the thread that says so does not wait, because it may need to read what
/// it changes.
pub fn begin(file: &File) {
    if let Some(place) = place_with_marks(file) {
        OURS.lock().push((place, this_one()));
        mark(file, true);
    }
}

/// Say that this file is whole. More changes can follow, and each of them needs its own [`begin`]. Any thread can do that.
pub fn end(file: &File) {
    if let Some(place) = place_with_marks(file) {
        mark(file, false);
        OURS.lock().retain(|(our, _)| *our != place);
    }
}

/// Wait until nobody is in the middle of a change to this file, as far as they [say so](begin). The result is false if that
/// takes more than `patience`. Whoever tries another way to read the file after that does not wait for so long again.
pub(crate) fn wait_for_end(file: &File, patience: Duration) -> bool {
    if !is_under_way(file) {
        return true;
    }
    let (start, place) = (Instant::now(), place_with_marks(file));
    let is_the_same = |(other, when): (_, Instant)| place == Some(other) && when.elapsed() < AGAIN;
    let was_in_vain = IN_VAIN.get().is_some_and(is_the_same);
    let (patience, mut pause) = (if was_in_vain { Duration::ZERO } else { patience }, SHORT_PAUSES.0);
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

/// Whether another thread or another program is in the middle of a change to this file, as far as they [say so](begin).
/// This takes less than a microsecond on a disk of this machine.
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

/// The lock on a byte that no file has, for a system call.
#[cfg(target_os = "linux")]
fn far_byte(kind: libc::c_int) -> libc::flock {
    // SAFETY: zeros are a valid value of this struct.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = kind as libc::c_short;
    lock.l_whence = libc::SEEK_SET as libc::c_short;
    (lock.l_start, lock.l_len) = (libc::off_t::MAX - 1, 1);
    lock
}

#[cfg(target_os = "linux")]
fn mark(file: &File, is_new: bool) {
    use std::os::fd::AsRawFd;
    let lock = far_byte(if is_new { libc::F_WRLCK } else { libc::F_UNLCK });
    // SAFETY: the file is open, and the struct is what this call needs.
    let ask = || unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_SETLK, &lock) };
    // Without such locks, readers only have the times of the file, as with every other program.
    while ask() != 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {}
}

/// Whether the file has the mark of another handle.
#[cfg(target_os = "linux")]
fn is_marked(file: &File) -> bool {
    use std::os::fd::AsRawFd;
    let mut lock = far_byte(libc::F_RDLCK);
    let asked = (lock.l_start, lock.l_len);
    // SAFETY: the file is open, and the struct is there to be filled.
    let is_known = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_GETLK, &mut lock) } == 0;
    // Somebody can also lock all of a file in this way, for reasons of their own.
    is_known && lock.l_type != libc::F_UNLCK as libc::c_short && (lock.l_start, lock.l_len) == asked
}

#[cfg(not(target_os = "linux"))]
fn mark(_file: &File, _is_new: bool) {}

#[cfg(not(target_os = "linux"))]
fn is_marked(_file: &File) -> bool {
    false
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

/// Whoever writes zeros until a disk is full takes the last room from everybody else, and needs hours for that on a large
/// one. A damaged header can ask for as much.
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

    use super::*;

    #[test]
    fn whoever_only_reads_a_file_does_not_wait() {
        let path = std::env::temp_dir().join(format!("bolide-changing-read-{}", std::process::id()));
        fs::write(&path, b"old").unwrap();
        let first = open(&path, Duration::ZERO).unwrap();
        let error = open(&path, Duration::from_millis(3)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ResourceBusy);
        assert_eq!(fs::read(&path).unwrap(), b"old");
        let_go(&first);
        drop((open(&path, Duration::ZERO).unwrap(), first));
        fs::remove_file(&path).unwrap();
        assert_eq!(open(&path, Duration::ZERO).unwrap_err().kind(), io::ErrorKind::NotFound);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn whoever_opens_a_file_waits_for_the_end_of_a_change() {
        use crate::Source;
        let path = std::env::temp_dir().join(format!("bolide-changing-mark-{}", std::process::id()));
        fs::write(&path, b"old").unwrap();
        let (file, other) = (open(&path, Duration::ZERO).unwrap(), File::open(&path).unwrap());
        let waits = || !wait_for_end(&other, Duration::from_millis(2));
        let read = || crate::File::open(&path).unwrap().read_range(0..3).unwrap();
        for turn in 0..3 {
            std::thread::scope(|scope| {
                // Nobody waits because the file can change.
                assert!(!scope.spawn(waits).join().unwrap());
                assert_eq!(
                    scope.spawn(read).join().unwrap(),
                    if turn == 0 { *b"old" } else { *b"new" }
                );
                begin(&file);
                file.write_all_at(b"n", 0).unwrap();
                assert!(scope.spawn(waits).join().unwrap());
                let reader = scope.spawn(read);
                sleep(Duration::from_millis(20));
                assert!(!reader.is_finished());
                // Whoever changes the file would wait for ever.
                assert!(!waits() && read()[0] == b'n');
                file.write_all_at(b"new", 0).unwrap();
                end(&file);
                assert_eq!(reader.join().unwrap(), b"new");
            });
        }

        // Whoever has waited in vain gets the answer at once for a moment, and others wait again.
        let waits = |patience| {
            let start = Instant::now();
            (!wait_for_end(&other, patience)).then(|| start.elapsed())
        };
        let (short, long) = (Duration::from_millis(20), Duration::from_secs(5));
        begin(&file);
        std::thread::scope(|scope| {
            let twice = scope.spawn(|| [waits(short), waits(long)]);
            let [first, second] = twice.join().unwrap().map(Option::unwrap);
            assert!(first >= short && second < long / 5);
            assert!(scope.spawn(|| waits(short)).join().unwrap() >= Some(short));
        });
        end(&file);
        assert!(waits(short).is_none());

        // Somebody has a lock of the same kind on all of the file, for reasons of their own.
        let mut all = far_byte(libc::F_WRLCK);
        (all.l_start, all.l_len) = (0, 0);
        // SAFETY: the file is open, and the struct is what this call needs.
        assert!(unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&file), libc::F_OFD_SETLK, &all) } == 0);
        assert!(!is_marked(&File::open(&path).unwrap()));
        fs::remove_file(&path).unwrap();
    }

    /// A child has a copy of everything, also of the note that its only thread changes the file.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_waits_for_the_end_of_a_change_of_its_parent() {
        let path = std::env::temp_dir().join(format!("bolide-changing-child-{}", std::process::id()));
        fs::write(&path, b"old").unwrap();
        let (file, other) = (open(&path, Duration::ZERO).unwrap(), File::open(&path).unwrap());
        let waits = || !wait_for_end(&other, Duration::from_millis(2));
        begin(&file);
        assert!(!waits() && lock::tests::holds_in_a_child(waits));
        end(&file);
        assert!(!waits() && lock::tests::holds_in_a_child(|| !waits()));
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
        let change = |patience| open(&path, patience).map_err(|error| error.kind());
        let (start, busy) = (Instant::now(), io::ErrorKind::ResourceBusy);
        assert_eq!(change(LONGEST).unwrap_err(), busy, "this thread would wait for itself");
        assert!(start.elapsed() < LONGEST / 2);
        std::thread::scope(|scope| {
            let short = scope.spawn(|| change(Duration::from_millis(3)));
            assert_eq!(short.join().unwrap().unwrap_err(), busy);
            let next = scope.spawn(|| change(LONGEST));
            sleep(Duration::from_millis(20));
            assert!(!next.is_finished());
            draft.publish(false).unwrap();
            next.join().unwrap().unwrap();
        });
        fs::remove_file(&path).unwrap();
    }

    /// Windows may not let anybody take the place of a file that is open.
    #[cfg(unix)]
    #[test]
    fn one_after_the_other_changes_a_file() {
        let name = |name: &str| std::env::temp_dir().join(format!("bolide-changing-{name}-{}", std::process::id()));
        let (path, new) = (name("old"), name("new"));
        fs::write(&path, b"old").unwrap();
        fs::write(&new, b"new").unwrap();
        let first = open(&path, Duration::ZERO).unwrap();
        std::thread::scope(|scope| {
            let next = scope.spawn(|| open(&path, Duration::from_secs(60)).unwrap());
            sleep(Duration::from_millis(3));
            fs::rename(&new, &path).unwrap();
            // It is still open here, as it would be in a child process.
            let_go(&first);
            let next = next.join().unwrap();
            assert_eq!(io::read_to_string(&next).unwrap(), "new");
        });
        fs::remove_file(&path).unwrap();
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
