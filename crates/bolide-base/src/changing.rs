//! What a change to a file needs before the first of its old bytes becomes another one: nobody else who changes it, and
//! room on the disk.

use std::fs::{File, TryLockError};
use std::io;
use std::ops::Range;
use std::path::Path;
use std::thread::sleep;
use std::time::{Duration, Instant};

use crate::Version;
use crate::system::{FileExt, try_lock, unlock};

/// The first pause of somebody who waits for a file, and the longest one. Each is twice as long as the one before.
const PAUSES: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(10));
/// To write so few zeros takes less time than to ask the file system for room.
const FEW: u64 = 16 << 10;
/// So many zeros are written at once.
const PIECE: u64 = 1 << 20;

/// Open a file to change it. Whoever else does so here has to wait until this one is closed, or until [`let_go`]. After
/// so much `patience`, that is an error. Nobody who only reads has to wait, and nobody at all if the file system has no
/// locks.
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
        // The one before may have put another file in the place of this one, whose changes nobody would ever see.
        if is_free && place(Version::now(&file)?) == place(Version::at_path(path)?) {
            return Ok(file);
        }
        if begin.elapsed() > patience {
            let why = "somebody else is changing it: another program, or a stream that is still open";
            return Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
        }
        sleep(pause);
        pause = (2 * pause).min(PAUSES.1);
    }
}

fn place(version: Version) -> (u64, u64) {
    (version.device, version.inode)
}

/// Let the next one change a file. To close it is not enough if there is a child process, which has it too.
pub fn let_go(file: &File) {
    // Without locks, there is nothing to do.
    let _ = unlock(file);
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
        _ => write_zeros(file, range),
    }
}

#[cfg(not(target_os = "linux"))]
fn ask_for_room(file: &File, range: Range<u64>) -> io::Result<()> {
    write_zeros(file, range)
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
        assert_eq!(file.metadata().unwrap().len(), size);
        std::fs::remove_file(path).unwrap();
    }
}
